#include "block_manager.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <deque>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {

constexpr int max_sequence_length = 2048;
constexpr int total_cache_slots = 64 * max_sequence_length;

struct Request {
    int prompt_length;
    int output_length;
    std::size_t arrival_tick = 0;
};

struct Stats {
    std::size_t steps = 0;
    double avg_running = 0;
    double waste = 0;
    std::size_t preemptions = 0;
};

std::vector<Request> make_requests(std::size_t count, std::mt19937 &rng) {
    std::uniform_int_distribution<int> prompt_lengths(32, max_sequence_length - 1);
    std::vector<Request> requests;
    requests.reserve(count);

    for (std::size_t request = 0; request < count; ++request) {
        const int prompt_length = prompt_lengths(rng);
        const int max_output = std::min(512, max_sequence_length - prompt_length);
        std::uniform_int_distribution<int> output_lengths(1, max_output);
        requests.push_back({prompt_length, output_lengths(rng)});
    }
    return requests;
}

int pool_block_count(int total_slots, int block_size) {
    if (block_size <= 0 || total_slots < block_size) {
        throw std::invalid_argument("the cache budget must fit at least one block");
    }
    return total_slots / block_size;
}

class ServingSimulation {
public:
    ServingSimulation(const std::vector<Request> &requests, int total_slots, int block_size, int trace_page_size = 0)
        : requests_(requests), generated_tokens_(requests.size(), 0), block_size_(block_size),
          block_count_(pool_block_count(total_slots, block_size)), trace_page_size_(trace_page_size),
          cache_(block_count_, block_size), arrivals_(requests.size()) {
        for (const auto &request : requests_) {
            const auto required_tokens = static_cast<long long>(request.prompt_length) + request.output_length -
                                         (trace_page_size_ > 0 ? 1 : 0);
            if (request.prompt_length <= 0 || request.output_length <= 0 ||
                (trace_page_size_ == 0 && required_tokens > max_sequence_length) ||
                required_tokens > static_cast<long long>(block_count_) * block_size_) {
                throw std::invalid_argument("each request must fit in an empty cache and generate at least one token");
            }
        }
        std::iota(arrivals_.begin(), arrivals_.end(), std::size_t{0});
        std::stable_sort(arrivals_.begin(), arrivals_.end(), [&](std::size_t left, std::size_t right) {
            return requests_[left].arrival_tick < requests_[right].arrival_tick;
        });
    }

    Stats run(std::ostream *trace = nullptr) {
        Stats stats;
        double total_running = 0;
        double total_waste = 0;
        std::vector<std::size_t> batch;
        std::size_t tick = 0;

        while (next_arrival_ < arrivals_.size() || !waiting_.empty() || !running_.empty()) {
            if (waiting_.empty() && running_.empty()) {
                tick = std::max(tick, requests_[arrivals_[next_arrival_]].arrival_tick);
            }
            enqueue_arrivals(tick);
            admit_waiting_requests();
            batch.clear();
            stats.preemptions += decode_one_token_per_request(trace == nullptr ? nullptr : &batch);
            if (running_.empty()) {
                throw std::logic_error("a decode step made no progress");
            }

            // Count the requests that decoded this step before returning completed blocks.
            total_running += static_cast<double>(running_.size());
            total_waste += unused_reserved_fraction();
            ++stats.steps;
            retire_completed_requests();
            if (trace != nullptr) {
                write_frame(*trace, tick, batch);
            }
            ++tick;
        }

        if (stats.steps > 0) {
            stats.avg_running = total_running / static_cast<double>(stats.steps);
            stats.waste = total_waste / static_cast<double>(stats.steps);
        }
        return stats;
    }

private:
    struct RunningRequest {
        std::size_t workload_index;
        int cache_id;
        bool has_prefill_output;
    };

    int blocks_needed(int tokens) const {
        return 1 + (tokens - 1) / block_size_;
    }

    void enqueue_arrivals(std::size_t tick) {
        while (next_arrival_ < arrivals_.size() && requests_[arrivals_[next_arrival_]].arrival_tick <= tick) {
            waiting_.push_back(arrivals_[next_arrival_]);
            ++next_arrival_;
        }
    }

    void admit_waiting_requests() {
        while (!waiting_.empty()) {
            const std::size_t index = waiting_.front();
            const int previous_outputs = generated_tokens_[index];
            // The trace models the last sampled token entering KV on the next decode step.
            const int cached_outputs = trace_page_size_ > 0 ? std::max(0, previous_outputs - 1) : previous_outputs;
            const int tokens_to_cache = requests_[index].prompt_length + cached_outputs;
            if (blocks_needed(tokens_to_cache) > cache_.num_free_blocks()) {
                return;
            }

            const int cache_id = cache_.add_request();
            if (cache_id < 0) {
                throw std::logic_error("the admitted request could not reserve its first block");
            }
            for (int token = 0; token < tokens_to_cache; ++token) {
                if (cache_.append_token(cache_id) < 0) {
                    throw std::logic_error("the admitted request could not restore its cached tokens");
                }
            }
            running_.push_back({index, cache_id, trace_page_size_ > 0 && previous_outputs == 0});
            waiting_.pop_front();
        }
    }

    std::size_t decode_one_token_per_request(std::vector<std::size_t> *batch) {
        std::size_t preemptions = 0;
        for (std::size_t index = 0; index < running_.size();) {
            auto &request = running_[index];
            const bool from_prefill = std::exchange(request.has_prefill_output, false);
            if (from_prefill || cache_.append_token(request.cache_id) >= 0) {
                if (!from_prefill && batch != nullptr) {
                    batch->push_back(request.workload_index);
                }
                ++generated_tokens_[request.workload_index];
                ++index;
                continue;
            }

            // Evict the newest request. It retries next step with its generated tokens intact.
            const auto &newest = running_.back();
            waiting_.push_front(newest.workload_index);
            cache_.free_request(newest.cache_id);
            running_.pop_back();
            ++preemptions;
        }
        return preemptions;
    }

    void write_frame(std::ostream &out, std::size_t tick, const std::vector<std::size_t> &batch) const {
        out << "{\"tick\":" << tick << ",\"batch\":[";
        for (std::size_t index = 0; index < batch.size(); ++index) {
            out << (index == 0 ? "" : ",") << batch[index];
        }
        out << "],\"requests\":[";

        std::vector<int> cache_ids(requests_.size(), -1);
        for (const auto &request : running_) {
            cache_ids[request.workload_index] = request.cache_id;
        }
        bool first_request = true;
        for (std::size_t index = 0; index < requests_.size(); ++index) {
            if (requests_[index].arrival_tick > tick) {
                continue;
            }
            const int cache_id = cache_ids[index];
            const int generated = generated_tokens_[index];
            const char *state = "queued";
            if (cache_id >= 0) {
                state = "running";
            } else if (generated == requests_[index].output_length) {
                state = "finished";
            }
            out << (first_request ? "" : ",") << "{\"id\":" << index << ",\"state\":\"" << state
                << "\",\"cachedTokens\":" << (cache_id < 0 ? 0 : cache_.seq_len(cache_id))
                << ",\"generatedTokens\":" << generated << ",\"blocks\":[";
            if (cache_id >= 0) {
                write_pages(out, cache_.block_table(cache_id));
            }
            out << "]}";
            first_request = false;
        }
        out << "]}\n";
    }

    void write_pages(std::ostream &out, const std::vector<int> &blocks) const {
        const int pages_per_block = block_size_ / trace_page_size_;
        bool first_page = true;
        for (const int block : blocks) {
            for (int offset = 0; offset < pages_per_block; ++offset) {
                out << (first_page ? "" : ",") << block * pages_per_block + offset;
                first_page = false;
            }
        }
    }

    double unused_reserved_fraction() const {
        const int reserved_slots = (block_count_ - cache_.num_free_blocks()) * block_size_;
        int used_slots = 0;
        for (const auto &request : running_) {
            used_slots += cache_.seq_len(request.cache_id);
        }
        return static_cast<double>(reserved_slots - used_slots) / reserved_slots;
    }

    void retire_completed_requests() {
        const auto first_completed = std::remove_if(running_.begin(), running_.end(), [&](const auto &request) {
            const auto index = request.workload_index;
            if (generated_tokens_[index] < requests_[index].output_length) {
                return false;
            }
            cache_.free_request(request.cache_id);
            return true;
        });
        running_.erase(first_completed, running_.end());
    }

    const std::vector<Request> &requests_;
    std::vector<int> generated_tokens_;
    int block_size_;
    int block_count_;
    int trace_page_size_;
    BlockManager cache_;
    std::vector<std::size_t> arrivals_;
    std::size_t next_arrival_ = 0;
    std::deque<std::size_t> waiting_;
    std::vector<RunningRequest> running_;
};

int run_trace() {
    int page_size = 0;
    int page_count = 0;
    int allocation_block_size = 0;
    int request_count = 0;
    if (!(std::cin >> page_size >> page_count >> allocation_block_size >> request_count) ||
        page_size <= 0 || page_count <= 0 || allocation_block_size <= 0 || request_count <= 0 ||
        allocation_block_size % page_size != 0 || page_count > std::numeric_limits<int>::max() / page_size) {
        throw std::invalid_argument("expected a valid page budget, allocation block size and request count");
    }
    std::vector<Request> requests;
    requests.reserve(static_cast<std::size_t>(request_count));
    for (int index = 0; index < request_count; ++index) {
        Request request{};
        int arrival_tick = 0;
        if (!(std::cin >> request.prompt_length >> request.output_length >> arrival_tick) || arrival_tick < 0) {
            throw std::invalid_argument("expected prompt tokens, output tokens and arrival tick for each request");
        }
        request.arrival_tick = static_cast<std::size_t>(arrival_tick);
        requests.push_back(request);
    }
    ServingSimulation(requests, page_size * page_count, allocation_block_size, page_size).run(&std::cout);
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--trace") {
        try {
            return run_trace();
        } catch (const std::exception &error) {
            std::fprintf(stderr, "bench_memory: %s\n", error.what());
            return 1;
        }
    }
    if (argc != 1) {
        std::fprintf(stderr, "usage: bench_memory [--trace]\n");
        return 1;
    }
    std::mt19937 rng(0);
    const auto requests = make_requests(1000, rng);

    // The largest block reserves a full sequence's capacity when a request is admitted.
    std::puts("block_size,steps,avg_running,waste,preemptions");
    for (int block_size : {8, 16, 32, 64, 128, max_sequence_length}) {
        const Stats stats = ServingSimulation(requests, total_cache_slots, block_size).run();
        std::printf("%d,%zu,%.1f,%.3f,%zu\n", block_size, stats.steps, stats.avg_running, stats.waste, stats.preemptions);
    }
}
