#include "block_manager.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <deque>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

constexpr int max_sequence_length = 2048;
constexpr int total_cache_slots = 64 * max_sequence_length;

struct Request {
    int prompt_length;
    int output_length;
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
    ServingSimulation(const std::vector<Request> &requests, int total_slots, int block_size)
        : requests_(requests), generated_tokens_(requests.size(), 0), block_size_(block_size),
          block_count_(pool_block_count(total_slots, block_size)), cache_(block_count_, block_size) {
        for (std::size_t index = 0; index < requests_.size(); ++index) {
            const auto &request = requests_[index];
            if (request.prompt_length <= 0 || request.prompt_length >= max_sequence_length ||
                request.output_length <= 0 || request.output_length > max_sequence_length - request.prompt_length ||
                blocks_needed(request.prompt_length + request.output_length) > block_count_) {
                throw std::invalid_argument("each request must fit in an empty cache and generate at least one token");
            }
            waiting_.push_back(index);
        }
    }

    Stats run() {
        Stats stats;
        double total_running = 0;
        double total_waste = 0;

        while (!waiting_.empty() || !running_.empty()) {
            admit_waiting_requests();
            stats.preemptions += decode_one_token_per_request();
            if (running_.empty()) {
                throw std::logic_error("a decode step made no progress");
            }

            // Count the requests that decoded this step before returning completed blocks.
            total_running += static_cast<double>(running_.size());
            total_waste += unused_reserved_fraction();
            ++stats.steps;
            retire_completed_requests();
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
    };

    int blocks_needed(int tokens) const {
        return 1 + (tokens - 1) / block_size_;
    }

    void admit_waiting_requests() {
        while (!waiting_.empty()) {
            const std::size_t index = waiting_.front();
            const int tokens_to_cache = requests_[index].prompt_length + generated_tokens_[index];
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
            running_.push_back({index, cache_id});
            waiting_.pop_front();
        }
    }

    std::size_t decode_one_token_per_request() {
        std::size_t preemptions = 0;
        for (std::size_t index = 0; index < running_.size();) {
            const auto &request = running_[index];
            if (cache_.append_token(request.cache_id) >= 0) {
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
    BlockManager cache_;
    std::deque<std::size_t> waiting_;
    std::vector<RunningRequest> running_;
};

} // namespace

int main() {
    std::mt19937 rng(0);
    const auto requests = make_requests(1000, rng);

    // The largest block reserves a full sequence's capacity when a request is admitted.
    std::puts("block_size,steps,avg_running,waste,preemptions");
    for (int block_size : {8, 16, 32, 64, 128, max_sequence_length}) {
        const Stats stats = ServingSimulation(requests, total_cache_slots, block_size).run();
        std::printf("%d,%zu,%.1f,%.3f,%zu\n", block_size, stats.steps, stats.avg_running, stats.waste, stats.preemptions);
    }
}
