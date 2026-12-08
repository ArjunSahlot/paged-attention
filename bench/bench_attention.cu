#include "attention_cpu.hpp"
#include "attention_gpu.hpp"
#include "paged_attention.hpp"

#include "../tests/cuda_test_support.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using test::check_cuda;
using test::DeviceBuffer;

constexpr int num_heads = 32;
constexpr int head_dim = 128;
constexpr std::size_t elements_per_token = num_heads * head_dim;
constexpr float output_tolerance = 1e-5f;
constexpr const char *report_header = "case,batch_size,max_context,total_tokens,page_size,layout,trial,ms,max_abs_error";

struct TimingPlan {
    int warmup_launches;
    int launches_per_trial;
    int trials;
};

constexpr TimingPlan legacy_timing{0, 10, 1};
constexpr TimingPlan report_timing{3, 10, 7};
constexpr TimingPlan comparison_timing{3, 10, 25};

enum class PageOrder { ordered, shuffled };

struct RequestCache {
    std::vector<float> keys;
    std::vector<float> values;
};

struct Workload {
    std::vector<int> sequence_lengths;
    std::vector<float> queries;
    std::vector<RequestCache> caches;

    int batch_size() const { return static_cast<int>(sequence_lengths.size()); }
    int max_length() const { return *std::max_element(sequence_lengths.begin(), sequence_lengths.end()); }
    std::size_t total_tokens() const {
        return std::accumulate(sequence_lengths.begin(), sequence_lengths.end(), std::size_t{0});
    }
};

Workload make_workload(const std::vector<int> &sequence_lengths) {
    Workload workload;
    workload.sequence_lengths = sequence_lengths;
    workload.queries.resize(sequence_lengths.size() * elements_per_token);
    workload.caches.resize(sequence_lengths.size());

    std::mt19937 rng(0);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    const auto random_value = [&] { return distribution(rng); };
    std::generate(workload.queries.begin(), workload.queries.end(), random_value);
    for (std::size_t request = 0; request < sequence_lengths.size(); ++request) {
        auto &cache = workload.caches[request];
        cache.keys.resize(sequence_lengths[request] * elements_per_token);
        cache.values.resize(cache.keys.size());
        std::generate(cache.keys.begin(), cache.keys.end(), random_value);
        std::generate(cache.values.begin(), cache.values.end(), random_value);
    }
    return workload;
}

struct DeviceBatch {
    explicit DeviceBatch(const Workload &workload)
        : queries(workload.queries), lengths(workload.sequence_lengths), output(workload.queries.size()) {}

    DeviceBuffer<float> queries;
    DeviceBuffer<int> lengths;
    DeviceBuffer<float> output;
};

void poison_buffer(float *device, std::size_t elements) {
    // All bits set is a NaN in FP32, so reading padding or omitting an output fails validation.
    check_cuda(cudaMemset(device, 0xff, elements * sizeof(float)), "initialize GPU padding");
}

void upload_cache_slice(const RequestCache &cache, std::size_t host_offset, std::size_t count,
                        float *device_keys, float *device_values) {
    check_cuda(cudaMemcpy(device_keys, cache.keys.data() + host_offset, count * sizeof(float), cudaMemcpyHostToDevice),
               "upload key cache");
    check_cuda(cudaMemcpy(device_values, cache.values.data() + host_offset, count * sizeof(float), cudaMemcpyHostToDevice),
               "upload value cache");
}

struct Measurement {
    float milliseconds;
    float max_abs_error;
};

template <typename Launch>
std::vector<Measurement> check_and_time_gpu(Launch launch, DeviceBatch &device, const std::vector<float> &expected,
                                            const char *kernel, int block_size, TimingPlan timing) {
    poison_buffer(device.output.data(), expected.size());
    launch();
    test::finish_kernel(kernel);
    const auto actual = device.output.download();
    float max_abs_error = 0;
    for (std::size_t element = 0; element < expected.size(); ++element) {
        const float error = std::fabs(actual[element] - expected[element]);
        if (!(error <= output_tolerance)) {
            std::fprintf(stderr, "%s (block size %d) failed CPU check at element %zu: got %g, expected %g\n",
                         kernel, block_size, element, actual[element], expected[element]);
            std::exit(EXIT_FAILURE);
        }
        max_abs_error = std::max(max_abs_error, error);
    }

    std::vector<Measurement> measurements;
    measurements.reserve(timing.trials);
    for (int warmup = 0; warmup < timing.warmup_launches; ++warmup) launch();

    cudaEvent_t start, stop;
    check_cuda(cudaEventCreate(&start), "create start event");
    check_cuda(cudaEventCreate(&stop), "create stop event");
    for (int trial = 0; trial < timing.trials; ++trial) {
        check_cuda(cudaEventRecord(start), "record start event");
        for (int launch_index = 0; launch_index < timing.launches_per_trial; ++launch_index) launch();
        check_cuda(cudaEventRecord(stop), "record stop event");
        check_cuda(cudaEventSynchronize(stop), kernel);
        check_cuda(cudaGetLastError(), kernel);

        float milliseconds;
        check_cuda(cudaEventElapsedTime(&milliseconds, start, stop), "measure kernel time");
        measurements.push_back({milliseconds / static_cast<float>(timing.launches_per_trial), max_abs_error});
    }
    check_cuda(cudaEventDestroy(start), "destroy start event");
    check_cuda(cudaEventDestroy(stop), "destroy stop event");
    return measurements;
}

std::vector<Measurement> time_contiguous(const Workload &workload, DeviceBatch &device,
                                         const std::vector<float> &expected, TimingPlan timing) {
    const int max_length = workload.max_length();
    const std::size_t request_stride = max_length * elements_per_token;
    const std::size_t cache_elements = workload.caches.size() * request_stride;
    DeviceBuffer<float> keys(cache_elements), values(cache_elements);
    poison_buffer(keys.data(), cache_elements);
    poison_buffer(values.data(), cache_elements);

    for (std::size_t request = 0; request < workload.caches.size(); ++request) {
        const auto &cache = workload.caches[request];
        const std::size_t offset = request * request_stride;
        upload_cache_slice(cache, 0, cache.keys.size(), keys.data() + offset, values.data() + offset);
    }

    const auto launch = [&] {
        attention_gpu(device.queries.data(), keys.data(), values.data(), device.lengths.data(), device.output.data(),
                      workload.batch_size(), max_length, num_heads, head_dim);
    };
    return check_and_time_gpu(launch, device, expected, "contiguous", max_length, timing);
}

int blocks_needed(int length, int block_size) {
    return 1 + (length - 1) / block_size;
}

struct PagedLayout {
    int block_size;
    int pool_blocks;
    // Physical IDs in request order, with each request's pages in logical order.
    std::vector<int> physical_blocks;
};

std::vector<Measurement> time_paged_layout(const Workload &workload, DeviceBatch &device,
                                           const std::vector<float> &expected, const PagedLayout &layout,
                                           const char *label, TimingPlan timing) {
    const int block_size = layout.block_size;
    const int blocks_per_request = blocks_needed(workload.max_length(), block_size);
    const auto &lengths = workload.sequence_lengths;
    std::vector<int> tables(lengths.size() * blocks_per_request, -1);

    const std::size_t block_elements = block_size * elements_per_token;
    const std::size_t pool_elements = layout.pool_blocks * block_elements;
    DeviceBuffer<float> keys(pool_elements), values(pool_elements);
    poison_buffer(keys.data(), pool_elements);
    poison_buffer(values.data(), pool_elements);

    auto next_block = layout.physical_blocks.begin();
    for (std::size_t request = 0; request < lengths.size(); ++request) {
        const int block_count = blocks_needed(lengths[request], block_size);
        for (int logical_block = 0; logical_block < block_count; ++logical_block) {
            const int physical_block = *next_block++;
            tables[request * blocks_per_request + logical_block] = physical_block;

            const int first_token = logical_block * block_size;
            const int valid_tokens = std::min(block_size, lengths[request] - first_token);
            const std::size_t pool_offset = physical_block * block_elements;
            upload_cache_slice(workload.caches[request], first_token * elements_per_token,
                               valid_tokens * elements_per_token, keys.data() + pool_offset, values.data() + pool_offset);
        }
    }
    const DeviceBuffer<int> device_tables(tables);

    const auto launch = [&] {
        paged_attention_gpu(device.queries.data(), keys.data(), values.data(), device_tables.data(),
                            device.lengths.data(), device.output.data(), workload.batch_size(), blocks_per_request,
                            block_size, num_heads, head_dim);
    };
    return check_and_time_gpu(launch, device, expected, label, block_size, timing);
}

std::vector<Measurement> time_paged(const Workload &workload, DeviceBatch &device,
                                    const std::vector<float> &expected, int block_size, PageOrder order,
                                    TimingPlan timing) {
    int num_blocks = 0;
    for (const int length : workload.sequence_lengths) {
        num_blocks += blocks_needed(length, block_size);
    }
    PagedLayout layout{block_size, num_blocks, std::vector<int>(num_blocks)};
    auto &pages = layout.physical_blocks;
    std::iota(pages.begin(), pages.end(), 0);
    if (order == PageOrder::shuffled) {
        std::mt19937 rng(0);
        std::shuffle(pages.begin(), pages.end(), rng);
    }
    const char *label = order == PageOrder::ordered ? "paged (ordered)" : "paged";
    return time_paged_layout(workload, device, expected, layout, label, timing);
}

Measurement time_cpu(const Workload &workload, std::vector<float> &expected) {
    const auto start = std::chrono::steady_clock::now();
    for (std::size_t request = 0; request < workload.caches.size(); ++request) {
        const auto &cache = workload.caches[request];
        const std::size_t offset = request * elements_per_token;
        attention_cpu(workload.queries.data() + offset, cache.keys.data(), cache.values.data(), expected.data() + offset,
                      workload.sequence_lengths[request], num_heads, head_dim);
    }
    const auto stop = std::chrono::steady_clock::now();
    return {std::chrono::duration<float, std::milli>(stop - start).count(), 0};
}

void print_row(const char *kernel, const char *name, const Workload &workload, int block_size, Measurement measurement) {
    // Effective bandwidth uses the logical K and V bytes for the valid tokens.
    const double bytes = 2.0 * workload.total_tokens() * elements_per_token * sizeof(float);
    const double gb_per_s = bytes / (measurement.milliseconds * 1e6);
    std::printf("%s,%d,%d,%d,%.4f,%.1f,%s,%zu,%.3g\n", kernel, workload.batch_size(), workload.max_length(),
                block_size, measurement.milliseconds, gb_per_s, name, workload.total_tokens(), measurement.max_abs_error);
}

void print_report_trials(const char *name, const Workload &workload, int page_size, const char *layout,
                         const std::vector<Measurement> &measurements) {
    for (std::size_t trial = 0; trial < measurements.size(); ++trial) {
        const auto &measurement = measurements[trial];
        std::printf("%s,%d,%d,%zu,%d,%s,%zu,%.8f,%.3g\n", name, workload.batch_size(), workload.max_length(),
                    workload.total_tokens(), page_size, layout, trial + 1, measurement.milliseconds,
                    measurement.max_abs_error);
    }
}

PagedLayout read_layout(std::istream &input, int block_size, int pool_blocks, std::size_t occupied_blocks) {
    PagedLayout layout{block_size, pool_blocks, std::vector<int>(occupied_blocks)};
    for (int &block : layout.physical_blocks) {
        if (!(input >> block) || block < 0 || block >= pool_blocks) {
            throw std::invalid_argument("expected a physical page ID within the pool");
        }
    }
    return layout;
}

void benchmark_trace_layouts(std::istream &input) {
    int block_size = 0;
    int pool_blocks = 0;
    int case_count = 0;
    if (!(input >> block_size >> pool_blocks >> case_count) || block_size <= 0 || pool_blocks <= 0 ||
        case_count <= 0 || pool_blocks > std::numeric_limits<int>::max() / block_size) {
        throw std::invalid_argument("expected page size, pool page count, and case count");
    }

    std::puts(report_header);
    for (int experiment = 0; experiment < case_count; ++experiment) {
        std::string name;
        int batch_size = 0;
        if (!(input >> name >> batch_size) || name.find(',') != std::string::npos || batch_size <= 0 ||
            batch_size > pool_blocks) {
            throw std::invalid_argument("expected a CSV-safe case name and a valid batch size");
        }

        std::vector<int> lengths(batch_size);
        int occupied_blocks = 0;
        for (int &length : lengths) {
            if (!(input >> length) || length <= 0 || blocks_needed(length, block_size) > pool_blocks - occupied_blocks) {
                throw std::invalid_argument("expected positive sequence lengths fitting the pool");
            }
            occupied_blocks += blocks_needed(length, block_size);
        }

        const auto trace = read_layout(input, block_size, pool_blocks, occupied_blocks);
        const auto ordered = read_layout(input, block_size, pool_blocks, occupied_blocks);
        const auto shuffled = read_layout(input, block_size, pool_blocks, occupied_blocks);
        const auto &ordered_blocks = ordered.physical_blocks;
        if (!std::is_sorted(ordered_blocks.begin(), ordered_blocks.end()) ||
            std::adjacent_find(ordered_blocks.begin(), ordered_blocks.end()) != ordered_blocks.end() ||
            !std::is_permutation(trace.physical_blocks.begin(), trace.physical_blocks.end(), ordered_blocks.begin()) ||
            !std::is_permutation(shuffled.physical_blocks.begin(), shuffled.physical_blocks.end(), ordered_blocks.begin())) {
            throw std::invalid_argument("layouts must use the same unique physical pages, sorted in the ordered case");
        }

        const Workload workload = make_workload(lengths);
        std::vector<float> expected(workload.queries.size());
        DeviceBatch device(workload);
        time_cpu(workload, expected);
        print_report_trials(name.c_str(), workload, 0, "contiguous",
                            time_contiguous(workload, device, expected, report_timing));
        print_report_trials(name.c_str(), workload, block_size, "ordered",
                            time_paged_layout(workload, device, expected, ordered, "ordered", report_timing));
        print_report_trials(name.c_str(), workload, block_size, "trace",
                            time_paged_layout(workload, device, expected, trace, "trace", report_timing));
        print_report_trials(name.c_str(), workload, block_size, "shuffled",
                            time_paged_layout(workload, device, expected, shuffled, "shuffled", report_timing));
    }
}

void benchmark(const char *name, const std::vector<int> &sequence_lengths, bool report) {
    const Workload workload = make_workload(sequence_lengths);
    std::vector<float> expected(workload.queries.size());
    DeviceBatch device(workload);
    const auto cpu = time_cpu(workload, expected);

    if (report) {
        print_report_trials(name, workload, 0, "contiguous", time_contiguous(workload, device, expected, report_timing));
        for (int page_size : {8, 16, 32, 64}) {
            print_report_trials(name, workload, page_size, "ordered",
                                time_paged(workload, device, expected, page_size, PageOrder::ordered, report_timing));
            print_report_trials(name, workload, page_size, "shuffled",
                                time_paged(workload, device, expected, page_size, PageOrder::shuffled, report_timing));
        }
        return;
    }

    print_row("cpu", name, workload, workload.max_length(), cpu);
    print_row("contiguous", name, workload, workload.max_length(),
              time_contiguous(workload, device, expected, legacy_timing).front());
    for (int block_size : {8, 16, 32, 64, 128}) {
        print_row("paged", name, workload, block_size,
                  time_paged(workload, device, expected, block_size, PageOrder::shuffled, legacy_timing).front());
    }
}

void benchmark_comparison_workload(int batch_size, int context_length, std::initializer_list<int> ordered_sizes,
                                    std::initializer_list<int> shuffled_sizes) {
    const Workload workload = make_workload(std::vector<int>(batch_size, context_length));
    std::vector<float> expected(workload.queries.size());
    DeviceBatch device(workload);
    time_cpu(workload, expected);

    print_report_trials("uniform", workload, 0, "contiguous",
                        time_contiguous(workload, device, expected, comparison_timing));
    for (int page_size : ordered_sizes) {
        print_report_trials("uniform", workload, page_size, "ordered",
                            time_paged(workload, device, expected, page_size, PageOrder::ordered, comparison_timing));
    }
    for (int page_size : shuffled_sizes) {
        print_report_trials("uniform", workload, page_size, "shuffled",
                            time_paged(workload, device, expected, page_size, PageOrder::shuffled, comparison_timing));
    }
}

void benchmark_comparison() {
    std::puts(report_header);
    benchmark_comparison_workload(32, 2048, {8, 16, 32, 64}, {1, 8, 16, 32, 64, 128});
    for (int context_length : {128, 256, 512, 1024, 2048, 4096, 8192}) {
        benchmark_comparison_workload(16, context_length, {}, {16});
    }
}

} // namespace

int main(int argc, char *argv[]) {
    if (argc == 2 && std::string_view(argv[1]) == "--trace-layout") {
        try {
            benchmark_trace_layouts(std::cin);
        } catch (const std::exception &error) {
            std::fprintf(stderr, "bench_attention: %s\n", error.what());
            return EXIT_FAILURE;
        }
        return EXIT_SUCCESS;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--comparison") {
        benchmark_comparison();
        return EXIT_SUCCESS;
    }
    const bool report = argc == 2 && std::string_view(argv[1]) == "--report";
    if (argc != 1 && !report) {
        std::fprintf(stderr, "Usage: %s [--report | --trace-layout | --comparison]\n", argv[0]);
        return EXIT_FAILURE;
    }
    std::puts(report ? report_header
                     : "kernel,batch_size,seq_len,block_size,ms,gb_per_s,workload,total_tokens,max_abs_error");
    for (int batch_size : {8, 32}) {
        for (int seq_len : {512, 2048}) {
            benchmark("uniform", std::vector<int>(batch_size, seq_len), report);
        }
    }
    benchmark("mixed", {129, 257, 511}, report);
}
