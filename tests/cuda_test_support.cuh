#pragma once

#include "test_support.hpp"

#include <cuda_runtime.h>

namespace test {

inline void check_cuda(cudaError_t status, const char *operation) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "FAIL %s: %s\n", operation, cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

inline void finish_kernel(const char *kernel) {
    check_cuda(cudaGetLastError(), kernel);
    check_cuda(cudaDeviceSynchronize(), kernel);
}

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t size) : size_(size) {
        check_cuda(cudaMalloc(&data_, size_ * sizeof(T)), "allocate device buffer");
    }

    explicit DeviceBuffer(const std::vector<T> &values) : DeviceBuffer(values.size()) {
        upload(values);
    }

    ~DeviceBuffer() {
        check_cuda(cudaFree(data_), "free device buffer");
    }

    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;

    T *data() { return data_; }
    const T *data() const { return data_; }

    void upload(const std::vector<T> &values) {
        expect(values.size() <= size_, "upload fits in device buffer");
        check_cuda(cudaMemcpy(data_, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice),
                   "upload device buffer");
    }

    std::vector<T> download() const {
        std::vector<T> values(size_);
        check_cuda(cudaMemcpy(values.data(), data_, size_ * sizeof(T), cudaMemcpyDeviceToHost),
                   "download device buffer");
        return values;
    }

private:
    std::size_t size_;
    T *data_ = nullptr;
};

} // namespace test
