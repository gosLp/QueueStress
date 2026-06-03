#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__CUDACC__) && !defined(__HIPCC__)
  #include <cuda_runtime.h>
  #define GQS_BACKEND_CUDA 1
  #define GQS_BACKEND_NAME "CUDA"
  using gqsError_t = cudaError_t;
  static constexpr gqsError_t gqsSuccess = cudaSuccess;
  #define gqsMalloc              cudaMalloc
  #define gqsFree                cudaFree
  #define gqsMemcpy              cudaMemcpy
  #define gqsMemcpyHostToDevice  cudaMemcpyHostToDevice
  #define gqsMemcpyDeviceToHost  cudaMemcpyDeviceToHost
  #define gqsMemcpyDeviceToDevice cudaMemcpyDeviceToDevice
  #define gqsMemset              cudaMemset
  #define gqsDeviceSynchronize   cudaDeviceSynchronize
  #define gqsGetErrorString      cudaGetErrorString
  #define gqsGetDevice           cudaGetDevice
  #define gqsGetDeviceProperties cudaGetDeviceProperties
  using gqsDeviceProp = cudaDeviceProp;
  #define gqsEvent_t             cudaEvent_t
  #define gqsEventCreate         cudaEventCreate
  #define gqsEventDestroy        cudaEventDestroy
  #define gqsEventRecord         cudaEventRecord
  #define gqsEventSynchronize    cudaEventSynchronize
  #define gqsEventElapsedTime    cudaEventElapsedTime
  #define GQS_KERNEL_LAUNCH(kernel, grid, block, shmem, stream, ...) \
      kernel<<<grid, block, shmem, stream>>>(__VA_ARGS__)
#elif defined(__HIPCC__)
  #include <hip/hip_runtime.h>
  #define GQS_BACKEND_HIP 1
  #define GQS_BACKEND_NAME "HIP"
  using gqsError_t = hipError_t;
  static constexpr gqsError_t gqsSuccess = hipSuccess;
  #define gqsMalloc              hipMalloc
  #define gqsFree                hipFree
  #define gqsMemcpy              hipMemcpy
  #define gqsMemcpyHostToDevice  hipMemcpyHostToDevice
  #define gqsMemcpyDeviceToHost  hipMemcpyDeviceToHost
  #define gqsMemcpyDeviceToDevice hipMemcpyDeviceToDevice
  #define gqsMemset              hipMemset
  #define gqsDeviceSynchronize   hipDeviceSynchronize
  #define gqsGetErrorString      hipGetErrorString
  #define gqsGetDevice           hipGetDevice
  #define gqsGetDeviceProperties hipGetDeviceProperties
  using gqsDeviceProp = hipDeviceProp_t;
  #define gqsEvent_t             hipEvent_t
  #define gqsEventCreate         hipEventCreate
  #define gqsEventDestroy        hipEventDestroy
  #define gqsEventRecord         hipEventRecord
  #define gqsEventSynchronize    hipEventSynchronize
  #define gqsEventElapsedTime    hipEventElapsedTime
  #define GQS_KERNEL_LAUNCH(kernel, grid, block, shmem, stream, ...) \
      hipLaunchKernelGGL(kernel, grid, block, shmem, stream, __VA_ARGS__)
#else
  #error "Compile GPUQueueStress with nvcc or hipcc."
#endif

#ifndef GQS_FORCEINLINE
#define GQS_FORCEINLINE __forceinline__
#endif

#define GQS_CHECK(call) do { \
    gqsError_t _err = (call); \
    if (_err != gqsSuccess) { \
        std::fprintf(stderr, "GPU error %s:%d: %s\n", __FILE__, __LINE__, gqsGetErrorString(_err)); \
        std::exit(1); \
    } \
} while (0)

namespace gqs {

inline uint32_t ceil_div_u32(uint32_t a, uint32_t b) {
    return (a + b - 1u) / b;
}

inline uint32_t next_power_of_two(uint32_t v) {
    if (v <= 1u) return 1u;
    --v;
    v |= v >> 1u;
    v |= v >> 2u;
    v |= v >> 4u;
    v |= v >> 8u;
    v |= v >> 16u;
    return v + 1u;
}

inline bool is_power_of_two(uint32_t v) {
    return v && ((v & (v - 1u)) == 0u);
}

inline uint32_t ilog2_pow2(uint32_t v) {
    uint32_t r = 0u;
    while (v > 1u) { v >>= 1u; ++r; }
    return r;
}

inline const char* device_name() {
    static char name[256] = {0};
    int dev = 0;
    if (gqsGetDevice(&dev) != gqsSuccess) {
        std::snprintf(name, sizeof(name), "unknown");
        return name;
    }
    gqsDeviceProp prop{};
    if (gqsGetDeviceProperties(&prop, dev) != gqsSuccess) {
        std::snprintf(name, sizeof(name), "unknown");
        return name;
    }
    std::snprintf(name, sizeof(name), "%s", prop.name);
    return name;
}

inline int device_sms() {
    int dev = 0;
    if (gqsGetDevice(&dev) != gqsSuccess) return 0;
    gqsDeviceProp prop{};
    if (gqsGetDeviceProperties(&prop, dev) != gqsSuccess) return 0;
#if defined(GQS_BACKEND_CUDA)
    return prop.multiProcessorCount;
#else
    return prop.multiProcessorCount;
#endif
}

__device__ GQS_FORCEINLINE uint32_t atomic_load_u32(uint32_t* p) {
    return atomicAdd(p, 0u);
}

__device__ GQS_FORCEINLINE int32_t atomic_load_i32(int32_t* p) {
    return atomicAdd(p, 0);
}

__device__ GQS_FORCEINLINE uint64_t atomic_load_u64(unsigned long long* p) {
    return static_cast<uint64_t>(atomicAdd(p, 0ULL));
}

__device__ GQS_FORCEINLINE bool atomic_cas_u32(uint32_t* p, uint32_t expected, uint32_t desired) {
    return atomicCAS(p, expected, desired) == expected;
}

__device__ GQS_FORCEINLINE bool atomic_cas_u64(unsigned long long* p,
                                               uint64_t expected,
                                               uint64_t desired) {
    return static_cast<uint64_t>(atomicCAS(p,
                                           static_cast<unsigned long long>(expected),
                                           static_cast<unsigned long long>(desired))) == expected;
}

__device__ GQS_FORCEINLINE void atomic_store_u32(uint32_t* p, uint32_t v) {
    atomicExch(p, v);
}

__device__ GQS_FORCEINLINE void atomic_store_u64(unsigned long long* p, uint64_t v) {
    atomicExch(p, static_cast<unsigned long long>(v));
}

__device__ GQS_FORCEINLINE uint32_t lane_id() {
    return static_cast<uint32_t>(threadIdx.x % warpSize);
}

__device__ GQS_FORCEINLINE uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ GQS_FORCEINLINE uint64_t compute_spin(uint64_t seed, int iters) {
    uint64_t x = seed ^ 0xd1b54a32d192ed03ULL;
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        x = (x * 2862933555777941757ULL) + 3037000493ULL;
        x ^= (x >> 29);
    }
    return x;
}

} // namespace gqs
