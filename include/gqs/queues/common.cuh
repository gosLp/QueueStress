#pragma once
#include "gqs/platform.hpp"
#include "gqs/config.hpp"

namespace gqs {
namespace queues {

struct QueueInitParams {
    uint32_t capacity;
    uint32_t mask;
    uint32_t log2_capacity;
    uint32_t max_threads;
    uint32_t enq_patience;
    uint32_t deq_patience;
    uint32_t probe_patience;
    uint32_t _pad;
};

__device__ GQS_FORCEINLINE void add_status_stats(QStatus s, ThreadStats& st, bool is_enqueue) {
    if (s == QStatus::Success) {
        if (is_enqueue) ++st.enq_success; else ++st.deq_success;
    } else {
        if (is_enqueue) ++st.enq_fail; else ++st.deq_fail;
        if (s == QStatus::Full) ++st.full_returns;
        else if (s == QStatus::Empty) ++st.empty_returns;
        else ++st.busy_returns;
    }
}

__device__ GQS_FORCEINLINE void stat_cas(ThreadStats& st, bool ok) {
    ++st.cas_attempts;
    if (!ok) ++st.cas_failures;
}

__device__ GQS_FORCEINLINE void polite_spin(ThreadStats& st, uint32_t spins = 1u) {
    st.spin_iters += spins;
#if defined(__CUDA_ARCH__)
    __nanosleep(16);
#else
    #pragma unroll
    for (int i = 0; i < 4; ++i) { __asm__ volatile(""); }
#endif
}

__device__ GQS_FORCEINLINE bool patience_expired(uint32_t iter, uint32_t patience) {
    return (patience != 0u) && (iter >= patience);
}

} // namespace queues
} // namespace gqs
