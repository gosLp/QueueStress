#pragma once
#include "gqs/queues/common.cuh"

#ifndef GQS_USE_INTERNAL_GLFQ
#define GQS_USE_INTERNAL_GLFQ 0
#endif

#if !GQS_USE_INTERNAL_GLFQ
// Use the user's tested fast_queue_gpu GLFQ path by default.  It is kept in
// external/user_queues and wrapped here to expose the same stress-harness API.
#include "../../../external/user_queues/glf_queue.hpp"
#endif

namespace gqs {
namespace queues {

#if !GQS_USE_INTERNAL_GLFQ

struct GLFQQueue {
    // The external GLFQ owns its storage internally. Slot exists only so the
    // generic harness can allocate a dummy storage buffer for all queues.
    using Slot = unsigned long long;

    fq_mpmc_t impl;
    uint32_t reported_capacity;
    uint32_t _pad0;

    __device__ void device_init(Slot*, QueueInitParams) {
        if (threadIdx.x == 0) {
            fq_init(&impl);
            reported_capacity = FQ_N;
        }
        __syncthreads();
    }

    __device__ QStatus enqueue(uint64_t value, ThreadStats& st) {
        bool ok = fq_enqueue_ptr(&impl, value);
        if (!ok) {
            ++st.boundary_checks;
            return QStatus::Full;
        }
        // The wrapped queue performs FAA/CAS internally; increment a coarse
        // software marker so CSV analysis can still identify it as atomic-heavy.
        ++st.cas_attempts;
        return QStatus::Success;
    }

    __device__ QStatus dequeue(uint64_t& value, ThreadStats& st) {
        bool ok = fq_dequeue_ptr(&impl, &value);
        if (!ok) {
            ++st.boundary_checks;
            return QStatus::Empty;
        }
        ++st.cas_attempts;
        return QStatus::Success;
    }
};

#else

struct GLFQSlot {
    unsigned long long seq;
    unsigned long long data;
};

// Internal fallback: bounded MPMC ring with per-slot sequence numbers and CAS
// reservation on Head/Tail. Enable with EXTRA_FLAGS="-DGQS_USE_INTERNAL_GLFQ=1".
struct GLFQQueue {
    using Slot = GLFQSlot;

    Slot* slots;
    uint32_t capacity;
    uint32_t mask;
    uint32_t log2_capacity;
    uint32_t probe_patience;
    unsigned long long enqueue_pos;
    unsigned long long dequeue_pos;

    __device__ void device_init(Slot* storage, QueueInitParams p) {
        slots = storage;
        capacity = p.capacity;
        mask = p.mask;
        log2_capacity = p.log2_capacity;
        probe_patience = p.probe_patience;
        if (threadIdx.x == 0) {
            enqueue_pos = 0ULL;
            dequeue_pos = 0ULL;
        }
        for (uint32_t i = threadIdx.x; i < capacity; i += blockDim.x) {
            slots[i].seq = static_cast<unsigned long long>(i);
            slots[i].data = 0ULL;
        }
        __syncthreads();
    }

    __device__ QStatus enqueue(uint64_t value, ThreadStats& st) {
        uint64_t pos = atomic_load_u64(&enqueue_pos);
        Slot* cell = nullptr;
        uint32_t iter = 0u;
        #pragma unroll 1
        for (;;) {
            if (patience_expired(iter++, probe_patience)) return QStatus::Busy;
            cell = &slots[pos & mask];
            uint64_t seq = atomic_load_u64(&cell->seq);
            int64_t dif = static_cast<int64_t>(seq) - static_cast<int64_t>(pos);
            if (dif == 0) {
                bool ok = atomic_cas_u64(&enqueue_pos, pos, pos + 1ULL);
                stat_cas(st, ok);
                if (ok) break;
                pos = atomic_load_u64(&enqueue_pos);
                polite_spin(st);
            } else if (dif < 0) {
                ++st.boundary_checks;
                return QStatus::Full;
            } else {
                pos = atomic_load_u64(&enqueue_pos);
                polite_spin(st);
            }
        }
        cell->data = static_cast<unsigned long long>(value);
        __threadfence();
        atomic_store_u64(&cell->seq, pos + 1ULL);
        return QStatus::Success;
    }

    __device__ QStatus dequeue(uint64_t& value, ThreadStats& st) {
        uint64_t pos = atomic_load_u64(&dequeue_pos);
        Slot* cell = nullptr;
        uint32_t iter = 0u;
        #pragma unroll 1
        for (;;) {
            if (patience_expired(iter++, probe_patience)) return QStatus::Busy;
            cell = &slots[pos & mask];
            uint64_t seq = atomic_load_u64(&cell->seq);
            int64_t dif = static_cast<int64_t>(seq) - static_cast<int64_t>(pos + 1ULL);
            if (dif == 0) {
                bool ok = atomic_cas_u64(&dequeue_pos, pos, pos + 1ULL);
                stat_cas(st, ok);
                if (ok) break;
                pos = atomic_load_u64(&dequeue_pos);
                polite_spin(st);
            } else if (dif < 0) {
                ++st.boundary_checks;
                return QStatus::Empty;
            } else {
                pos = atomic_load_u64(&dequeue_pos);
                polite_spin(st);
            }
        }
        value = static_cast<uint64_t>(cell->data);
        __threadfence();
        atomic_store_u64(&cell->seq, pos + static_cast<uint64_t>(capacity));
        return QStatus::Success;
    }
};

#endif

} // namespace queues
} // namespace gqs
