#pragma once
#include "gqs/queues/common.cuh"

#ifndef GQS_USE_INTERNAL_GWFQ
#define GQS_USE_INTERNAL_GWFQ 0
#endif

#if !GQS_USE_INTERNAL_GWFQ
#define cycle_cmp gwfq_cycle_cmp
#include "../../../external/user_queues/gwf_ring.hpp"
#undef cycle_cmp
#endif

namespace gqs {
namespace queues {

#if !GQS_USE_INTERNAL_GWFQ

#ifndef GQS_GWFQ_CAPACITY
#define GQS_GWFQ_CAPACITY 16384u
#endif

#ifndef GQS_GWFQ_THRIDX_BITS
#define GQS_GWFQ_THRIDX_BITS 14
#endif

static_assert((GQS_GWFQ_CAPACITY & (GQS_GWFQ_CAPACITY - 1u)) == 0u,
              "GQS_GWFQ_CAPACITY must be a power of two");

struct GWFQQueue {
    using Slot = unsigned long long;
    using Config = wf_config<GQS_GWFQ_THRIDX_BITS>;
    using Impl = wf_mpmc_t<Config, GQS_GWFQ_CAPACITY>;
    static constexpr uint32_t kCapacity = GQS_GWFQ_CAPACITY;
    static constexpr uint32_t kMaxThreads = Config::MAX_THREADS;

    Impl impl;

    __device__ void device_init(Slot*, QueueInitParams) {
        if (threadIdx.x == 0) {
            wf_mpmc_init<Config, GQS_GWFQ_CAPACITY>(&impl);
        }
        __syncthreads();
    }

    __device__ QStatus enqueue(uint64_t value, ThreadStats& st) {
        bool ok = Enqueue_Ptr<Config, GQS_GWFQ_CAPACITY>(&impl, value);
        if (!ok) {
            ++st.boundary_checks;
            return QStatus::Full;
        }
        ++st.cas_attempts;
        return QStatus::Success;
    }

    __device__ QStatus dequeue(uint64_t& value, ThreadStats& st) {
        bool ok = Dequeue_Ptr<Config, GQS_GWFQ_CAPACITY>(&impl, &value);
        if (!ok) {
            ++st.boundary_checks;
            return QStatus::Empty;
        }
        ++st.cas_attempts;
        return QStatus::Success;
    }
};

#else

struct GWFQSlot {
    unsigned long long seq;
    unsigned long long data;
};

// Internal bounded FAA/ticket stressor. This is useful as a safety fallback,
// but the default build above uses the uploaded wait-free queue implementation.
struct GWFQQueue {
    using Slot = GWFQSlot;

    Slot* slots;
    uint32_t capacity;
    uint32_t mask;
    uint32_t log2_capacity;
    uint32_t enq_patience;
    uint32_t deq_patience;
    unsigned long long tail_ticket;
    unsigned long long head_ticket;
    int32_t count;
    uint32_t _pad1;

    __device__ void device_init(Slot* storage, QueueInitParams p) {
        slots = storage;
        capacity = p.capacity;
        mask = p.mask;
        log2_capacity = p.log2_capacity;
        enq_patience = p.enq_patience;
        deq_patience = p.deq_patience;
        if (threadIdx.x == 0) {
            tail_ticket = 0ULL;
            head_ticket = 0ULL;
            count = 0;
        }
        for (uint32_t i = threadIdx.x; i < capacity; i += blockDim.x) {
            slots[i].seq = static_cast<unsigned long long>(i);
            slots[i].data = 0ULL;
        }
        __syncthreads();
    }

    __device__ GQS_FORCEINLINE bool wait_seq(Slot* cell, uint64_t expected, uint32_t patience, ThreadStats& st) {
        uint32_t iter = 0u;
        #pragma unroll 1
        while (atomic_load_u64(&cell->seq) != expected) {
            if (patience_expired(iter++, patience)) return false;
            polite_spin(st);
        }
        return true;
    }

    __device__ QStatus enqueue(uint64_t value, ThreadStats& st) {
        int32_t old = atomicAdd(&count, 1);
        if (old >= static_cast<int32_t>(capacity)) {
            atomicAdd(&count, -1);
            ++st.boundary_checks;
            return QStatus::Full;
        }
        uint64_t ticket = static_cast<uint64_t>(atomicAdd(&tail_ticket, 1ULL));
        Slot* cell = &slots[ticket & mask];
        if (!wait_seq(cell, ticket, enq_patience, st)) {
            atomicAdd(&count, -1);
            ++st.boundary_checks;
            return QStatus::Busy;
        }
        cell->data = static_cast<unsigned long long>(value);
        __threadfence();
        atomic_store_u64(&cell->seq, ticket + 1ULL);
        return QStatus::Success;
    }

    __device__ QStatus dequeue(uint64_t& value, ThreadStats& st) {
        int32_t old = atomicAdd(&count, -1);
        if (old <= 0) {
            atomicAdd(&count, 1);
            ++st.boundary_checks;
            return QStatus::Empty;
        }
        uint64_t ticket = static_cast<uint64_t>(atomicAdd(&head_ticket, 1ULL));
        Slot* cell = &slots[ticket & mask];
        if (!wait_seq(cell, ticket + 1ULL, deq_patience, st)) {
            ++st.boundary_checks;
            return QStatus::Busy;
        }
        value = static_cast<uint64_t>(cell->data);
        __threadfence();
        atomic_store_u64(&cell->seq, ticket + static_cast<uint64_t>(capacity));
        return QStatus::Success;
    }
};

#endif

} // namespace queues
} // namespace gqs
