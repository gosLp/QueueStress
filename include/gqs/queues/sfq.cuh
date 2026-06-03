#pragma once
#include "gqs/queues/common.cuh"

namespace gqs {
namespace queues {

struct SFQSlot {
    unsigned long long id;
    unsigned long long data;
};

// Scalable-FIFO-style queue stressor: a ticketed ring with per-slot phase IDs.
// This variant uses non-blocking operations so boundary pressure becomes visible
// as Full/Empty/Busy instead of silently spinning forever.
struct SFQQueue {
    using Slot = SFQSlot;

    Slot* slots;
    uint32_t capacity;
    uint32_t mask;
    uint32_t log2_capacity;
    uint32_t _pad0;
    unsigned long long head;
    unsigned long long tail;

    __device__ void device_init(Slot* storage, QueueInitParams p) {
        slots = storage;
        capacity = p.capacity;
        mask = p.mask;
        log2_capacity = p.log2_capacity;
        if (threadIdx.x == 0) {
            head = 0ULL;
            tail = 0ULL;
        }
        for (uint32_t i = threadIdx.x; i < capacity; i += blockDim.x) {
            slots[i].id = 0ULL;
            slots[i].data = 0ULL;
        }
        __syncthreads();
    }

    __device__ QStatus enqueue(uint64_t value, ThreadStats& st) {
        uint64_t ticket = atomic_load_u64(&tail);
        uint32_t target = static_cast<uint32_t>(ticket) & mask;
        uint64_t id = (ticket >> log2_capacity) * 2ULL;
        uint64_t slot_id = atomic_load_u64(&slots[target].id);
        if (slot_id != id) {
            ++st.boundary_checks;
            return QStatus::Full;
        }
        bool ok = atomic_cas_u64(&tail, ticket, ticket + 1ULL);
        stat_cas(st, ok);
        if (!ok) return QStatus::Busy;
        slots[target].data = static_cast<unsigned long long>(value);
        __threadfence();
        atomic_store_u64(&slots[target].id, id + 1ULL);
        return QStatus::Success;
    }

    __device__ QStatus dequeue(uint64_t& value, ThreadStats& st) {
        uint64_t ticket = atomic_load_u64(&head);
        uint32_t target = static_cast<uint32_t>(ticket) & mask;
        uint64_t id = (ticket >> log2_capacity) * 2ULL + 1ULL;
        uint64_t slot_id = atomic_load_u64(&slots[target].id);
        if (slot_id != id) {
            ++st.boundary_checks;
            return QStatus::Empty;
        }
        bool ok = atomic_cas_u64(&head, ticket, ticket + 1ULL);
        stat_cas(st, ok);
        if (!ok) return QStatus::Busy;
        value = static_cast<uint64_t>(slots[target].data);
        __threadfence();
        atomic_store_u64(&slots[target].id, id + 1ULL);
        return QStatus::Success;
    }
};

} // namespace queues
} // namespace gqs
