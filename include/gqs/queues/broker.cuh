#pragma once
#include "gqs/queues/common.cuh"

#ifndef GQS_USE_INTERNAL_BROKER
#define GQS_USE_INTERNAL_BROKER 0
#endif

#if !GQS_USE_INTERNAL_BROKER
#include "../../../external/user_queues/bq.hpp"
#endif

namespace gqs {
namespace queues {

#if !GQS_USE_INTERNAL_BROKER

#ifndef GQS_BROKER_CAPACITY
#define GQS_BROKER_CAPACITY 32768u
#endif

#ifndef GQS_BROKER_MAX_THREADS
#define GQS_BROKER_MAX_THREADS 262144u
#endif

static_assert((GQS_BROKER_CAPACITY & (GQS_BROKER_CAPACITY - 1u)) == 0u,
              "GQS_BROKER_CAPACITY must be a power of two");

__device__ GQS_FORCEINLINE QStatus broker_status_to_gqs(bq::QueueStatus s) {
    switch (s) {
        case bq::QueueStatus::Success: return QStatus::Success;
        case bq::QueueStatus::Full:    return QStatus::Full;
        case bq::QueueStatus::Empty:   return QStatus::Empty;
        default:                       return QStatus::Busy;
    }
}

struct BQQueue {
    using Slot = unsigned long long;
    using Impl = bq::BrokerQueue<uint64_t, GQS_BROKER_CAPACITY, GQS_BROKER_MAX_THREADS>;
    static constexpr uint32_t kCapacity = GQS_BROKER_CAPACITY;

    Impl impl;

    __device__ void device_init(Slot*, QueueInitParams) {
        impl.device_init_cooperative();
    }

    __device__ QStatus enqueue(uint64_t value, ThreadStats& st) {
        bq::QueueStatus s = impl.enqueue(value);
        if (s != bq::QueueStatus::Success) ++st.boundary_checks;
        return broker_status_to_gqs(s);
    }

    __device__ QStatus dequeue(uint64_t& value, ThreadStats& st) {
        bq::QueueStatus s = impl.dequeue(value);
        if (s != bq::QueueStatus::Success) ++st.boundary_checks;
        return broker_status_to_gqs(s);
    }
};

struct BWDQueue {
    using Slot = unsigned long long;
    using Impl = bq::BrokerQueue<uint64_t, GQS_BROKER_CAPACITY, GQS_BROKER_MAX_THREADS>;
    static constexpr uint32_t kCapacity = GQS_BROKER_CAPACITY;

    Impl impl;

    __device__ void device_init(Slot*, QueueInitParams) {
        impl.device_init_cooperative();
    }

    __device__ QStatus enqueue(uint64_t value, ThreadStats& st) {
        bq::QueueStatus s = impl.enqueue_bwd(value);
        if (s != bq::QueueStatus::Success) ++st.boundary_checks;
        return broker_status_to_gqs(s);
    }

    __device__ QStatus dequeue(uint64_t& value, ThreadStats& st) {
        bq::QueueStatus s = impl.dequeue_bwd(value);
        if (s != bq::QueueStatus::Success) ++st.boundary_checks;
        return broker_status_to_gqs(s);
    }
};

#else

struct BrokerSlot {
    unsigned long long data;
    uint32_t ticket;
    uint32_t pad;
};

struct BrokerBase {
    using Slot = BrokerSlot;

    Slot* slots;
    uint32_t capacity;
    uint32_t mask;
    uint32_t log2_capacity;
    uint32_t half_max_threads;
    union {
        struct {
            volatile uint32_t head;
            volatile uint32_t tail;
        };
        unsigned long long head_tail_packed;
    };
    int32_t count;
    uint32_t _pad;

    __device__ void device_init(Slot* storage, QueueInitParams p) {
        slots = storage;
        capacity = p.capacity;
        mask = p.mask;
        log2_capacity = p.log2_capacity;
        half_max_threads = p.max_threads / 2u;
        if (threadIdx.x == 0) {
            head_tail_packed = 0ULL;
            count = 0;
        }
        for (uint32_t i = threadIdx.x; i < capacity; i += blockDim.x) {
            slots[i].data = 0ULL;
            slots[i].ticket = 0u;
            slots[i].pad = 0u;
        }
        __syncthreads();
    }

    __device__ GQS_FORCEINLINE void load_ht(uint32_t& h, uint32_t& t) const {
        unsigned long long ht =
            atomicAdd(const_cast<unsigned long long*>(&head_tail_packed), 0ULL);
        h = static_cast<uint32_t>(ht & 0xffffffffULL);
        t = static_cast<uint32_t>((ht >> 32u) & 0xffffffffULL);
    }

    __device__ GQS_FORCEINLINE bool ensure_enqueue(ThreadStats& st) {
        int32_t snapshot = atomic_load_i32(&count);
        #pragma unroll 1
        for (;;) {
            if (snapshot >= static_cast<int32_t>(capacity)) return false;
            int32_t old = atomicAdd(&count, 1);
            if (old < static_cast<int32_t>(capacity)) return true;
            snapshot = atomicAdd(&count, -1) - 1;
            polite_spin(st);
        }
    }

    __device__ GQS_FORCEINLINE bool ensure_dequeue(ThreadStats& st) {
        int32_t snapshot = atomic_load_i32(&count);
        #pragma unroll 1
        for (;;) {
            if (snapshot <= 0) return false;
            int32_t old = atomicAdd(&count, -1);
            if (old > 0) return true;
            snapshot = atomicAdd(&count, 1) + 1;
            polite_spin(st);
        }
    }

    __device__ GQS_FORCEINLINE void wait_ticket(uint32_t idx, uint32_t expected, ThreadStats& st) {
        #pragma unroll 1
        while (atomic_load_u32(&slots[idx].ticket) != expected) {
            polite_spin(st);
        }
    }

    __device__ GQS_FORCEINLINE void put_data(uint64_t value, ThreadStats& st) {
        uint32_t pos = atomicAdd(const_cast<uint32_t*>(&tail), 1u);
        uint32_t idx = pos & mask;
        uint32_t lap = pos >> log2_capacity;
        uint32_t expected = 2u * lap;
        wait_ticket(idx, expected, st);
        slots[idx].data = static_cast<unsigned long long>(value);
        __threadfence();
        atomic_store_u32(&slots[idx].ticket, expected + 1u);
    }

    __device__ GQS_FORCEINLINE uint64_t read_data(ThreadStats& st) {
        uint32_t pos = atomicAdd(const_cast<uint32_t*>(&head), 1u);
        uint32_t idx = pos & mask;
        uint32_t lap = pos >> log2_capacity;
        uint32_t expected = 2u * lap + 1u;
        wait_ticket(idx, expected, st);
        uint64_t value = static_cast<uint64_t>(slots[idx].data);
        __threadfence();
        atomic_store_u32(&slots[idx].ticket, 2u * (lap + 1u));
        return value;
    }
};

struct BWDQueue : public BrokerBase {
    __device__ QStatus enqueue(uint64_t value, ThreadStats& st) {
        if (!ensure_enqueue(st)) {
            ++st.boundary_checks;
            return QStatus::Full;
        }
        put_data(value, st);
        return QStatus::Success;
    }
    __device__ QStatus dequeue(uint64_t& value, ThreadStats& st) {
        if (!ensure_dequeue(st)) {
            ++st.boundary_checks;
            return QStatus::Empty;
        }
        value = read_data(st);
        return QStatus::Success;
    }
};

struct BQQueue : public BrokerBase {
    __device__ QStatus enqueue(uint64_t value, ThreadStats& st) {
        while (!ensure_enqueue(st)) {
            uint32_t h = 0u;
            uint32_t t = 0u;
            load_ht(h, t);
            uint32_t d = t - h;
            if (d >= capacity && d < capacity + half_max_threads) {
                ++st.boundary_checks;
                return QStatus::Full;
            }
            polite_spin(st);
        }
        put_data(value, st);
        return QStatus::Success;
    }
    __device__ QStatus dequeue(uint64_t& value, ThreadStats& st) {
        while (!ensure_dequeue(st)) {
            uint32_t h = 0u;
            uint32_t t = 0u;
            load_ht(h, t);
            uint32_t d = t - h - 1u;
            if (d >= capacity + half_max_threads) {
                ++st.boundary_checks;
                return QStatus::Empty;
            }
            polite_spin(st);
        }
        value = read_data(st);
        return QStatus::Success;
    }
};

#endif

} // namespace queues
} // namespace gqs
