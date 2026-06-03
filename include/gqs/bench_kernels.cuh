#pragma once
#include "gqs/platform.hpp"
#include "gqs/config.hpp"
#include "gqs/queues/broker.cuh"
#include "gqs/queues/glfq.cuh"
#include "gqs/queues/gwfq.cuh"
#include "gqs/queues/sfq.cuh"

namespace gqs {

template <typename QueueT>
__global__ void init_queues_kernel(QueueT* queues,
                                   typename QueueT::Slot* storage,
                                   queues::QueueInitParams p,
                                   uint32_t shards) {
    uint32_t qid = blockIdx.x;
    if (qid >= shards) return;
    queues[qid].device_init(storage + static_cast<size_t>(qid) * p.capacity, p);
}

__device__ GQS_FORCEINLINE uint32_t choose_shard(const DeviceConfig& cfg, uint32_t tid, uint64_t salt) {
    if (cfg.shards <= 1u) return 0u;
    if (cfg.shard_mode == static_cast<uint32_t>(ShardMode::Block)) {
        return blockIdx.x % cfg.shards;
    }
    if (cfg.shard_mode == static_cast<uint32_t>(ShardMode::Random)) {
        return static_cast<uint32_t>(mix64((static_cast<uint64_t>(tid) << 32) ^ salt)) % cfg.shards;
    }
    return 0u;
}

template <typename QueueT>
__device__ GQS_FORCEINLINE void payload_store_then_enqueue(QueueT* q,
                                                           const DeviceConfig& cfg,
                                                           uint64_t* payload,
                                                           uint64_t item,
                                                           ThreadStats& st,
                                                           uint64_t& checksum) {
    uint64_t idx = (item - 1ULL) % static_cast<uint64_t>(cfg.payload_items);
    uint64_t base = idx * static_cast<uint64_t>(cfg.payload_words);
    if (cfg.payload_words != 0u) {
        #pragma unroll 1
        for (uint32_t w = 0; w < cfg.payload_words; ++w) {
            payload[base + w] = mix64(item + static_cast<uint64_t>(w));
            ++st.payload_stores;
        }
    }
    QStatus s = q->enqueue(item, st);
    queues::add_status_stats(s, st, true);
    checksum ^= static_cast<uint64_t>(s) + 0x100000001b3ULL * item;
}

template <typename QueueT>
__device__ GQS_FORCEINLINE void dequeue_then_payload_load(QueueT* q,
                                                          const DeviceConfig& cfg,
                                                          uint64_t* payload,
                                                          ThreadStats& st,
                                                          uint64_t& checksum) {
    uint64_t item = 0ULL;
    QStatus s = q->dequeue(item, st);
    queues::add_status_stats(s, st, false);
    if (s == QStatus::Success) {
        uint64_t idx = (item - 1ULL) % static_cast<uint64_t>(cfg.payload_items);
        uint64_t base = idx * static_cast<uint64_t>(cfg.payload_words);
        uint64_t acc = item;
        if (cfg.payload_words != 0u) {
            #pragma unroll 1
            for (uint32_t w = 0; w < cfg.payload_words; ++w) {
                acc ^= payload[base + w];
                ++st.payload_loads;
            }
        }
        if (cfg.compute_iters != 0u) {
            acc ^= compute_spin(acc, static_cast<int>(cfg.compute_iters));
        }
        checksum ^= acc;
    } else {
        checksum ^= static_cast<uint64_t>(s) + 0x9e3779b97f4a7c15ULL;
    }
}

__device__ GQS_FORCEINLINE void shared_bank_probe(const DeviceConfig& cfg,
                                                  volatile uint32_t* smem,
                                                  ThreadStats& st,
                                                  uint64_t& checksum) {
    if (cfg.bank_stride == 0u || cfg.bank_words == 0u) return;
    uint32_t idx = (threadIdx.x * cfg.bank_stride) % cfg.bank_words;
    uint32_t v = static_cast<uint32_t>(checksum) ^ (threadIdx.x + 1u);
    smem[idx] = smem[idx] + v;
    checksum ^= static_cast<uint64_t>(smem[idx]);
    ++st.shared_ops;
}

template <typename QueueT>
__global__ void queue_stress_kernel(QueueT* queues,
                                    DeviceConfig cfg,
                                    ThreadStats* thread_stats,
                                    uint64_t* payload,
                                    uint64_t* sink) {
    extern __shared__ uint32_t smem_raw[];
    volatile uint32_t* smem = smem_raw;
    if (cfg.bank_words != 0u) {
        for (uint32_t i = threadIdx.x; i < cfg.bank_words; i += blockDim.x) {
            smem_raw[i] = 0u;
        }
        __syncthreads();
    }

    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= cfg.num_threads) return;

    ThreadStats st{};
    uint64_t checksum = mix64(static_cast<uint64_t>(tid) ^ cfg.seed);
    uint32_t total_ops = cfg.ops_per_thread;
    uint32_t batch = cfg.batch_size == 0u ? 1u : cfg.batch_size;
    WorkloadKind wk = static_cast<WorkloadKind>(cfg.workload);

    #pragma unroll 1
    for (uint32_t i = 0; i < total_ops; ++i) {
        uint64_t salt = (static_cast<uint64_t>(i) << 32) ^ checksum;
        uint32_t shard = choose_shard(cfg, tid, salt);
        QueueT* q = &queues[shard];

        if (wk == WorkloadKind::PingPong) {
            #pragma unroll 1
            for (uint32_t b = 0; b < batch; ++b) {
                uint64_t item = (static_cast<uint64_t>(tid) * total_ops * batch + static_cast<uint64_t>(i) * batch + b) + 1ULL;
                payload_store_then_enqueue(q, cfg, payload, item, st, checksum);
                dequeue_then_payload_load(q, cfg, payload, st, checksum);
                shared_bank_probe(cfg, smem, st, checksum);
            }
        } else if (wk == WorkloadKind::Boundary) {
            bool producer = ((tid * 9973u + cfg.seed) % 100u) < cfg.producer_pct;
            #pragma unroll 1
            for (uint32_t b = 0; b < batch; ++b) {
                uint64_t item = (static_cast<uint64_t>(tid) * total_ops * batch + static_cast<uint64_t>(i) * batch + b) + 1ULL;
                if (producer) payload_store_then_enqueue(q, cfg, payload, item, st, checksum);
                else dequeue_then_payload_load(q, cfg, payload, st, checksum);
                shared_bank_probe(cfg, smem, st, checksum);
            }
        } else if (wk == WorkloadKind::FillDrain) {
            bool fill_phase = (i < (total_ops / 2u));
            bool producer = fill_phase ? (((tid + cfg.seed) & 1u) == 0u) : (((tid + cfg.seed) & 1u) != 0u);
            #pragma unroll 1
            for (uint32_t b = 0; b < batch; ++b) {
                uint64_t item = (static_cast<uint64_t>(tid) * total_ops * batch + static_cast<uint64_t>(i) * batch + b) + 1ULL;
                if (producer) payload_store_then_enqueue(q, cfg, payload, item, st, checksum);
                else dequeue_then_payload_load(q, cfg, payload, st, checksum);
                shared_bank_probe(cfg, smem, st, checksum);
            }
        } else {
            // Mixed, Memory, Compute, BankConflict all use a probabilistic
            // producer/consumer split. The aspect is controlled by payload_words,
            // compute_iters, or bank_stride.
            #pragma unroll 1
            for (uint32_t b = 0; b < batch; ++b) {
                uint64_t item = (static_cast<uint64_t>(tid) * total_ops * batch + static_cast<uint64_t>(i) * batch + b) + 1ULL;
                uint32_t r = static_cast<uint32_t>(mix64(item ^ checksum) % 100ULL);
                if (r < cfg.producer_pct) payload_store_then_enqueue(q, cfg, payload, item, st, checksum);
                else dequeue_then_payload_load(q, cfg, payload, st, checksum);
                shared_bank_probe(cfg, smem, st, checksum);
            }
        }
    }

    st.checksum = checksum;
    thread_stats[tid] = st;
    if ((tid & 255u) == 0u) {
        sink[tid >> 8u] = checksum;
    }
}

// Minimal STREAM-like kernels for a local sustained-memory baseline. This is
// not a replacement for official BabelStream; it is a quick in-project sanity
// check and normalization aid when BabelStream is unavailable.
__global__ void stream_copy_kernel(double* a, const double* b, uint64_t n) {
    uint64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = gridDim.x * blockDim.x;
    for (uint64_t i = tid; i < n; i += stride) a[i] = b[i];
}

__global__ void stream_scale_kernel(double* a, const double* b, double scalar, uint64_t n) {
    uint64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = gridDim.x * blockDim.x;
    for (uint64_t i = tid; i < n; i += stride) a[i] = scalar * b[i];
}

__global__ void stream_add_kernel(double* a, const double* b, const double* c, uint64_t n) {
    uint64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = gridDim.x * blockDim.x;
    for (uint64_t i = tid; i < n; i += stride) a[i] = b[i] + c[i];
}

__global__ void stream_triad_kernel(double* a, const double* b, const double* c, double scalar, uint64_t n) {
    uint64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = gridDim.x * blockDim.x;
    for (uint64_t i = tid; i < n; i += stride) a[i] = b[i] + scalar * c[i];
}

} // namespace gqs
