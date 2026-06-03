#pragma once
#include <cstdint>

namespace gqs {

enum class QueueKind : uint32_t {
    BWD  = 0,
    BQ   = 1,
    GLFQ = 2,
    GWFQ = 3,
    SFQ  = 4
};

enum class WorkloadKind : uint32_t {
    Mixed         = 0,
    PingPong      = 1,
    Boundary      = 2,
    Memory        = 3,
    Compute       = 4,
    BankConflict  = 5,
    FillDrain     = 6
};

enum class ShardMode : uint32_t {
    Global = 0,
    Block  = 1,
    Random = 2
};

enum class QStatus : uint32_t {
    Success = 0,
    Full    = 1,
    Empty   = 2,
    Busy    = 3
};

struct DeviceConfig {
    uint32_t num_threads;
    uint32_t ops_per_thread;
    uint32_t producer_pct;
    uint32_t workload;
    uint32_t shard_mode;
    uint32_t shards;
    uint32_t payload_words;
    uint32_t payload_items;
    uint32_t compute_iters;
    uint32_t bank_stride;
    uint32_t bank_words;
    uint32_t batch_size;
    uint32_t seed;
    uint32_t max_queue_spins;     // safety valve for retry-before-reservation loops
    uint32_t active_lane_mode;    // reserved for future warp/wavefront mode sweeps
};

struct ThreadStats {
    unsigned long long enq_success;
    unsigned long long deq_success;
    unsigned long long enq_fail;
    unsigned long long deq_fail;
    unsigned long long full_returns;
    unsigned long long empty_returns;
    unsigned long long busy_returns;
    unsigned long long cas_attempts;
    unsigned long long cas_failures;
    unsigned long long spin_iters;
    unsigned long long boundary_checks;
    unsigned long long payload_loads;
    unsigned long long payload_stores;
    unsigned long long shared_ops;
    unsigned long long checksum;
};

inline const char* queue_name(QueueKind k) {
    switch (k) {
        case QueueKind::BWD:  return "bwd";
        case QueueKind::BQ:   return "bq";
        case QueueKind::GLFQ: return "glfq";
        case QueueKind::GWFQ: return "gwfq";
        case QueueKind::SFQ:  return "sfq";
        default: return "unknown";
    }
}

inline const char* workload_name(WorkloadKind w) {
    switch (w) {
        case WorkloadKind::Mixed:        return "mixed";
        case WorkloadKind::PingPong:     return "pingpong";
        case WorkloadKind::Boundary:     return "boundary";
        case WorkloadKind::Memory:       return "memory";
        case WorkloadKind::Compute:      return "compute";
        case WorkloadKind::BankConflict: return "bank";
        case WorkloadKind::FillDrain:    return "filldrain";
        default: return "unknown";
    }
}

} // namespace gqs
