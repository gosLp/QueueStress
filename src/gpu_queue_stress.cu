#include "gqs/platform.hpp"
#include "gqs/config.hpp"
#include "gqs/bench_kernels.cuh"

#include <algorithm>
#include <cinttypes>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <cmath>
#include <numeric>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace gqs;

struct Options {
    std::string queue = "all";
    std::string workload = "mixed";
    std::string aspect = "";
    std::string shard_mode = "global";
    std::string csv_path = "";
    bool append = false;
    bool print_header = true;
    bool run_stream = false;
    bool only_stream = false;
    bool run_transfer = false;
    bool only_transfer = false;
    bool list_recommendations = false;
    bool user_set_queue = false;
    bool user_set_workload = false;
    bool user_set_blocks = false;
    bool user_set_threads = false;
    bool user_set_ops = false;
    bool user_set_capacity = false;
    bool user_set_shards = false;
    bool user_set_producer_pct = false;
    bool user_set_payload_words = false;
    bool user_set_compute_iters = false;
    bool user_set_bank_stride = false;
    bool user_set_bank_words = false;
    bool user_set_batch_size = false;

    uint32_t blocks = 0;          // 0 => 4x SMs
    uint32_t threads = 256;
    uint32_t ops = 1024;
    uint32_t repeats = 3;
    uint32_t warmup = 0;
    uint32_t capacity = 32768;
    uint32_t shards = 1;
    uint32_t producer_pct = 50;
    uint32_t payload_words = 0;
    uint32_t payload_items = 0;
    uint32_t compute_iters = 0;
    uint32_t bank_stride = 0;
    uint32_t bank_words = 0;
    uint32_t batch_size = 1;
    uint32_t seed = 1;
    uint32_t extra_shmem_bytes = 0;
#if defined(GQS_BACKEND_CUDA)
    uint32_t enq_patience = 4096;
    uint32_t deq_patience = 16384;
    uint32_t probe_patience = 2048;
#else
    uint32_t enq_patience = 2048;
    uint32_t deq_patience = 8192;
    uint32_t probe_patience = 2048;
#endif
    uint32_t max_queue_spins = 0; // 0 => use per-queue patience fields
    uint64_t stream_elements = 1ULL << 26; // 512 MiB per array for double
    uint64_t transfer_bytes = 256ULL << 20;
};

static void usage(const char* argv0) {
    std::cerr <<
        "GPUQueueStress: queue-based GPU subsystem stress benchmark\n\n"
        "Usage:\n"
        "  " << argv0 << " [options]\n\n"
        "Core options:\n"
        "  --queue bwd|bq|glfq|gwfq|sfq|all\n"
        "  --workload mixed|pingpong|boundary|memory|compute|bank|filldrain|all\n"
        "  --aspect memory_bw|l2_atomic|faa_ticket|boundary|sm_compute|bank_conflict|occupancy|fairness\n"
        "  --blocks N                  default: 4 * SM count\n"
        "  --threads N                 threads per block, default 256\n"
        "  --ops N                     outer loop iterations per thread, default 1024\n"
        "  --batch-size N              queue ops per outer iteration, default 1\n"
        "  --capacity N                queue capacity per shard, power of two, default 32768\n"
        "  --shards N                  number of queues, default 1\n"
        "  --shard-mode global|block|random\n"
        "  --producer-pct N            producer probability, default 50\n"
        "  --payload-words N           64-bit payload words touched per item\n"
        "  --payload-items N           payload item slots, default max(capacity*shards*4, 1M)\n"
        "  --compute-iters N           integer ALU iterations after successful dequeue\n"
        "  --bank-stride N             shared-memory bank probe stride; 0 disables\n"
        "  --bank-words N              shared-memory words used by bank probe\n"
        "  --extra-shmem-bytes N       extra dynamic shared memory to lower occupancy\n"
        "  --enq-patience N            internal GWFQ enqueue slot-wait patience; external GWFQ uses compile-time WF_ENQ_PATIENCE\n"
        "  --deq-patience N            internal GWFQ dequeue slot-wait patience; external GWFQ uses compile-time WF_DEQ_PATIENCE\n"
        "  --probe-patience N          GLFQ retry patience before returning Busy; 0 means unbounded\n"
        "  --repeats N                 measured repeats, default 3\n"
        "  --warmup N                  warmup repeats, default 0\n"
        "  --csv FILE                  write/append CSV output\n"
        "  --append                    append to CSV\n"
        "  --no-header                 suppress CSV header\n"
        "  --stream-baseline           run in-project STREAM-like memory baseline\n"
        "  --only-stream               run only the in-project STREAM-like baseline\n"
        "  --stream-elements N         elements per stream array\n"
        "  --transfer-baseline         run H2D/D2H/D2D transfer baseline\n"
        "  --only-transfer             run only transfer baseline\n"
        "  --transfer-bytes N          transfer size in bytes, default 256MiB\n"
        "  --list-recommendations      print aspect-to-test recommendations\n"
        "  --help\n";
}

static std::string arg_value(int& i, int argc, char** argv) {
    if (i + 1 >= argc) {
        std::cerr << "Missing value for " << argv[i] << "\n";
        std::exit(2);
    }
    return std::string(argv[++i]);
}

static uint32_t u32_arg(int& i, int argc, char** argv) {
    return static_cast<uint32_t>(std::stoul(arg_value(i, argc, argv)));
}

static uint64_t u64_arg(int& i, int argc, char** argv) {
    return static_cast<uint64_t>(std::stoull(arg_value(i, argc, argv)));
}

static Options parse_args(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string a(argv[i]);
        if (a == "--help" || a == "-h") { usage(argv[0]); std::exit(0); }
        else if (a == "--queue") { o.queue = arg_value(i, argc, argv); o.user_set_queue = true; }
        else if (a == "--workload") { o.workload = arg_value(i, argc, argv); o.user_set_workload = true; }
        else if (a == "--aspect") o.aspect = arg_value(i, argc, argv);
        else if (a == "--blocks") { o.blocks = u32_arg(i, argc, argv); o.user_set_blocks = true; }
        else if (a == "--threads") { o.threads = u32_arg(i, argc, argv); o.user_set_threads = true; }
        else if (a == "--ops") { o.ops = u32_arg(i, argc, argv); o.user_set_ops = true; }
        else if (a == "--batch-size") { o.batch_size = u32_arg(i, argc, argv); o.user_set_batch_size = true; }
        else if (a == "--capacity") { o.capacity = u32_arg(i, argc, argv); o.user_set_capacity = true; }
        else if (a == "--shards") { o.shards = u32_arg(i, argc, argv); o.user_set_shards = true; }
        else if (a == "--shard-mode") o.shard_mode = arg_value(i, argc, argv);
        else if (a == "--producer-pct") { o.producer_pct = u32_arg(i, argc, argv); o.user_set_producer_pct = true; }
        else if (a == "--payload-words") { o.payload_words = u32_arg(i, argc, argv); o.user_set_payload_words = true; }
        else if (a == "--payload-items") o.payload_items = u32_arg(i, argc, argv);
        else if (a == "--compute-iters") { o.compute_iters = u32_arg(i, argc, argv); o.user_set_compute_iters = true; }
        else if (a == "--bank-stride") { o.bank_stride = u32_arg(i, argc, argv); o.user_set_bank_stride = true; }
        else if (a == "--bank-words") { o.bank_words = u32_arg(i, argc, argv); o.user_set_bank_words = true; }
        else if (a == "--extra-shmem-bytes") o.extra_shmem_bytes = u32_arg(i, argc, argv);
        else if (a == "--enq-patience") o.enq_patience = u32_arg(i, argc, argv);
        else if (a == "--deq-patience") o.deq_patience = u32_arg(i, argc, argv);
        else if (a == "--probe-patience") o.probe_patience = u32_arg(i, argc, argv);
        else if (a == "--repeats") o.repeats = u32_arg(i, argc, argv);
        else if (a == "--warmup") o.warmup = u32_arg(i, argc, argv);
        else if (a == "--seed") o.seed = u32_arg(i, argc, argv);
        else if (a == "--csv") o.csv_path = arg_value(i, argc, argv);
        else if (a == "--append") o.append = true;
        else if (a == "--no-header") o.print_header = false;
        else if (a == "--stream-baseline") o.run_stream = true;
        else if (a == "--only-stream") { o.run_stream = true; o.only_stream = true; }
        else if (a == "--stream-elements") o.stream_elements = u64_arg(i, argc, argv);
        else if (a == "--transfer-baseline") o.run_transfer = true;
        else if (a == "--only-transfer") { o.run_transfer = true; o.only_transfer = true; }
        else if (a == "--transfer-bytes") o.transfer_bytes = u64_arg(i, argc, argv);
        else if (a == "--list-recommendations") o.list_recommendations = true;
        else {
            std::cerr << "Unknown option: " << a << "\n";
            usage(argv[0]);
            std::exit(2);
        }
    }
    return o;
}

static void apply_aspect_defaults(Options& o) {
    if (o.aspect.empty()) return;

    auto set_queue = [&](const char* v) { if (!o.user_set_queue) o.queue = v; };
    auto set_workload = [&](const char* v) { if (!o.user_set_workload) o.workload = v; };
    auto set_ops_cap = [&](uint32_t v) { if (!o.user_set_ops) o.ops = std::min(o.ops, v); };
    auto set_capacity_cap = [&](uint32_t v) { if (!o.user_set_capacity) o.capacity = std::min(o.capacity, v); };
    auto set_payload_words_min = [&](uint32_t v) { if (!o.user_set_payload_words) o.payload_words = std::max(o.payload_words, v); };
    auto set_payload_words_exact = [&](uint32_t v) { if (!o.user_set_payload_words) o.payload_words = v; };
    auto set_batch_min = [&](uint32_t v) { if (!o.user_set_batch_size) o.batch_size = std::max(o.batch_size, v); };
    auto set_producer = [&](uint32_t v) { if (!o.user_set_producer_pct) o.producer_pct = v; };
    auto set_shards = [&](uint32_t v) { if (!o.user_set_shards) o.shards = v; };

    if (o.aspect == "memory_bw") {
        // Queue-mediated memory traffic. This is intentionally not a replacement
        // for STREAM/BabelStream; it measures how much streaming payload traffic a
        // dynamic producer/consumer queue can sustain while doing queue metadata work.
        set_queue("glfq");
        set_workload("memory");
        set_payload_words_min(16u);
        set_batch_min(4u);
        set_producer(50u);
        if (!o.user_set_shards) o.shards = std::max(o.shards, 1u);
        set_ops_cap(256u);
    } else if (o.aspect == "l2_atomic") {
        set_queue("glfq");
        set_workload("mixed");
        set_payload_words_exact(0u);
        set_capacity_cap(4096u);
        set_producer(50u);
        set_shards(1u);
        set_ops_cap(256u);
        if (o.probe_patience == 0u) o.probe_patience = 2048u;
    } else if (o.aspect == "faa_ticket") {
        set_queue("gwfq");
        set_workload("mixed");
        set_payload_words_exact(0u);
        set_capacity_cap(8192u);
        set_producer(50u);
        set_shards(1u);
        set_ops_cap(256u);
    } else if (o.aspect == "boundary") {
        // Controlled full/empty pressure with producer skew. External Broker
        // queue capacity is compile-time; rebuild with a smaller
        // GQS_BROKER_CAPACITY for tiny-ring boundary experiments.
        set_queue("bq");
        set_workload("boundary");
        set_payload_words_exact(0u);
        set_capacity_cap(1024u);
        set_producer(90u);
        set_shards(1u);
        set_ops_cap(512u);
    } else if (o.aspect == "sm_compute") {
        set_queue("glfq");
        set_workload("compute");
        set_payload_words_exact(0u);
        if (!o.user_set_compute_iters) o.compute_iters = std::max(o.compute_iters, 512u);
        set_producer(50u);
        set_ops_cap(512u);
    } else if (o.aspect == "bank_conflict") {
        // Use a queue with high successful progress so the shared-memory/LDS probe
        // gets enough fixed work. The analyzer normalizes by shared_ops.
        set_queue("bwd");
        set_workload("bank");
        if (!o.user_set_bank_stride) o.bank_stride = o.bank_stride == 0u ? 32u : o.bank_stride;
        if (!o.user_set_bank_words) o.bank_words = o.bank_words == 0u ? 2048u : o.bank_words;
        set_payload_words_exact(0u);
        set_ops_cap(256u);
    } else if (o.aspect == "occupancy") {
        set_queue("all");
        set_workload("pingpong");
        set_payload_words_exact(0u);
        if (!o.user_set_compute_iters) o.compute_iters = 0;
        set_producer(50u);
        set_ops_cap(256u);
    } else if (o.aspect == "fairness") {
        set_queue("all");
        set_workload("mixed");
        set_payload_words_exact(0u);
        set_producer(50u);
        set_ops_cap(256u);
    } else {
        std::cerr << "Unknown --aspect " << o.aspect << "\n";
        std::exit(2);
    }
}


static QueueKind parse_queue_one(const std::string& s) {
    if (s == "bwd") return QueueKind::BWD;
    if (s == "bq") return QueueKind::BQ;
    if (s == "glfq") return QueueKind::GLFQ;
    if (s == "gwfq") return QueueKind::GWFQ;
    if (s == "sfq") return QueueKind::SFQ;
    std::cerr << "Unknown queue: " << s << "\n";
    std::exit(2);
}

static WorkloadKind parse_workload_one(const std::string& s) {
    if (s == "mixed") return WorkloadKind::Mixed;
    if (s == "pingpong") return WorkloadKind::PingPong;
    if (s == "boundary") return WorkloadKind::Boundary;
    if (s == "memory") return WorkloadKind::Memory;
    if (s == "compute") return WorkloadKind::Compute;
    if (s == "bank") return WorkloadKind::BankConflict;
    if (s == "filldrain") return WorkloadKind::FillDrain;
    std::cerr << "Unknown workload: " << s << "\n";
    std::exit(2);
}

static std::vector<QueueKind> queue_list(const std::string& s) {
    if (s == "all") return {QueueKind::BWD, QueueKind::BQ, QueueKind::GLFQ, QueueKind::GWFQ, QueueKind::SFQ};
    return {parse_queue_one(s)};
}

static std::vector<WorkloadKind> workload_list(const std::string& s) {
    if (s == "all") return {WorkloadKind::Mixed, WorkloadKind::PingPong, WorkloadKind::Boundary, WorkloadKind::Memory, WorkloadKind::Compute, WorkloadKind::BankConflict};
    return {parse_workload_one(s)};
}

static ShardMode parse_shard_mode(const std::string& s) {
    if (s == "global") return ShardMode::Global;
    if (s == "block") return ShardMode::Block;
    if (s == "random") return ShardMode::Random;
    std::cerr << "Unknown shard mode: " << s << "\n";
    std::exit(2);
}

static std::string csv_quote(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '"') out += "\"\"";
        else out += c;
    }
    out += "\"";
    return out;
}

static void print_recommendations(std::ostream& os) {
    os << "Aspect recommendation seeds:\n"
       << "  memory_bw      -> --aspect memory_bw      (GLFQ + payload traffic + batching; queue-mediated, not STREAM replacement)\n"
       << "  l2_atomic      -> --aspect l2_atomic      (GLFQ + global CAS/metadata contention)\n"
       << "  faa_ticket     -> --aspect faa_ticket     (GWFQ + FAA/ticket contention and slow-path/helping pressure)\n"
       << "  boundary       -> --aspect boundary       (BQ + producer skew; rebuild with smaller Broker capacity for tiny-ring pressure)\n"
       << "  sm_compute     -> --aspect sm_compute     (GLFQ + queue-fed compute loop)\n"
       << "  bank_conflict  -> --aspect bank_conflict  (BWD + fixed shared-memory/LDS bank probe)\n"
       << "  occupancy      -> --aspect occupancy      (all valid queues; sweep threads/block and shmem)\n"
       << "  fairness       -> --aspect fairness       (all valid queues; compare per-block work distribution)\n";
}

static void write_header(std::ostream& os) {
    os << "backend,gpu,queue,workload,repeat,blocks,threads_per_block,num_threads,capacity,shards,shard_mode,ops_per_thread,batch_size,producer_pct,payload_words,payload_items,compute_iters,bank_stride,bank_words,extra_shmem_bytes,kernel_ms,attempted_ops,successful_ops,enq_success,deq_success,enq_fail,deq_fail,full_returns,empty_returns,busy_returns,cas_attempts,cas_failures,spin_iters,boundary_checks,payload_loads,payload_stores,shared_ops,estimated_payload_gib_s,successful_mops_s,attempted_mops_s,success_rate,fail_rate,full_rate,empty_rate,busy_rate,boundary_rate,cas_per_attempt,cas_fail_per_attempt,spin_per_attempt,spin_per_success,payload_bytes,shared_ops_per_attempt,block_success_mean,block_success_stddev,block_success_cv,block_success_min,block_success_max,block_success_gini,checksum\n";
}



static uint32_t queue_effective_capacity(QueueKind qkind, uint32_t requested_capacity) {
    uint32_t cap = gqs::next_power_of_two(requested_capacity);
#if !GQS_USE_INTERNAL_BROKER
    if (qkind == QueueKind::BWD || qkind == QueueKind::BQ) {
        return static_cast<uint32_t>(GQS_BROKER_CAPACITY);
    }
#endif
#if !GQS_USE_INTERNAL_GLFQ
    if (qkind == QueueKind::GLFQ) return static_cast<uint32_t>(FQ_N);
#endif
#if !GQS_USE_INTERNAL_GWFQ
    if (qkind == QueueKind::GWFQ) return static_cast<uint32_t>(GQS_GWFQ_CAPACITY);
#endif
    return cap;
}

static uint32_t queue_hard_thread_limit(QueueKind qkind) {
#if !GQS_USE_INTERNAL_BROKER
    if (qkind == QueueKind::BWD || qkind == QueueKind::BQ) return static_cast<uint32_t>(GQS_BROKER_MAX_THREADS);
#endif
#if !GQS_USE_INTERNAL_GWFQ
    if (qkind == QueueKind::GWFQ) return queues::GWFQQueue::kMaxThreads;
#endif
    (void)qkind;
    return 0u;
}

static uint32_t queue_default_thread_limit(QueueKind qkind) {
    // Retry-heavy queues are good atomics probes, but launching every SM at
    // 4x occupancy on one global queue can turn a probe into a very long storm.
    // These caps are applied only when the user did not explicitly set --blocks.
    switch (qkind) {
        case QueueKind::GLFQ: return 32768u;
        case QueueKind::GWFQ: {
            uint32_t hard = queue_hard_thread_limit(qkind);
            return hard == 0u ? 16384u : hard;
        }
        case QueueKind::SFQ:  return 32768u;
        default: return 0u;
    }
}

static uint32_t queue_default_ops_cap(QueueKind qkind, WorkloadKind workload, uint32_t requested_ops, bool user_set_ops) {
    if (user_set_ops) return requested_ops;
    if (qkind == QueueKind::GLFQ || qkind == QueueKind::GWFQ) return std::min(requested_ops, 256u);
    if (qkind == QueueKind::SFQ) return std::min(requested_ops, 256u);
    if (workload == WorkloadKind::BankConflict) return std::min(requested_ops, 256u);
    return requested_ops;
}


struct FairnessStats {
    double mean = 0.0;
    double stddev = 0.0;
    double cv = 0.0;
    double min = 0.0;
    double max = 0.0;
    double gini = 0.0;
};

static FairnessStats compute_block_fairness(const std::vector<ThreadStats>& v,
                                            uint32_t blocks,
                                            uint32_t threads_per_block) {
    FairnessStats fs{};
    if (blocks == 0 || threads_per_block == 0 || v.empty()) return fs;
    std::vector<double> per_block(blocks, 0.0);
    for (uint32_t b = 0; b < blocks; ++b) {
        uint64_t begin = static_cast<uint64_t>(b) * threads_per_block;
        uint64_t end = std::min<uint64_t>(begin + threads_per_block, static_cast<uint64_t>(v.size()));
        double sum = 0.0;
        for (uint64_t i = begin; i < end; ++i) {
            sum += static_cast<double>(v[i].enq_success + v[i].deq_success);
        }
        per_block[b] = sum;
    }
    const double n = static_cast<double>(per_block.size());
    const double total = std::accumulate(per_block.begin(), per_block.end(), 0.0);
    fs.mean = total / n;
    fs.min = *std::min_element(per_block.begin(), per_block.end());
    fs.max = *std::max_element(per_block.begin(), per_block.end());
    double var = 0.0;
    for (double x : per_block) {
        double d = x - fs.mean;
        var += d * d;
    }
    fs.stddev = std::sqrt(var / n);
    fs.cv = fs.mean > 0.0 ? fs.stddev / fs.mean : 0.0;
    if (total > 0.0) {
        std::sort(per_block.begin(), per_block.end());
        double weighted = 0.0;
        for (size_t i = 0; i < per_block.size(); ++i) weighted += static_cast<double>(i + 1) * per_block[i];
        fs.gini = (2.0 * weighted) / (n * total) - (n + 1.0) / n;
        if (fs.gini < 0.0) fs.gini = 0.0;
    }
    return fs;
}

static ThreadStats reduce_stats(const std::vector<ThreadStats>& v) {
    ThreadStats r{};
    for (const auto& s : v) {
        r.enq_success += s.enq_success;
        r.deq_success += s.deq_success;
        r.enq_fail += s.enq_fail;
        r.deq_fail += s.deq_fail;
        r.full_returns += s.full_returns;
        r.empty_returns += s.empty_returns;
        r.busy_returns += s.busy_returns;
        r.cas_attempts += s.cas_attempts;
        r.cas_failures += s.cas_failures;
        r.spin_iters += s.spin_iters;
        r.boundary_checks += s.boundary_checks;
        r.payload_loads += s.payload_loads;
        r.payload_stores += s.payload_stores;
        r.shared_ops += s.shared_ops;
        r.checksum ^= s.checksum;
    }
    return r;
}

template <typename QueueT>
static void run_queue_typed(const Options& o,
                            QueueKind qkind,
                            WorkloadKind workload,
                            uint32_t repeat,
                            std::ostream& os) {
    const uint32_t sms = static_cast<uint32_t>(std::max(1, device_sms()));
    uint32_t blocks = o.blocks == 0 ? sms * 4u : o.blocks;
    const uint32_t limit = queue_default_thread_limit(qkind);
    if (!o.user_set_blocks && limit != 0u && blocks * o.threads > limit) {
        const uint32_t hard = queue_hard_thread_limit(qkind);
        if (hard != 0u) {
            if (o.threads > hard) {
                std::cerr << "Queue " << queue_name(qkind)
                          << " supports at most " << hard
                          << " participating threads; reduce --threads.\n";
                std::exit(2);
            }
            blocks = std::max(1u, limit / o.threads);
        } else {
            blocks = std::max(1u, (limit + o.threads - 1u) / o.threads);
        }
    }
    const uint32_t hard_limit = queue_hard_thread_limit(qkind);
    if (hard_limit != 0u && blocks * o.threads > hard_limit) {
        if (o.user_set_blocks) {
            std::cerr << "Queue " << queue_name(qkind)
                      << " supports at most " << hard_limit
                      << " participating threads, but --blocks * --threads is "
                      << (blocks * o.threads) << ". Reduce --blocks or --threads.\n";
            std::exit(2);
        }
        blocks = std::max(1u, hard_limit / o.threads);
    }
    const uint32_t num_threads = blocks * o.threads;
    const uint32_t effective_ops = queue_default_ops_cap(qkind, workload, o.ops, o.user_set_ops);
    const uint32_t capacity = queue_effective_capacity(qkind, o.capacity);
    const uint32_t shards = std::max(1u, o.shards);
    const uint32_t payload_items = o.payload_items == 0
        ? std::max<uint32_t>(capacity * shards * 4u, 1u << 20)
        : o.payload_items;

    QueueT* d_queues = nullptr;
    typename QueueT::Slot* d_storage = nullptr;
    ThreadStats* d_stats = nullptr;
    uint64_t* d_payload = nullptr;
    uint64_t* d_sink = nullptr;

    size_t storage_count = static_cast<size_t>(capacity) * shards;
    size_t payload_words_total = (o.payload_words == 0u) ? 1u : static_cast<size_t>(payload_items) * o.payload_words;
    size_t sink_words = (num_threads + 255u) / 256u;

    GQS_CHECK(gqsMalloc(reinterpret_cast<void**>(&d_queues), sizeof(QueueT) * shards));
    GQS_CHECK(gqsMalloc(reinterpret_cast<void**>(&d_storage), sizeof(typename QueueT::Slot) * storage_count));
    GQS_CHECK(gqsMalloc(reinterpret_cast<void**>(&d_stats), sizeof(ThreadStats) * num_threads));
    GQS_CHECK(gqsMalloc(reinterpret_cast<void**>(&d_sink), sizeof(uint64_t) * std::max<size_t>(1, sink_words)));
    GQS_CHECK(gqsMemset(d_sink, 0, sizeof(uint64_t) * std::max<size_t>(1, sink_words)));
    GQS_CHECK(gqsMalloc(reinterpret_cast<void**>(&d_payload), sizeof(uint64_t) * payload_words_total));
    GQS_CHECK(gqsMemset(d_payload, 0, sizeof(uint64_t) * payload_words_total));

    queues::QueueInitParams p{};
    p.capacity = capacity;
    p.mask = capacity - 1u;
    p.log2_capacity = gqs::ilog2_pow2(capacity);
    p.max_threads = num_threads;
    p.enq_patience = o.enq_patience;
    p.deq_patience = o.deq_patience;
    p.probe_patience = o.probe_patience;

    DeviceConfig cfg{};
    cfg.num_threads = num_threads;
    cfg.ops_per_thread = effective_ops;
    cfg.producer_pct = std::min(100u, o.producer_pct);
    cfg.workload = static_cast<uint32_t>(workload);
    cfg.shard_mode = static_cast<uint32_t>(parse_shard_mode(o.shard_mode));
    cfg.shards = shards;
    cfg.payload_words = o.payload_words;
    cfg.payload_items = payload_items;
    cfg.compute_iters = (workload == WorkloadKind::Compute) ? std::max(o.compute_iters, 1u) : o.compute_iters;
    cfg.bank_stride = (workload == WorkloadKind::BankConflict) ? std::max(o.bank_stride, 1u) : o.bank_stride;
    cfg.bank_words = (cfg.bank_stride != 0u) ? (o.bank_words == 0u ? 2048u : o.bank_words) : 0u;
    cfg.batch_size = std::max(1u, o.batch_size);
    cfg.seed = o.seed + repeat * 104729u;
    cfg.max_queue_spins = o.max_queue_spins;
    cfg.active_lane_mode = 0u;

    dim3 init_grid(shards);
    dim3 init_block(256);
    GQS_KERNEL_LAUNCH(init_queues_kernel<QueueT>, init_grid, init_block, 0, 0, d_queues, d_storage, p, shards);
    GQS_CHECK(gqsDeviceSynchronize());
    GQS_CHECK(gqsMemset(d_stats, 0, sizeof(ThreadStats) * num_threads));

    const size_t shmem_bytes = static_cast<size_t>(cfg.bank_words) * sizeof(uint32_t) + o.extra_shmem_bytes;
    gqsEvent_t start{}, stop{};
    GQS_CHECK(gqsEventCreate(&start));
    GQS_CHECK(gqsEventCreate(&stop));
    GQS_CHECK(gqsEventRecord(start, 0));
    GQS_KERNEL_LAUNCH(queue_stress_kernel<QueueT>, dim3(blocks), dim3(o.threads), shmem_bytes, 0,
                      d_queues, cfg, d_stats, d_payload, d_sink);
    GQS_CHECK(gqsEventRecord(stop, 0));
    GQS_CHECK(gqsEventSynchronize(stop));
    float ms = 0.0f;
    GQS_CHECK(gqsEventElapsedTime(&ms, start, stop));
    GQS_CHECK(gqsEventDestroy(start));
    GQS_CHECK(gqsEventDestroy(stop));

    std::vector<ThreadStats> h(num_threads);
    GQS_CHECK(gqsMemcpy(h.data(), d_stats, sizeof(ThreadStats) * num_threads, gqsMemcpyDeviceToHost));
    ThreadStats r = reduce_stats(h);

    const unsigned long long attempted = r.enq_success + r.deq_success + r.enq_fail + r.deq_fail;
    const unsigned long long success = r.enq_success + r.deq_success;
    const unsigned long long failures = r.enq_fail + r.deq_fail;
    const unsigned long long boundary_returns = r.full_returns + r.empty_returns;
    const double seconds = static_cast<double>(ms) * 1.0e-3;
    const double payload_bytes = static_cast<double>(r.payload_loads + r.payload_stores) * 8.0;
    const double gib_s = seconds > 0.0 ? payload_bytes / seconds / (1024.0 * 1024.0 * 1024.0) : 0.0;
    const double success_mops_s = seconds > 0.0 ? static_cast<double>(success) / seconds / 1.0e6 : 0.0;
    const double attempted_mops_s = seconds > 0.0 ? static_cast<double>(attempted) / seconds / 1.0e6 : 0.0;
    const double attempted_d = attempted ? static_cast<double>(attempted) : 0.0;
    const double success_d = success ? static_cast<double>(success) : 0.0;
    const double success_rate = attempted_d > 0.0 ? success_d / attempted_d : 0.0;
    const double fail_rate = attempted_d > 0.0 ? static_cast<double>(failures) / attempted_d : 0.0;
    const double full_rate = attempted_d > 0.0 ? static_cast<double>(r.full_returns) / attempted_d : 0.0;
    const double empty_rate = attempted_d > 0.0 ? static_cast<double>(r.empty_returns) / attempted_d : 0.0;
    const double busy_rate = attempted_d > 0.0 ? static_cast<double>(r.busy_returns) / attempted_d : 0.0;
    const double boundary_rate = attempted_d > 0.0 ? static_cast<double>(boundary_returns) / attempted_d : 0.0;
    const double cas_per_attempt = attempted_d > 0.0 ? static_cast<double>(r.cas_attempts) / attempted_d : 0.0;
    const double cas_fail_per_attempt = attempted_d > 0.0 ? static_cast<double>(r.cas_failures) / attempted_d : 0.0;
    const double spin_per_attempt = attempted_d > 0.0 ? static_cast<double>(r.spin_iters) / attempted_d : 0.0;
    const double spin_per_success = success_d > 0.0 ? static_cast<double>(r.spin_iters) / success_d : 0.0;
    const double shared_ops_per_attempt = attempted_d > 0.0 ? static_cast<double>(r.shared_ops) / attempted_d : 0.0;
    FairnessStats fs = compute_block_fairness(h, blocks, o.threads);

    os << csv_quote(GQS_BACKEND_NAME) << ','
       << csv_quote(device_name()) << ','
       << queue_name(qkind) << ','
       << workload_name(workload) << ','
       << repeat << ','
       << blocks << ','
       << o.threads << ','
       << num_threads << ','
       << capacity << ','
       << shards << ','
       << o.shard_mode << ','
       << effective_ops << ','
       << cfg.batch_size << ','
       << cfg.producer_pct << ','
       << cfg.payload_words << ','
       << cfg.payload_items << ','
       << cfg.compute_iters << ','
       << cfg.bank_stride << ','
       << cfg.bank_words << ','
       << o.extra_shmem_bytes << ','
       << std::fixed << std::setprecision(6) << ms << ','
       << attempted << ','
       << success << ','
       << r.enq_success << ','
       << r.deq_success << ','
       << r.enq_fail << ','
       << r.deq_fail << ','
       << r.full_returns << ','
       << r.empty_returns << ','
       << r.busy_returns << ','
       << r.cas_attempts << ','
       << r.cas_failures << ','
       << r.spin_iters << ','
       << r.boundary_checks << ','
       << r.payload_loads << ','
       << r.payload_stores << ','
       << r.shared_ops << ','
       << std::setprecision(6) << gib_s << ','
       << success_mops_s << ','
       << attempted_mops_s << ','
       << success_rate << ','
       << fail_rate << ','
       << full_rate << ','
       << empty_rate << ','
       << busy_rate << ','
       << boundary_rate << ','
       << cas_per_attempt << ','
       << cas_fail_per_attempt << ','
       << spin_per_attempt << ','
       << spin_per_success << ','
       << payload_bytes << ','
       << shared_ops_per_attempt << ','
       << fs.mean << ','
       << fs.stddev << ','
       << fs.cv << ','
       << fs.min << ','
       << fs.max << ','
       << fs.gini << ','
       << r.checksum << '\n';

    gqsFree(d_queues);
    gqsFree(d_storage);
    gqsFree(d_stats);
    gqsFree(d_payload);
    gqsFree(d_sink);
}

static void run_one_queue(const Options& o,
                          QueueKind qkind,
                          WorkloadKind workload,
                          uint32_t repeat,
                          std::ostream& os) {
    switch (qkind) {
        case QueueKind::BWD:  run_queue_typed<queues::BWDQueue>(o, qkind, workload, repeat, os); break;
        case QueueKind::BQ:   run_queue_typed<queues::BQQueue>(o, qkind, workload, repeat, os); break;
        case QueueKind::GLFQ: run_queue_typed<queues::GLFQQueue>(o, qkind, workload, repeat, os); break;
        case QueueKind::GWFQ: run_queue_typed<queues::GWFQQueue>(o, qkind, workload, repeat, os); break;
        case QueueKind::SFQ:  run_queue_typed<queues::SFQQueue>(o, qkind, workload, repeat, os); break;
        default: break;
    }
}

static void run_stream_baseline(const Options& o, std::ostream& os) {
    uint64_t n = o.stream_elements;
    double *a = nullptr, *b = nullptr, *c = nullptr;
    GQS_CHECK(gqsMalloc(reinterpret_cast<void**>(&a), sizeof(double) * n));
    GQS_CHECK(gqsMalloc(reinterpret_cast<void**>(&b), sizeof(double) * n));
    GQS_CHECK(gqsMalloc(reinterpret_cast<void**>(&c), sizeof(double) * n));
    GQS_CHECK(gqsMemset(a, 0, sizeof(double) * n));
    GQS_CHECK(gqsMemset(b, 1, sizeof(double) * n));
    GQS_CHECK(gqsMemset(c, 2, sizeof(double) * n));

    uint32_t sms = static_cast<uint32_t>(std::max(1, device_sms()));
    uint32_t blocks = o.blocks == 0 ? sms * 8u : o.blocks;
    uint32_t threads = o.threads;

    auto run_kernel = [&](const char* name, int kind, double bytes_per_elem) {
        for (uint32_t w = 0; w < o.warmup; ++w) {
            if (kind == 0) GQS_KERNEL_LAUNCH(stream_copy_kernel, dim3(blocks), dim3(threads), 0, 0, a, b, n);
            if (kind == 1) GQS_KERNEL_LAUNCH(stream_scale_kernel, dim3(blocks), dim3(threads), 0, 0, a, b, 3.0, n);
            if (kind == 2) GQS_KERNEL_LAUNCH(stream_add_kernel, dim3(blocks), dim3(threads), 0, 0, a, b, c, n);
            if (kind == 3) GQS_KERNEL_LAUNCH(stream_triad_kernel, dim3(blocks), dim3(threads), 0, 0, a, b, c, 3.0, n);
            GQS_CHECK(gqsDeviceSynchronize());
        }
        for (uint32_t r = 0; r < o.repeats; ++r) {
            gqsEvent_t start{}, stop{};
            GQS_CHECK(gqsEventCreate(&start));
            GQS_CHECK(gqsEventCreate(&stop));
            GQS_CHECK(gqsEventRecord(start, 0));
            if (kind == 0) GQS_KERNEL_LAUNCH(stream_copy_kernel, dim3(blocks), dim3(threads), 0, 0, a, b, n);
            if (kind == 1) GQS_KERNEL_LAUNCH(stream_scale_kernel, dim3(blocks), dim3(threads), 0, 0, a, b, 3.0, n);
            if (kind == 2) GQS_KERNEL_LAUNCH(stream_add_kernel, dim3(blocks), dim3(threads), 0, 0, a, b, c, n);
            if (kind == 3) GQS_KERNEL_LAUNCH(stream_triad_kernel, dim3(blocks), dim3(threads), 0, 0, a, b, c, 3.0, n);
            GQS_CHECK(gqsEventRecord(stop, 0));
            GQS_CHECK(gqsEventSynchronize(stop));
            float ms = 0.0f;
            GQS_CHECK(gqsEventElapsedTime(&ms, start, stop));
            GQS_CHECK(gqsEventDestroy(start));
            GQS_CHECK(gqsEventDestroy(stop));
            double seconds = ms * 1.0e-3;
            double gib_s = (bytes_per_elem * static_cast<double>(n)) / seconds / (1024.0 * 1024.0 * 1024.0);
            os << csv_quote(GQS_BACKEND_NAME) << ','
               << csv_quote(device_name()) << ','
               << "stream" << ',' << name << ',' << r << ','
               << blocks << ',' << threads << ',' << blocks * threads << ','
               << 0 << ',' << 0 << ',' << "global" << ',' << 0 << ',' << 0 << ',' << 0 << ','
               << 0 << ',' << n << ',' << 0 << ',' << 0 << ',' << 0 << ',' << 0 << ','
               << std::fixed << std::setprecision(6) << ms << ','
               << 0 << ',' << 0 << ',' << 0 << ',' << 0 << ',' << 0 << ',' << 0 << ','
               << 0 << ',' << 0 << ',' << 0 << ',' << 0 << ',' << 0 << ',' << 0 << ',' << 0 << ','
               << 0 << ',' << 0 << ',' << 0 << ','
               << std::setprecision(6) << gib_s << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0 << '\n';
        }
    };

    run_kernel("copy", 0, 2.0 * sizeof(double));
    run_kernel("scale", 1, 2.0 * sizeof(double));
    run_kernel("add", 2, 3.0 * sizeof(double));
    run_kernel("triad", 3, 3.0 * sizeof(double));

    gqsFree(a);
    gqsFree(b);
    gqsFree(c);
}


static void run_transfer_baseline(const Options& o, std::ostream& os) {
    const uint64_t bytes = o.transfer_bytes;
    std::vector<unsigned char> h_src(bytes, 0x5a);
    std::vector<unsigned char> h_dst(bytes, 0x00);
    unsigned char* d_a = nullptr;
    unsigned char* d_b = nullptr;
    GQS_CHECK(gqsMalloc(reinterpret_cast<void**>(&d_a), bytes));
    GQS_CHECK(gqsMalloc(reinterpret_cast<void**>(&d_b), bytes));
    GQS_CHECK(gqsMemset(d_a, 0, bytes));
    GQS_CHECK(gqsMemset(d_b, 0, bytes));

    auto measure = [&](const char* name, int kind, uint32_t repeat, bool emit) {
        auto t0 = std::chrono::high_resolution_clock::now();
        if (kind == 0) GQS_CHECK(gqsMemcpy(d_a, h_src.data(), bytes, gqsMemcpyHostToDevice));
        if (kind == 1) GQS_CHECK(gqsMemcpy(h_dst.data(), d_a, bytes, gqsMemcpyDeviceToHost));
        if (kind == 2) GQS_CHECK(gqsMemcpy(d_b, d_a, bytes, gqsMemcpyDeviceToDevice));
        GQS_CHECK(gqsDeviceSynchronize());
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double seconds = ms * 1.0e-3;
        double gib_s = static_cast<double>(bytes) / seconds / (1024.0 * 1024.0 * 1024.0);
        if (!emit) return;
        os << csv_quote(GQS_BACKEND_NAME) << ','
           << csv_quote(device_name()) << ','
           << "transfer" << ',' << name << ',' << repeat << ','
           << 0 << ',' << 0 << ',' << 0 << ','
           << 0 << ',' << 0 << ',' << "global" << ',' << 0 << ',' << 0 << ',' << 0 << ','
           << 0 << ',' << bytes << ',' << 0 << ',' << 0 << ',' << 0 << ',' << 0 << ','
           << std::fixed << std::setprecision(6) << ms << ','
           << 0 << ',' << 0 << ',' << 0 << ',' << 0 << ',' << 0 << ',' << 0 << ','
           << 0 << ',' << 0 << ',' << 0 << ',' << 0 << ',' << 0 << ',' << 0 << ',' << 0 << ','
           << 0 << ',' << 0 << ',' << 0 << ','
           << std::setprecision(6) << gib_s << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0.0 << ',' << 0 << '\n';
    };

    for (uint32_t w = 0; w < o.warmup; ++w) {
        measure("h2d", 0, 1000000u + w, false);
        measure("d2h", 1, 1000000u + w, false);
        measure("d2d", 2, 1000000u + w, false);
    }
    for (uint32_t r = 0; r < o.repeats; ++r) {
        measure("h2d", 0, r, true);
        measure("d2h", 1, r, true);
        measure("d2d", 2, r, true);
    }

    gqsFree(d_a);
    gqsFree(d_b);
}

int main(int argc, char** argv) {
    Options o = parse_args(argc, argv);
    if (o.list_recommendations) {
        print_recommendations(std::cout);
        return 0;
    }
    apply_aspect_defaults(o);

    if (!gqs::is_power_of_two(o.capacity)) {
        uint32_t old = o.capacity;
        o.capacity = gqs::next_power_of_two(o.capacity);
        std::cerr << "[GPUQueueStress] Rounded capacity " << old << " up to power-of-two " << o.capacity << "\n";
    }
    if (o.threads == 0 || o.ops == 0 || o.repeats == 0) {
        std::cerr << "threads, ops, and repeats must be non-zero.\n";
        return 2;
    }

    std::ostream* out = &std::cout;
    std::ofstream file;
    if (!o.csv_path.empty()) {
        std::ios::openmode mode = std::ios::out;
        if (o.append) mode |= std::ios::app;
        file.open(o.csv_path, mode);
        if (!file) {
            std::cerr << "Could not open CSV path: " << o.csv_path << "\n";
            return 2;
        }
        out = &file;
    }

    if (o.print_header && !o.append) write_header(*out);

    if (o.run_stream) {
        run_stream_baseline(o, *out);
        if (o.only_stream) return 0;
    }
    if (o.run_transfer) {
        run_transfer_baseline(o, *out);
        if (o.only_transfer) return 0;
    }

    auto qs = queue_list(o.queue);
    auto ws = workload_list(o.workload);

    for (auto q : qs) {
        for (auto w : ws) {
            for (uint32_t r = 0; r < o.warmup; ++r) {
                std::ostringstream devnull;
                run_one_queue(o, q, w, 1000000u + r, devnull);
            }
            for (uint32_t r = 0; r < o.repeats; ++r) {
                run_one_queue(o, q, w, r, *out);
                out->flush();
            }
        }
    }

    return 0;
}
