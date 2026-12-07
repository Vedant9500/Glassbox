#pragma once

#include "ast.h"
#include "eval.h"
#include "execution.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <random>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <omp.h>

namespace sr {
// kPi/kE live in ast.h (shared with eval/parser).

// Phase 4 robust search losses (display / best_mse stay plain MSE).
enum class LossMode {
    Mse = 0,
    Huber = 1,
    TrimmedMse = 2,
    StudentT = 3,
};

// §3.103: robust NSGA-II crowding distances for three objectives.
// Returns one distance per individual, in the same order as the inputs.
// Boundary individuals on any objective get 1e18 (they are always kept).
// Interior gaps are divided by a 10th..90th percentile range, so one diverged
// objective value (raw_mse 1e9) can no longer inflate the denominator and
// flatten every other individual's distance to ~0. The full span is still used
// when the robust range is degenerate.
inline std::vector<double> robust_crowding_distances(
    const std::vector<double>& obj0,
    const std::vector<double>& obj1,
    const std::vector<double>& obj2) {
    const int n = static_cast<int>(obj0.size());
    std::vector<double> dist(static_cast<size_t>(n), 0.0);
    if (n == 0) return dist;
    if (n <= 2) {
        for (auto& d : dist) d = 1e18;
        return dist;
    }
    auto apply = [&](const std::vector<double>& vals, double min_range) {
        std::vector<int> order(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return vals[a] < vals[b]; });
        dist[order.front()] = std::max(dist[order.front()], 1e18);
        dist[order.back()] = std::max(dist[order.back()], 1e18);
        std::vector<double> sorted_vals(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) sorted_vals[i] = vals[order[i]];
        const int lo = static_cast<int>(0.1 * static_cast<double>(n - 1));
        const int hi = static_cast<int>(0.9 * static_cast<double>(n - 1));
        double range = sorted_vals[hi] - sorted_vals[lo];
        if (range <= min_range) {
            range = sorted_vals.back() - sorted_vals.front();
        }
        if (range <= min_range) return;
        for (int i = 1; i < n - 1; ++i) {
            double contrib = (vals[order[i + 1]] - vals[order[i - 1]]) / range;
            if (contrib < 0.0) contrib = 0.0;
            dist[order[i]] += contrib;
        }
    };
    apply(obj0, 1e-15);
    apply(obj1, 1e-15);
    apply(obj2, 0.5);
    return dist;
}

// FC-1: process-global OpenMP active-level state must not be mutated
// concurrently from GIL-released threads. Serialize configuration with a
// process-wide mutex and restore via RAII (exception-safe).
inline std::mutex& island_openmp_state_mutex() {
    static std::mutex m;
    return m;
}

#if defined(_OPENMP)
class MaxActiveLevelsGuard {
public:
    explicit MaxActiveLevelsGuard(int desired) : locked_(false), previous_(1) {
        island_openmp_state_mutex().lock();
        locked_ = true;
        previous_ = omp_get_max_active_levels();
        omp_set_max_active_levels(desired);
    }
    ~MaxActiveLevelsGuard() {
        if (locked_) {
            omp_set_max_active_levels(previous_);
            island_openmp_state_mutex().unlock();
        }
    }
    MaxActiveLevelsGuard(const MaxActiveLevelsGuard&) = delete;
    MaxActiveLevelsGuard& operator=(const MaxActiveLevelsGuard&) = delete;
private:
    bool locked_;
    int previous_;
};
#endif

// Configuration for evolution
struct EvolutionConfig {
    int pop_size = 50;
    int elite_size = 10;
    int generations = 1000;
    
    double mutation_rate_structural = 0.3;
    double mutation_rate_parametric = 0.5;
    double crossover_rate = 0.3; // Fraction of offspring produced via crossover
    
    // Bounds
    double p_min = -2.0, p_max = 3.0;
    double omega_min = -8.0, omega_max = 8.0;
    // Phase shift (Periodic/Exp). ±4π covers multi-period wraps; Exp uses a
    // tighter clamp in optimizers to avoid exp-argument blow-ups (H-03).
    double phi_min = -4.0 * kPi;
    double phi_max =  4.0 * kPi;
    double exp_phi_min = -4.0, exp_phi_max = 4.0;
    double exp_omega_min = -4.0, exp_omega_max = 4.0;
    int max_nodes = 24;  // Hard structural bloat cap for mutation/crossover

    // Phase 4: search fitness loss (default mse = legacy behaviour)
    LossMode loss_mode = LossMode::Mse;
    double huber_delta = -1.0;      // <=0 => MAD scale from residuals
    double trim_fraction = 0.1;     // fraction of largest residuals dropped
    
    bool use_early_stop = true;
    double early_stop_mse = 1e-6;
    int early_stop_max_nodes = 8;  // Max graph nodes for early-stop eligibility

    // Inner-parameter optimizer (nonlinear constants like p/omega/phi)
    bool use_lm_inner_optimizer = true;
    bool lm_fallback_to_adam = true;
    // P-04: skip FD probes for parameters that are analytically inert for the
    // node's unary op (p on Periodic/Exp, omega/phi on Power, all on Log/Abs).
    bool fd_skip_inert_params = true;
    int lm_max_iterations = 15;
    double lm_lambda_init = 1e-2;
    int timeout_seconds = 120;

    // Pruning and rounding
    double prune_threshold = 0.05;
    double round_penalty_weight = 0.01;

    // Search Dynamics
    double explorer_fraction = 0.2; // 20% of population are explorers
    double explorer_mutation_multiplier = 3.0;

    // Phase 4: reliability-first rollout controls
    bool use_staged_schedule = true;
    int topology_phase_generations = 40;
    double topology_phase_mutation_boost = 1.5;
    int topology_refine_interval = 20;

    bool use_adaptive_restart = true;
    int stagnation_window = 40;
    double stagnation_min_improvement = 1e-5;
    double diversity_floor = 0.25;
    double restart_fraction = 0.2;
    double post_restart_mutation_boost = 1.25;

    // Classifier priors: probability weights in native UnaryOp enum order
    // [Periodic, Power, IntPow, Exp, Log, Abs] (§3.278/§3.279). Legacy
    // shorter vectors are expanded in the engine constructor: 4 slots
    // [Periodic, Power, Exp, Log] split Power 75/25 into Power/IntPow, and
    // a missing Abs slot defaults to 0.0 (seeds/simplify can still add Abs).
    // Callers that need a different Power/IntPow ratio or nonzero Abs mass
    // must pass the full 6-slot form. Empty = uniform sampling.
    // Non-empty = sample proportionally.
    std::vector<double> op_priors; // e.g. {0.8, 0.06, 0.02, 0.02, 0.05, 0.05}
    std::vector<int> allowed_unary_ops;
    // Binary priors: [Arithmetic, Division, Aggregation].
    // Empty = use the built-in defaults.
    std::vector<double> binary_op_priors;
    std::vector<int> allowed_binary_ops;

    // §3.298: gate-mode priors for soft Arithmetic nodes:
    // [add, multiply, soft_div, subtract] (matches seed_arithmetic_gate).
    // Empty = uniform. Distinct from BinaryOp::Division, which is the
    // protected operator selected by binary_op_priors (§3.300).
    std::vector<double> gate_mode_priors;

    // P5: NSGA-II multi-objective
    bool use_nsga2 = false;

    // P6: Island Model
    int num_islands = 1;          // 1 = single population (default)
    int migration_interval = 25;  // Exchange elites every N generations
    int migration_size = 2;       // Number of elites migrated per exchange
    
    // Diverse Islands Support
    std::vector<std::vector<double>> multi_op_priors;
    std::vector<std::vector<int>> multi_allowed_unary_ops;
    std::vector<std::vector<double>> multi_binary_op_priors;
    std::vector<std::vector<int>> multi_allowed_binary_ops;
    std::vector<std::vector<double>> multi_seed_omegas;
    // §3.299/§3.300: per-island gate-mode priors (product/rational islands).
    std::vector<std::vector<double>> multi_gate_mode_priors;

    // P7: Dimensional Analysis
    std::vector<std::vector<double>> input_units;  // Per-feature unit exponents
    std::vector<double> output_units;              // Target variable units
    double dim_penalty_weight = 0.1;

    // Reproducibility
    int random_seed = -1; // <0 => nondeterministic random_device

    // Soft-arithmetic blend sharpness (synced to eval.h during fitness eval).
    // Higher => closer to discrete +/x///- (E4 / E10).
    double arithmetic_temperature = 5.0;

    // Parallel pop evaluation thread budget. 0 => auto (max threads, or 1 if nested).
    int eval_num_threads = 0;

    // Seed injection cap fraction of population (E3). Historical default was 0.25.
    // Islands use small island_size; higher fraction avoids seed starvation.
    double seed_fraction = 0.5;

    // Macro mutation rate among offspring (historical hard-coded 0.15).
    // Raise when product/rational structure is expected (e.g. x^2*sin(x)).
    double macro_mutation_rate = 0.15;
    // Relative weights for macro modes: [wrap, multiply, divide, nest].
    // Empty => historical defaults {0.4, 0.2, 0.2, 0.2}.
    std::vector<double> macro_mode_weights;

    // Phase 0 evaluation hooks
    double acceptable_mse = 1e-3;
    int acceptable_complexity = 20;

    // Trace logging (JSONL)
    bool enable_trace = false;
    std::string trace_path;
    bool trace_include_formulas = false;
};

class DifferentialGramian {
public:
    int n_features() const { return n_features_; }
    int n_samples() const { return n_samples_; }

    void initialize(
        const std::vector<Eigen::ArrayXd>& cache,
        const Eigen::ArrayXd& y,
        const Eigen::ArrayXd& sample_weights = Eigen::ArrayXd()
    ) {
        n_features_ = static_cast<int>(cache.size());
        n_samples_ = static_cast<int>(y.size());
        y_ = y;
        use_weights_ = (sample_weights.size() == n_samples_ && n_samples_ > 0);
        if (use_weights_) {
            w_ = sample_weights;
            w_sum_ = w_.sum();
            if (!(w_sum_ > 0.0) || !std::isfinite(w_sum_)) {
                use_weights_ = false;
                w_ = Eigen::ArrayXd();
                w_sum_ = static_cast<double>(n_samples_);
            }
        } else {
            w_ = Eigen::ArrayXd();
            w_sum_ = static_cast<double>(n_samples_);
        }

        A_.resize(n_samples_, n_features_ + 1);
        for (int i = 0; i < n_features_; ++i) {
            A_.col(i) = cache[i].matrix();
        }
        A_.col(n_features_).setOnes(); // Bias column

        if (use_weights_) {
            Eigen::MatrixXd WA = w_.matrix().asDiagonal() * A_;
            G_ = A_.transpose() * WA;
            c_ = A_.transpose() * (w_ * y_).matrix();
        } else {
            G_ = A_.transpose() * A_;
            c_ = A_.transpose() * y.matrix();
        }
    }

    void update_nodes(const std::vector<int>& changed_indices,
                      const std::vector<Eigen::ArrayXd>& /*old_cache*/,
                      const std::vector<Eigen::ArrayXd>& new_cache) {
        if (changed_indices.empty()) return;

        // §3.4: update all changed design-matrix columns first, then
        // recompute cross terms together. Row-by-row updates using a
        // partially refreshed A_ can leave G_ inconsistent with A^T W A
        // when several nonlinear-descendant columns change at once.
        // §3.363: no ordering contract is needed on changed_indices — every
        // listed column is written before the wholesale G_/c_ recompute, so
        // any permutation yields the identical result (column writes
        // commute; duplicates rewrite the same value). Callers may pass any
        // order; a future incremental (non-wholesale) updater must re-add an
        // order requirement here.
        for (int idx : changed_indices) {
            if (idx < 0 || idx >= n_features_) continue;
            if (idx >= static_cast<int>(new_cache.size())) continue;
            if (new_cache[static_cast<size_t>(idx)].size() != n_samples_) continue;
            A_.col(idx) = new_cache[static_cast<size_t>(idx)].matrix();
        }
        if (use_weights_) {
            Eigen::MatrixXd WA = w_.matrix().asDiagonal() * A_;
            G_ = A_.transpose() * WA;
            c_ = A_.transpose() * (w_ * y_).matrix();
        } else {
            G_ = A_.transpose() * A_;
            c_ = A_.transpose() * y_.matrix();
        }
    }

    bool solve_ridge(double lambda, Eigen::VectorXd& w_out) const {
        // ColPivHouseholderQR for robustness on near-singular bases (no LLT cache).
        Eigen::MatrixXd G_ridge = G_;
        G_ridge.diagonal().array() += lambda;
        w_out = G_ridge.colPivHouseholderQr().solve(c_);
        return w_out.allFinite();
    }

    // Compute MSE directly from weights and a cache (avoids full graph re-eval).
    // When sample weights are set, returns weighted MSE used for selection.
    double compute_mse(const Eigen::VectorXd& w, const std::vector<Eigen::ArrayXd>& cache) const {
        Eigen::ArrayXd pred = Eigen::ArrayXd::Constant(n_samples_, w(n_features_)); // bias
        for (int f = 0; f < n_features_; ++f) {
            if (f < static_cast<int>(cache.size()) && cache[f].size() == n_samples_) {
                pred += w(f) * cache[f];
            }
        }
        Eigen::ArrayXd err2 = (pred - y_).square();
        double mse = use_weights_
            ? (w_ * err2).sum() / w_sum_
            : err2.mean();
        return std::isfinite(mse) ? mse : std::numeric_limits<double>::infinity();
    }

private:
    Eigen::MatrixXd A_; // Full design matrix: n_samples x (n_features + 1)
    Eigen::MatrixXd G_; // A^T W A : size (F+1) x (F+1)
    Eigen::VectorXd c_; // A^T W y : size (F+1)
    Eigen::ArrayXd y_;  // Target vector (owned copy, not a reference)
    Eigen::ArrayXd w_;  // Optional per-point weights (empty => uniform)
    double w_sum_ = 0.0;
    bool use_weights_ = false;
    int n_samples_ = 0;
    int n_features_ = 0;

};


// Shared anti-trig-bloat predicates (soft penalty + hard ban share the same rules).
inline bool is_low_omega_periodic(const OpNode& node) {
    return node.type == NodeType::Unary &&
           node.unary_op == UnaryOp::Periodic &&
           std::abs(node.omega) < 0.1;
}

inline bool is_nested_periodic(const IndividualGraph& graph, const OpNode& node) {
    if (node.type != NodeType::Unary || node.unary_op != UnaryOp::Periodic) return false;
    const int n = static_cast<int>(graph.nodes.size());
    if (node.left_child < 0 || node.left_child >= n) return false;
    const auto& child = graph.nodes[static_cast<size_t>(node.left_child)];
    return child.type == NodeType::Unary && child.unary_op == UnaryOp::Periodic;
}

// §3.287: pure wrap-legality predicate (shared by the engine and tests).
inline bool unary_wrap_allowed(const IndividualGraph& graph, int child_idx,
                               UnaryOp op) {
    if (child_idx < 0 || child_idx >= static_cast<int>(graph.nodes.size())) {
        return true;
    }
    const auto& child = graph.nodes[child_idx];
    if (child.type != NodeType::Unary) {
        return true;
    }
    UnaryOp child_op = child.unary_op;
    if (op == UnaryOp::Periodic && child_op == UnaryOp::Periodic) return false;
    if (op == UnaryOp::Log &&
        (child_op == UnaryOp::Periodic || child_op == UnaryOp::Exp ||
         child_op == UnaryOp::Log)) {
        return false;
    }
    if (op == UnaryOp::Exp &&
        (child_op == UnaryOp::Exp || child_op == UnaryOp::Log)) {
        return false;
    }
    if (op == UnaryOp::Abs && child_op == UnaryOp::Abs) return false;
    if ((op == UnaryOp::Power || op == UnaryOp::IntPow) &&
        (child_op == UnaryOp::Power || child_op == UnaryOp::IntPow ||
         child_op == UnaryOp::Exp)) {
        return false;
    }
    return true;
}

// §3.286/§3.287: search for an allowed op that also satisfies wrap
// constraints. Returns false when the two sets have no overlap so callers can
// abandon the change instead of emitting a forbidden nesting.
template <typename AllowedFn, typename SampleFn>
inline bool find_wrap_safe_unary_op(const IndividualGraph& graph, int child_idx,
                                    AllowedFn allowed, SampleFn sampler,
                                    UnaryOp& out) {
    for (int attempt = 0; attempt < 24; ++attempt) {
        UnaryOp op = sampler();
        if (allowed(op) && unary_wrap_allowed(graph, child_idx, op)) {
            out = op;
            return true;
        }
    }
    for (int op = 0; op <= static_cast<int>(UnaryOp::Abs); ++op) {
        UnaryOp cand = static_cast<UnaryOp>(op);
        if (allowed(cand) && unary_wrap_allowed(graph, child_idx, cand)) {
            out = cand;
            return true;
        }
    }
    return false;
}

// §3.298: shared prior -> CDF construction (also used by the gate-mode
// sampler and by tests). Pins the endpoint to 1.0 after normalization.
inline std::vector<double> build_prior_cdf(const std::vector<double>& priors) {
    std::vector<double> cdf(priors.size(), 0.0);
    if (priors.empty()) {
        return cdf;
    }
    double sum = 0.0;
    for (double p : priors) sum += (p > 0.0 && std::isfinite(p)) ? p : 0.0;
    if (!(sum > 0.0)) sum = 1.0;
    double accum = 0.0;
    for (size_t i = 0; i < priors.size(); ++i) {
        double p = (priors[i] > 0.0 && std::isfinite(priors[i])) ? priors[i] : 0.0;
        accum += p / sum;
        cdf[i] = accum;
    }
    cdf.back() = 1.0;
    return cdf;
}

// §3.298: draw one gate mode (0=add, 1=mul, 2=soft_div, 3=sub) from a CDF.
inline int sample_gate_mode_from_cdf(const std::vector<double>& cdf,
                                     std::mt19937& rng) {
    if (cdf.size() < 4) {
        std::uniform_int_distribution<int> d(0, 3);
        return d(rng);
    }
    std::uniform_real_distribution<double> u(0.0, 1.0);
    for (int attempt = 0; attempt < 8; ++attempt) {
        double r = u(rng);
        for (int k = 0; k < 4; ++k) {
            if (r <= cdf[static_cast<size_t>(k)]) return k;
        }
    }
    return 0;
}

class EvolutionEngine {
public:
    EvolutionEngine(const EvolutionConfig& config, 
                    const std::vector<Eigen::ArrayXd>& X, 
                    const Eigen::ArrayXd& y,
                    const std::vector<double>& seed_omegas = {},
                    const std::vector<IndividualGraph>& seed_graphs = {},
                    const Eigen::ArrayXd& y_weights = Eigen::ArrayXd())
                : config_(config), X_(X), y_(y), seed_omegas_(seed_omegas), seed_graphs_(seed_graphs),
                    // Reanalysis: mask into [0,2^31) so the exposed seed
                    // feeds back into the signed-int FFI random_seed.
                    actual_random_seed_(config.random_seed >= 0
                            ? static_cast<unsigned int>(config.random_seed)
                            : (std::random_device{}() & 0x7fffffff)),
                    rng_(actual_random_seed_) {
        set_y_weights(y_weights);
        sanitize_config();

        if (config_.enable_trace && !config_.trace_path.empty()) {
            trace_stream_.open(config_.trace_path, std::ios::out | std::ios::trunc);
            if (trace_stream_.is_open()) {
                trace_enabled_ = true;
                trace_event("run.start", -1);
            }
        }

        allowed_unary_ops_ = sanitize_allowed_ops<UnaryOp>(
            config_.allowed_unary_ops,
            static_cast<int>(UnaryOp::Abs)
        );
        allowed_binary_ops_ = sanitize_allowed_ops<BinaryOp>(
            config_.allowed_binary_ops,
            static_cast<int>(BinaryOp::Aggregation)
        );
        // §3.284: defense-in-depth (FFI already rejects). Raw-nonempty but
        // sanitized-empty must not silently become allow-all.
        if (!config_.allowed_unary_ops.empty() && allowed_unary_ops_.empty())
            throw std::invalid_argument("allowed_unary_ops contains no valid op ids");
        if (!config_.allowed_binary_ops.empty() && allowed_binary_ops_.empty())
            throw std::invalid_argument("allowed_binary_ops contains no valid op ids");
        build_allowed_op_tables();
        // Normalize op_priors if provided
        if (!config_.op_priors.empty()) {
            // Backward compatibility:
            //   4 slots [Periodic, Power, Exp, Log] -> 5 (+IntPow split 75/25)
            //   5 slots [Periodic, Power, IntPow, Exp, Log] -> 6 (+Abs=0 by default)
            // §3.278/§3.279: Legacy expansions retain user mass for Power/IntPow
            // split (75% continuous Power, 25% IntPow) and explicitly append
            // Abs=0.0 prior so seeds/simplify can introduce Abs without sampler bias.
            if (config_.op_priors.size() == 4) {
                std::vector<double> expanded(5, 0.0);
                expanded[0] = config_.op_priors[0];               // Periodic
                expanded[1] = config_.op_priors[1] * 0.75;        // Power
                expanded[2] = config_.op_priors[1] * 0.25;        // IntPow
                expanded[3] = config_.op_priors[2];               // Exp
                expanded[4] = config_.op_priors[3];               // Log
                config_.op_priors = expanded;
            }
            if (config_.op_priors.size() == 5) {
                // Append Abs prior (0): seeds/simplify can still introduce Abs.
                config_.op_priors.push_back(0.0);
            }
            // S3.283: reconcile priors with allowed masks BEFORE CDF
            // construction (slots are enum-aligned here: legacy 4/5-slot
            // inputs were expanded above). Disallowed ops keep zero mass,
            // so the sampler draws the effective distribution directly
            // instead of burning 16 attempts and collapsing to
            // first-allowed (which silently ignored the prior).
            // Reanalysis: spread runs BEFORE normalize — normalize's
            // all-zero→uniform fallback would otherwise resurrect
            // disallowed mass first, making the spread guard dead code.
            mask_disallowed_priors(config_.op_priors,
                static_cast<size_t>(UnaryOp::Abs), true);
            spread_uniform_over_allowed(config_.op_priors,
                static_cast<size_t>(UnaryOp::Abs), true);
            prior_entries_sanitized_ += normalize_prior_vector(config_.op_priors);
            op_cdf_ = build_cdf(config_.op_priors);
        }

        if (!config_.binary_op_priors.empty()) {
            mask_disallowed_priors(config_.binary_op_priors,
                static_cast<size_t>(BinaryOp::Aggregation), false);
            spread_uniform_over_allowed(config_.binary_op_priors,
                static_cast<size_t>(BinaryOp::Aggregation), false);
            prior_entries_sanitized_ += normalize_prior_vector(config_.binary_op_priors);
            binary_op_cdf_ = build_cdf(config_.binary_op_priors);
        }

        // §3.298: gate-mode priors ([add, mul, soft_div, sub]). Shorter vectors
        // are padded with zero; all-zero/invalid falls back to uniform.
        if (!config_.gate_mode_priors.empty()) {
            gate_mode_priors_ = config_.gate_mode_priors;
            gate_mode_priors_.resize(4, 0.0);
            prior_entries_sanitized_ += normalize_prior_vector(gate_mode_priors_);
            gate_mode_cdf_ = build_cdf(gate_mode_priors_);
        }

        current_structural_mutation_rate_ = config_.mutation_rate_structural;
        best_mse_history_ = 1e9;
        plateau_counter_ = 0;
        recent_best_.reserve(config_.stagnation_window + 2);
    }

    // Main run loop
    void run() {
        auto start_time = std::chrono::steady_clock::now();
        begin_run_timing(start_time);
        initialize_population();
        
        // Initial Refinement
        // S3.256: bound by the run budget - a huge population or
        // pathological seed refinement must not blow past the timeout
        // before generation zero. Skipped individuals keep
        // fitness_valid=false and are scored in the generation loop, so
        // breaking here degrades refinement, never validity. Timeout<=0
        // keeps legacy run-to-completion init.
        for (auto& ind : population_) {
            if (deadline_exceeded()) break;
            refine_constants(ind);
        }
        trace_event("init.refined", -1);

        for (int gen = 0; gen < config_.generations; ++gen) {
            if (deadline_exceeded()) {
                // M-280: record how the loop exited.
                termination_reason_ = "timeout";
                break;
            }

            evolve_one_generation(gen);

            last_executed_generation_ = gen;
            update_discovery_metrics(gen, start_time);

            if (config_.use_early_stop && early_stop_metric(best_overall_) < config_.early_stop_mse && best_overall_.nodes.size() <= static_cast<size_t>(config_.early_stop_max_nodes)) {
                trace_event("run.early_stop", gen);
                // M-280: record how the loop exited.
                termination_reason_ = "early_stop";
                break;
            }
        }
        if (termination_reason_ == "not_run") {
            // M-280: loop ran to completion without timeout/early-stop.
            termination_reason_ = "generations_exhausted";
        }
        
        // Post-evolution cleanup: deduplicate + prune; then export may prefer raw champion.
        cleanup_graph(best_overall_);
        if (!best_raw_overall_.nodes.empty()) {
            cleanup_graph(best_raw_overall_);
        }
        // Re-evaluate export choice after cleanup (raw_mse may change).
        // consider_champion is non-const; re-pick via select after cleanup.
        update_discovery_metrics(last_executed_generation_, start_time);
        run_wall_time_sec_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();
        trace_event("run.end", -1);
    }

    IndividualGraph get_best() const {
        return select_export_champion();
    }

    void set_eval_num_threads(int n) { config_.eval_num_threads = std::max(0, n); }
    // §3.257: generation work checks a run deadline, not only the
    // per-generation boundary. Islands share the parent's start time so one
    // expensive generation cannot overrun the budget.
    void begin_run_timing(std::chrono::steady_clock::time_point start) {
        run_start_time_ = start - std::chrono::duration_cast<
            std::chrono::steady_clock::duration>(
                std::chrono::duration<double>(debug_deadline_offset_seconds_));
        run_timing_active_ = true;
    }
    // Test hook: shift the deadline into the past to exercise budget paths.
    void set_debug_deadline_offset(double seconds) {
        debug_deadline_offset_seconds_ = std::max(0.0, seconds);
    }
    bool deadline_exceeded() const {
        if (!run_timing_active_ || config_.timeout_seconds <= 0) return false;
        const double elapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - run_start_time_).count();
        return elapsed > static_cast<double>(config_.timeout_seconds);
    }
    int get_deadline_truncated_children() const {
        return deadline_truncated_children_;
    }
    // §3.262: migration exchanges actually performed (skipped once the run
    // is about to stop).
    int get_migrations_performed() const { return migrations_performed_; }
    void set_arithmetic_temperature_config(double t) { config_.arithmetic_temperature = t; }
    int max_seed_capacity_public() const { return max_seed_capacity(); }
    // §3.288: effective (clamped) fraction actually used by the engine.
    double effective_seed_fraction_public() const {
        return effective_seed_fraction();
    }


    int get_first_exact_generation() const { return first_exact_generation_; }
    double get_first_exact_time_sec() const { return first_exact_time_sec_; }
    int get_first_acceptable_generation() const { return first_acceptable_generation_; }
    double get_first_acceptable_time_sec() const { return first_acceptable_time_sec_; }
    double get_run_wall_time_sec() const { return run_wall_time_sec_; }
    // M-280: how the run loop exited (timeout/early_stop/
    // generations_exhausted; not_run if never started).
    const std::string& get_termination_reason() const { return termination_reason_; }
    int get_random_seed() const { return config_.random_seed; }
    // S3.274: reproducing a random_device run requires the drawn seed.
    unsigned int get_actual_random_seed() const { return actual_random_seed_; }
    int get_last_island_outer_threads() const { return last_island_outer_threads_; }
    int get_last_island_inner_threads() const { return last_island_inner_threads_; }
    bool get_last_crossover_valid() const { return last_crossover_valid_; }
    int get_crossover_attempts() const { return crossover_attempts_; }
    // §3.418: crossover calls whose retries all failed and fell back to a
    // full-rate mutation of parent A instead of a parent clone.
    int get_crossover_fallback_mutations() const { return crossover_fallback_mutations_; }
    // §3.139: trimmed-IRLS rows hard-dropped to match the fitness surrogate,
    // and solves that had to fall back to the soft 1e-6 weights.
    int get_trimmed_hard_drops() const { return trimmed_hard_drops_; }
    int get_trimmed_soft_fallbacks() const { return trimmed_soft_fallbacks_; }
    // M-283: prior entries zeroed by sanitize (>= 0; islands sum at join).
    int get_prior_entries_sanitized() const { return prior_entries_sanitized_; }
    // S3.283: prior slots zeroed for contradicting allowed masks.
    int get_priors_masked_by_allowed() const { return priors_masked_by_allowed_; }
    // M-274: true when requested islands fell back to a single population.
    bool get_island_fallback_to_single() const { return island_fallback_to_single_; }
    // §3.291: per-island seeded-graph counts (empty when not in island mode).
    const std::vector<int>& get_island_seed_counts() const {
        return island_seed_counts_;
    }
    // §3.426: effective explorer/main split of the last generation (the
    // requested fraction is clamped to elites when small, silently making
    // every non-elite offspring an explorer).
    int get_last_num_explorers() const { return last_num_explorers_; }
    int get_last_main_pop_target() const { return last_main_pop_target_; }
    bool get_last_main_population_elites_only() const {
        return last_main_population_elites_only_;
    }
    // P-04 diagnostics.
    long long get_fd_probes_total() const { return fd_probes_total_; }
    long long get_fd_probes_skipped_inert() const {
        return fd_probes_skipped_inert_;
    }
    int get_crossover_successes() const { return crossover_successes_; }
    // M-251: failure reasons (size rejection vs topology/graft rejection).
    int get_crossover_failures_size() const { return crossover_failures_size_; }
    int get_crossover_failures_topology() const { return crossover_failures_topology_; }
    double get_crossover_valid_rate() const {
        if (crossover_attempts_ <= 0) return 0.0;
        return static_cast<double>(crossover_successes_) / static_cast<double>(crossover_attempts_);
    }
    std::size_t get_subtree_cache_entries() const { return gen_cache_.size(); }
    std::size_t get_subtree_cache_bytes() const { return gen_cache_.bytes_used(); }
    std::size_t get_subtree_cache_evictions() const { return gen_cache_.evictions(); }
    std::size_t get_subtree_cache_max_entries() const { return gen_cache_.max_entries(); }
    std::size_t get_subtree_cache_max_bytes() const { return gen_cache_.max_bytes(); }

    // P5: Return entire Pareto front (rank-0 individuals)
    // Re-runs non_dominated_sort on the current population to get clean ranks.
    std::vector<IndividualGraph> get_pareto_front() {
        if (population_.empty()) {
            return {best_overall_};
        }
        // Fresh sort on current population
        non_dominated_sort(population_);

        std::vector<IndividualGraph> front;
        for (const auto& ind : population_) {
            if (ind.pareto_rank == 0) front.push_back(ind);
        }
        if (front.empty()) front.push_back(best_overall_);

        // Sort by MSE
        std::sort(front.begin(), front.end(),
                  [](const IndividualGraph& a, const IndividualGraph& b) {
                      return a.raw_mse < b.raw_mse;
                  });

        // Deduplicate: remove solutions with identical (mse, complexity)
        auto last = std::unique(front.begin(), front.end(),
                                [](const IndividualGraph& a, const IndividualGraph& b) {
                                    return std::abs(a.raw_mse - b.raw_mse) < 1e-12 &&
                                           a.active_complexity() == b.active_complexity();
                                });
        front.erase(last, front.end());

        // §3.104: export only finite-MSE individuals. Non-finite (inf/NaN)
        // models can hold rank 0 on complexity/age alone (see §3.102 guard
        // for selection); they must not appear in the reported
        // MSE/complexity Pareto front. NaN in particular is never dominated
        // by plain comparisons and would otherwise leak into the export.
        {
            std::vector<IndividualGraph> finite_front;
            for (auto& ind : front) {
                if (std::isfinite(ind.raw_mse)) finite_front.push_back(ind);
            }
            if (!finite_front.empty()) front.swap(finite_front);
        }

        // 2-objective domination filter (MSE + complexity only).
        // Internal NSGA-II uses 3 objectives (including age) for selection,
        // but the reported Pareto front should be clean on user-visible axes.
        std::vector<IndividualGraph> clean_front;
        for (size_t i = 0; i < front.size(); ++i) {
            bool dominated = false;
            for (size_t j = 0; j < front.size(); ++j) {
                if (i == j) continue;
                bool j_leq = (front[j].raw_mse <= front[i].raw_mse) &&
                              (front[j].active_complexity() <= front[i].active_complexity());
                bool j_lt  = (front[j].raw_mse < front[i].raw_mse) ||
                              (front[j].active_complexity() < front[i].active_complexity());
                if (j_leq && j_lt) { dominated = true; break; }
            }
            if (!dominated) clean_front.push_back(front[i]);
        }
        if (clean_front.empty()) clean_front.push_back(front[0]);

        return clean_front;
    }

    // P6: Island Model run
    void run_islands() {
        island_seed_counts_.clear();
        if (config_.num_islands <= 1) { run(); return; }

        int island_size = config_.pop_size / config_.num_islands;
        // M-274: requested island mode silently became an ordinary run here.
        // Record the fallback so the result reports it (no behavior change).
        if (island_size < 4) {
            island_fallback_to_single_ = true;
            run();
            return;
        } // Too small for islands
        auto start_time = std::chrono::steady_clock::now();
        // §3.257: the parent owns the shared deadline that islands inherit.
        begin_run_timing(start_time);
        auto timed_out = [&]() {
            // M-275: `>` matches the single-population loop — `>=` skipped
            // a generation exactly at the budget boundary in islands only.
            return std::chrono::duration<double>(
                std::chrono::steady_clock::now() - start_time
            ).count() > static_cast<double>(config_.timeout_seconds);
        };

        // M-283: the parent never evolves in islands mode — its own
        // construction-time sanitize count is unused below. Reset so the
        // post-join sum counts exactly the islands' sanitize events
        // (identical shared priors count per island that applied them;
        // multi_* overrides count per distinct island config).
        prior_entries_sanitized_ = 0;
        // Reanalysis: same reset for the mask-reconciliation counter,
        // otherwise islands mode reports the parent's phantom count.
        priors_masked_by_allowed_ = 0;

        // Create per-island engines with split configs
        std::vector<EvolutionEngine> islands;
        islands.reserve(config_.num_islands);
        EvolutionConfig island_cfg = config_;
        island_cfg.pop_size = island_size;
        island_cfg.elite_size = std::max(2, config_.elite_size / config_.num_islands);
        island_cfg.num_islands = 1; // Each island is single-population

        for (int i = 0; i < config_.num_islands; ++i) {
            EvolutionConfig current_island_cfg = island_cfg;
            // §3.306: per-island overrides for op/binary priors and allowed masks.
            // Empty multi_* vector inherits parent configuration.
            if (i < config_.multi_op_priors.size() && !config_.multi_op_priors[i].empty()) {
                current_island_cfg.op_priors = config_.multi_op_priors[i];
            }
            if (i < config_.multi_allowed_unary_ops.size() && !config_.multi_allowed_unary_ops[i].empty()) {
                current_island_cfg.allowed_unary_ops = config_.multi_allowed_unary_ops[i];
            }
            if (i < config_.multi_binary_op_priors.size() && !config_.multi_binary_op_priors[i].empty()) {
                current_island_cfg.binary_op_priors = config_.multi_binary_op_priors[i];
            }
            if (i < config_.multi_gate_mode_priors.size() && !config_.multi_gate_mode_priors[i].empty()) {
                current_island_cfg.gate_mode_priors = config_.multi_gate_mode_priors[i];
            }
            if (i < config_.multi_allowed_binary_ops.size() && !config_.multi_allowed_binary_ops[i].empty()) {
                current_island_cfg.allowed_binary_ops = config_.multi_allowed_binary_ops[i];
            }
            
            std::vector<double> current_seed_omegas = seed_omegas_;
            if (i < config_.multi_seed_omegas.size() && !config_.multi_seed_omegas[i].empty()) {
                current_seed_omegas = config_.multi_seed_omegas[i];
            }

            // Distinct RNG stream per island under a fixed parent seed (E1).
            // Without this, all islands clone the same trajectories.
            if (config_.random_seed >= 0) {
                // §3.357: non-affine mix of parent seed and island index.
                // The old fixed stride (i * 1000003 + i, mod 2^32) collided
                // exactly for parent seeds 1000004 apart; splitmix64 spreads
                // adjacent (seed, island) pairs across the range.
                // Deterministic in (parent seed, island) — same config
                // replays. Masked to [0, 2^31): a negative int seed would
                // take the random_device (nondeterministic) engine path.
                uint64_t z = static_cast<uint64_t>(config_.random_seed) + 0x9E3779B97F4A7C15ULL + static_cast<uint64_t>(i);
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                z = z ^ (z >> 31);
                current_island_cfg.random_seed = static_cast<int>(
                    static_cast<unsigned int>(z & 0x7fffffffULL)
                );
            } else {
                current_island_cfg.random_seed = -1;
            }

            // §3.291/§3.292: balanced round-robin sharding. `s % K` gives
            // per-island counts that differ by at most one; keep that
            // guarantee explicit, record the counts, and spread replicas
            // round-robin when there are fewer seeds than islands (identical
            // seeds cannot be avoided then, but per-island RNG streams still
            // diverge and no single seed lands on every island).
            std::vector<IndividualGraph> island_seeds = seed_graphs_;
            if (seed_graphs_.size() > 1 && config_.num_islands > 1) {
                island_seeds.clear();
                const size_t n_islands = static_cast<size_t>(config_.num_islands);
                const size_t n_seeds = seed_graphs_.size();
                for (size_t s = 0; s < n_seeds; ++s) {
                    if (s % n_islands == static_cast<size_t>(i)) {
                        island_seeds.push_back(seed_graphs_[s]);
                    }
                }
                if (island_seeds.empty()) {
                    island_seeds.push_back(
                        seed_graphs_[static_cast<size_t>(i) % n_seeds]);
                }
            }
            island_seed_counts_.push_back(static_cast<int>(island_seeds.size()));
            
            // Pass seed_graphs_ + y_weights_ to all islands
            islands.emplace_back(
                current_island_cfg, X_, y_, current_seed_omegas, island_seeds,
                has_y_weights_ ? y_weights_ : Eigen::ArrayXd()
            );
        }

        // Initialize all islands. This includes constant refinement and can be
        // expensive, so run islands concurrently and keep inner OpenMP regions
        // small to avoid oversubscription.
        // E7: do NOT call omp_set_num_threads inside parallel regions (process-wide
        // race). Budget inner eval via config.eval_num_threads + num_threads clause.
        // FC-1: prefer per-engine eval_num_threads over process-global
        // omp_get_max_threads() so concurrent runs do not observe each other.
        int requested_threads = (config_.eval_num_threads > 0)
            ? config_.eval_num_threads
            : std::max(1, omp_get_max_threads());
        int outer_threads = std::min(config_.num_islands, requested_threads);
        int inner_threads = std::max(1, requested_threads / std::max(1, outer_threads));
        last_island_outer_threads_ = outer_threads;
        last_island_inner_threads_ = inner_threads;
        for (auto& island : islands) {
            island.set_eval_num_threads(inner_threads);
            island.set_arithmetic_temperature_config(config_.arithmetic_temperature);
            // §3.257: islands share the parent's deadline so in-generation
            // checks see the same budget.
            island.set_debug_deadline_offset(debug_deadline_offset_seconds_);
            island.begin_run_timing(start_time);
        }
#if defined(_OPENMP)
        // Prefer active levels over deprecated omp_set_nested when available.
        // RAII + process mutex: exception-safe and race-free (FC-1/M-323).
        MaxActiveLevelsGuard active_levels_guard(2);
#endif
        std::atomic<bool> init_timed_out(false);
        #pragma omp parallel for schedule(dynamic) num_threads(outer_threads)
        for (int i = 0; i < static_cast<int>(islands.size()); ++i) {
            auto& island = islands[i];
            island.initialize_population();
            for (auto& ind : island.population_) {
                if (init_timed_out.load(std::memory_order_relaxed) || timed_out()) {
                    init_timed_out.store(true, std::memory_order_relaxed);
                    break;
                }
                island.refine_constants(ind);
            }
            if (init_timed_out.load(std::memory_order_relaxed)) {
                island.evaluate_population();
            }
        }

        // Run generations with periodic migration
        // M-280: parent records its own loop-exit cause (island engines
        // track theirs independently; the parent never runs run() here
        // except via the size<4 fallback, which sets it there).
        termination_reason_ = "not_run";
        bool islands_early_stopped = false;
        for (int gen = 0; gen < config_.generations; ++gen) {
            if (init_timed_out.load(std::memory_order_relaxed) || timed_out()) {
                termination_reason_ = "timeout";
                break;
            }

            // Evolve islands independently in parallel. Each island uses a
            // bounded inner OpenMP team for population evaluation (eval_num_threads).
            #pragma omp parallel for schedule(dynamic) num_threads(outer_threads)
            for (int i = 0; i < static_cast<int>(islands.size()); ++i) {
                islands[i].evolve_one_generation(gen);
            }

            // §3.262: decide whether another generation will run BEFORE
            // migrating, so the final generation does not pay for migration
            // nobody consumes.
            bool should_stop = false;
            for (auto& island : islands) {
                auto best = island.get_best();
                if (early_stop_metric(best) < config_.early_stop_mse &&
                    best.nodes.size() <= static_cast<size_t>(config_.early_stop_max_nodes)) {
                    should_stop = true;
                }
                consider_champion(best);
            }
            const bool timed_out_now =
                init_timed_out.load(std::memory_order_relaxed) || timed_out() ||
                deadline_exceeded();

            // Migration: ring topology (island i -> island i+1).
            // §3.427: stage from pre-migration snapshots. The old in-place
            // ring let a received migrant re-propagate in the same exchange
            // (island i+1 becomes a source after receiving), so one elite
            // could sweep the whole ring in a single generation.
            if (!timed_out_now && !(config_.use_early_stop && should_stop) &&
                gen > 0 && gen % config_.migration_interval == 0) {
                ++migrations_performed_;
                std::vector<std::vector<IndividualGraph>> snapshots;
                snapshots.reserve(static_cast<size_t>(config_.num_islands));
                for (int i = 0; i < config_.num_islands; ++i) {
                    snapshots.push_back(islands[i].population_);
                    std::sort(snapshots.back().begin(), snapshots.back().end(),
                              [](const IndividualGraph& a, const IndividualGraph& b) {
                                  return is_better_champion(a, b);
                              });
                }
                for (int i = 0; i < config_.num_islands; ++i) {
                    int next = (i + 1) % config_.num_islands;
                    const auto& src = snapshots[static_cast<size_t>(i)];
                    auto& dst = islands[next].population_;

                    // Replace worst in destination with source elites
                    std::sort(dst.begin(), dst.end(),
                              [](const IndividualGraph& a, const IndividualGraph& b) {
                                  return is_better_champion(a, b);
                              });

                    int n_migrate = std::min(config_.migration_size, static_cast<int>(src.size()) / 2);
                    for (int m = 0; m < n_migrate; ++m) {
                        dst[dst.size() - 1 - m] = src[m];
                        // S3.264: the copy inherits source-front ranking state
                        // (pareto_rank/crowding describe the SOURCE island's
                        // front, not the destination's). Reset the recomputed
                        // fields; age is kept as AFPO lineage by design.
                        auto& migrant = dst[dst.size() - 1 - m];
                        migrant.pareto_rank = 0;
                        migrant.crowding_distance = 0.0;
                    }
                }
            }

            last_executed_generation_ = gen;
            update_discovery_metrics(gen, start_time);

            if (timed_out_now) {
                termination_reason_ = "timeout";
                break;
            }
            if (config_.use_early_stop && should_stop) {
                islands_early_stopped = true;
                break;
            }
        }
        if (termination_reason_ == "not_run") {
            // M-280: distinguish early-stop from clean completion.
            termination_reason_ = islands_early_stopped ? "early_stop" : "generations_exhausted";
        }
        // MaxActiveLevelsGuard destructor restores previous levels here
        // (exception-safe; replaces manual omp_set_max_active_levels restore).

        // Collect the best overall across all islands and run cleanup
        // M-272: reset-then-OR so a stale pre-run value cannot leak in.
        last_crossover_valid_ = false;
        for (auto& island : islands) {
            auto best = island.get_best();
            consider_champion(best);
            crossover_attempts_ += island.get_crossover_attempts();
            crossover_successes_ += island.get_crossover_successes();
            trimmed_hard_drops_ += island.get_trimmed_hard_drops();
            trimmed_soft_fallbacks_ += island.get_trimmed_soft_fallbacks();
            deadline_truncated_children_ += island.get_deadline_truncated_children();
            // M-251: sum island failure reasons alongside attempts/successes.
            crossover_failures_size_ += island.get_crossover_failures_size();
            crossover_failures_topology_ += island.get_crossover_failures_topology();
            // M-272: OR-aggregate — the old last-island-wins overwrite hid
            // every other island's final validity in `last_crossover_valid`.
            // Counters above stay summed, so the valid RATE is unchanged.
            if (island.get_last_crossover_valid()) last_crossover_valid_ = true;
            // P-04 diagnostics: aggregate island FD probe counters.
            fd_probes_total_ += island.get_fd_probes_total();
            fd_probes_skipped_inert_ += island.get_fd_probes_skipped_inert();
            // P-01 diagnostics: sum island cache pressure into the parent engine.
            gen_cache_.add_evictions(island.get_subtree_cache_evictions());
            // M-283: island configs are copies — sum their sanitize counts.
            prior_entries_sanitized_ += island.get_prior_entries_sanitized();
            // Reanalysis: sum mask-reconciliation counts the same way.
            priors_masked_by_allowed_ += island.get_priors_masked_by_allowed();
            // M-273: merge island subtree caches so parent entries/bytes
            // diagnostics reflect retained island cache pressure (they read
            // zero before — only evictions were summed). Bounded by the
            // cache caps; same-N same-hash payloads are deterministic.
            for (auto& kv : island.gen_cache_) {
                gen_cache_.try_emplace(kv.first, kv.second);
            }
        }

        // Merge all island populations for Pareto front (if NSGA-II)
        population_.clear();
        for (auto& island : islands) {
            for (auto& ind : island.population_) {
                population_.push_back(std::move(ind));
            }
        }

        cleanup_graph(best_overall_);
        if (!best_raw_overall_.nodes.empty()) {
            cleanup_graph(best_raw_overall_);
        }
        update_discovery_metrics(last_executed_generation_, start_time);
        run_wall_time_sec_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();
        // §3.385: island runs previously omitted run.end (only run() emitted
        // it), leaving parent traces unterminated. Same position as run().
        trace_event("run.end", -1);
    }

private:
    EvolutionConfig config_;
    std::vector<Eigen::ArrayXd> X_;
    Eigen::ArrayXd y_;
    Eigen::ArrayXd y_weights_; // empty => uniform; else length == y_.size()
    bool has_y_weights_ = false;
    double y_weight_sum_ = 0.0;
    std::vector<double> seed_omegas_;
    std::vector<IndividualGraph> seed_graphs_;
    
    std::vector<IndividualGraph> population_;
    IndividualGraph best_overall_;
    IndividualGraph best_raw_overall_; // dual archive by raw_mse (E5)
    SubtreeCache gen_cache_; // Per-generation subtree cache
    std::vector<double> op_cdf_; // CDF for prior-weighted op sampling
    std::vector<double> binary_op_cdf_; // CDF for prior-weighted binary-op sampling
    std::vector<double> gate_mode_priors_; // §3.298 sanitized [add, mul, div, sub]
    std::vector<double> gate_mode_cdf_;    // CDF for prior-weighted gate-mode sampling
    // §3.257: shared run deadline for in-generation budget checks.
    std::chrono::steady_clock::time_point run_start_time_{};
    bool run_timing_active_ = false;
    int deadline_truncated_children_ = 0;
    int migrations_performed_ = 0;
    double debug_deadline_offset_seconds_ = 0.0;
    std::vector<int> allowed_unary_ops_;
    std::vector<int> allowed_binary_ops_;
    // P-83: membership tables mirrored from the vectors above.
    std::array<bool, 6> unary_allowed_table_{};
    std::array<bool, 3> binary_allowed_table_{};
    
    // S3.274: the seed actually drawn (== requested when >= 0).
    unsigned int actual_random_seed_ = 0;
    std::mt19937 rng_;
    std::ofstream trace_stream_;
    bool trace_enabled_ = false;
    bool last_crossover_valid_ = false;
    int crossover_attempts_ = 0;
    int crossover_fallback_mutations_ = 0;
    int trimmed_hard_drops_ = 0;
    int trimmed_soft_fallbacks_ = 0;
    // §3.426: last generation's effective explorer/main split.
    int last_num_explorers_ = 0;
    int last_main_pop_target_ = 0;
    bool last_main_population_elites_only_ = false;
    // M-280: how the run loop exited (was invisible — timeout and
    // clean completion were indistinguishable downstream).
    std::string termination_reason_ = "not_run";
    // S3.265: last generation actually executed (timeout/early-stop aware).
    // Post-loop discovery accounting must use this, not config_.generations.
    int last_executed_generation_ = 0;
    int crossover_successes_ = 0;
    // M-251: crossover failure reasons (summed across islands like attempts).
    int crossover_failures_size_ = 0;
    int crossover_failures_topology_ = 0;
    // M-283/M-274 diagnostics (plain ints; aggregated post-join like fd probes).
    int prior_entries_sanitized_ = 0;
    int priors_masked_by_allowed_ = 0;
    bool island_fallback_to_single_ = false;
    // §3.291: seeds assigned to each island (empty outside island mode).
    std::vector<int> island_seed_counts_;
    // P-04 diagnostics: FD probe volume + inert-param probes avoided.
    // Plain counters: each island engine is confined to one OpenMP thread
    // (parallel-for over islands) and the parent aggregates post-join.
    // NOTE: must stay copyable/movable — islands.reserve() moves engines.
    long long fd_probes_total_ = 0;
    long long fd_probes_skipped_inert_ = 0;
    int first_exact_generation_ = -1;
    double first_exact_time_sec_ = -1.0;
    int first_acceptable_generation_ = -1;
    double first_acceptable_time_sec_ = -1.0;
    int last_island_outer_threads_ = 1;
    int last_island_inner_threads_ = 1;

    double current_structural_mutation_rate_ = 0.05;
    double best_mse_history_ = 1e9;
    int plateau_counter_ = 0;
    std::vector<double> recent_best_;

    void set_y_weights(const Eigen::ArrayXd& y_weights) {
        has_y_weights_ = false;
        y_weights_ = Eigen::ArrayXd();
        y_weight_sum_ = static_cast<double>(y_.size());
        if (y_weights.size() == 0) return;
        if (y_weights.size() != y_.size()) {
            throw std::runtime_error("y_weights must be 1D with length matching y");
        }
        for (int i = 0; i < static_cast<int>(y_weights.size()); ++i) {
            if (!std::isfinite(y_weights(i)) || y_weights(i) < 0.0) {
                throw std::runtime_error("y_weights must be finite and non-negative");
            }
        }
        double total = y_weights.sum();
        if (!(total > 0.0) || !std::isfinite(total)) {
            throw std::runtime_error("y_weights must have positive total weight");
        }
        y_weights_ = y_weights;
        y_weight_sum_ = total;
        has_y_weights_ = true;
    }

    // Objective used for selection/fitness (weighted and/or robust).
    double objective_mse(const IndividualGraph& ind) const {
        // weighted_mse holds the search objective after evaluate_fitness_with_penalty
        // (plain weighted MSE, huber, trimmed, or student_t). Fall back to raw_mse
        // only if it was never evaluated.
        if (std::isfinite(ind.weighted_mse) && ind.weighted_mse < 1e90) {
            return ind.weighted_mse;
        }
        return ind.raw_mse;
    }

    // Early-stop / "exact" claims must use unweighted raw MSE so robust search
    // losses cannot declare success while true MSE is still large (E2/N5).
    double early_stop_metric(const IndividualGraph& ind) const {
        if (std::isfinite(ind.raw_mse) && ind.raw_mse < 1e90) {
            return ind.raw_mse;
        }
        return objective_mse(ind);
    }

    // Weighted median of vals using optional per-point weights (same length).
    // Falls back to unweighted median when weights are absent/mismatched.
    // §3.133: unweighted fallback averages the two middle values for even n
    // (NumPy convention); the old lower-median pick ([1,2,3,4] -> 3 vs 2.5)
    // silently disagreed with every NumPy-side statistic.
    static double unweighted_median_of(std::vector<double>& vals) {
        if (vals.empty()) return 0.0;
        std::sort(vals.begin(), vals.end());
        const size_t n = vals.size();
        if (n % 2 == 1) return vals[n / 2];
        return 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
    }
    static double weighted_median_of(std::vector<double>& vals,
                                     const Eigen::ArrayXd* weights,
                                     const std::vector<int>* weight_idx) {
        if (vals.empty()) return 0.0;
        if (weights == nullptr || weight_idx == nullptr ||
            weight_idx->size() != vals.size()) {
            return unweighted_median_of(vals);
        }
        std::vector<size_t> order(vals.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(),
                  [&](size_t a, size_t b) { return vals[a] < vals[b]; });
        double total = 0.0;
        for (size_t k = 0; k < order.size(); ++k) {
            const int wi = (*weight_idx)[order[k]];
            double w = (wi >= 0 && wi < static_cast<int>(weights->size()))
                           ? (*weights)(wi) : 0.0;
            // M-168: invalid weights map to zero (sample excluded). FFI (#25)
            // already rejects non-finite/negative/zero-total vectors, so this
            // is unreachable-today defense for direct engine use, not a silent
            // policy on user data.
            if (!std::isfinite(w) || w < 0.0) w = 0.0;
            total += w;
        }
        if (!(total > 0.0)) {
            return unweighted_median_of(vals);
        }
        double half = 0.5 * total;
        double cum = 0.0;
        for (size_t k = 0; k < order.size(); ++k) {
            const int wi = (*weight_idx)[order[k]];
            double w = (wi >= 0 && wi < static_cast<int>(weights->size()))
                           ? (*weights)(wi) : 0.0;
            if (!std::isfinite(w) || w < 0.0) w = 0.0;
            cum += w;
            if (cum >= half) return vals[order[k]];
        }
        return vals[order.back()];
    }

    // Robust residual scale via MAD (≈ σ for Gaussian).
    // N7: when y_weights_ are set, use weighted median/MAD to match Python _mad_scale.
    double mad_scale(const Eigen::ArrayXd& resid) const {
        const int n = static_cast<int>(resid.size());
        if (n <= 0) return 1.0;
        std::vector<double> vals;
        std::vector<int> idx;
        vals.reserve(static_cast<size_t>(n));
        idx.reserve(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            if (std::isfinite(resid(i))) {
                vals.push_back(resid(i));
                idx.push_back(i);
            }
        }
        if (vals.empty()) return 1.0;

        const bool use_w = has_y_weights_ && y_weights_.size() == resid.size();
        const Eigen::ArrayXd* wptr = use_w ? &y_weights_ : nullptr;
        const std::vector<int>* iptr = use_w ? &idx : nullptr;

        // Copy for median; weighted_median_of may reorder via index sort.
        std::vector<double> vals_for_med = vals;
        double med = weighted_median_of(vals_for_med, wptr, iptr);

        std::vector<double> abs_dev;
        abs_dev.reserve(vals.size());
        for (double v : vals) abs_dev.push_back(std::abs(v - med));
        double mad = weighted_median_of(abs_dev, wptr, iptr);
        double scale = 1.4826 * mad;
        if (!std::isfinite(scale) || scale < 1e-12) {
            // Weighted RMSE fallback when MAD collapses.
            if (use_w) {
                double acc = 0.0, wsum = 0.0;
                for (size_t k = 0; k < vals.size(); ++k) {
                    double w = y_weights_(idx[k]);
                    if (!std::isfinite(w) || w < 0.0) continue;
                    acc += w * vals[k] * vals[k];
                    wsum += w;
                }
                if (wsum > 0.0) {
                    scale = std::sqrt(acc / wsum);
                }
            } else {
                double acc = 0.0;
                int c = 0;
                for (int i = 0; i < n; ++i) {
                    if (std::isfinite(resid(i))) {
                        acc += resid(i) * resid(i);
                        ++c;
                    }
                }
                if (c > 0) {
                    scale = std::sqrt(acc / static_cast<double>(c));
                }
            }
            if (!std::isfinite(scale) || scale < 1e-12) scale = 1.0;
        }
        return scale;
    }

    double residual_mse(const Eigen::ArrayXd& pred, const Eigen::ArrayXd& y) const {
        const int n = static_cast<int>(pred.size());
        if (n <= 0 || pred.size() != y.size()) {
            return std::numeric_limits<double>::infinity();
        }
        // H-01: reject non-finite predictions before any loss aggregation so
        // NaN never enters fitness / std::sort comparisons.
        if (!pred.isFinite().all() || !y.isFinite().all()) {
            return std::numeric_limits<double>::infinity();
        }
        Eigen::ArrayXd resid = pred - y;

        // Plain (optionally weighted) MSE path - also used for diagnostics.
        auto weighted_mean_of = [&](const Eigen::ArrayXd& vals) -> double {
            if (has_y_weights_ && y_weights_.size() == vals.size()) {
                const double m = (y_weights_ * vals).sum() / y_weight_sum_;
                return std::isfinite(m) ? m : std::numeric_limits<double>::infinity();
            }
            const double m = vals.mean();
            return std::isfinite(m) ? m : std::numeric_limits<double>::infinity();
        };

        if (config_.loss_mode == LossMode::Mse) {
            return weighted_mean_of(resid.square());
        }

        if (config_.loss_mode == LossMode::Huber) {
            // M-172: Huber is scale-relative by construction (delta defaults
            // to the MAD scale, so the 0.5r^2/d(|r|-d/2) shape is unit-free);
            // the complexity/parsimony multiplier is a separate fixed term by
            // design, not normalized per loss mode. No alignment change.
            double d = config_.huber_delta;
            if (!(d > 0.0) || !std::isfinite(d)) d = mad_scale(resid);
            d = std::max(d, 1e-12);
            Eigen::ArrayXd loss(n);
            for (int i = 0; i < n; ++i) {
                double a = std::abs(resid(i));
                if (a <= d) loss(i) = 0.5 * resid(i) * resid(i);
                else loss(i) = d * (a - 0.5 * d);
            }
            return weighted_mean_of(loss);
        }

        if (config_.loss_mode == LossMode::TrimmedMse) {
            Eigen::ArrayXd sq = resid.square();
            double frac = std::clamp(config_.trim_fraction, 0.0, 0.45);
            std::vector<int> order(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i) order[static_cast<size_t>(i)] = i;
            // §3.135: trim by WEIGHT MASS, not by fixed residual count. The
            // old code kept round(n*(1-frac)) rows even with sample weights,
            // so zero-weight rows consumed the keep budget while heavy rows
            // could be trimmed. Unweighted path keeps the count behavior.
            if (has_y_weights_ && y_weights_.size() == n) {
                std::sort(order.begin(), order.end(),
                    [&](int a, int b) { return sq(a) < sq(b); });
                double w_total = 0.0;
                for (int i = 0; i < n; ++i) {
                    double w = y_weights_(i);
                    if (std::isfinite(w) && w > 0.0) w_total += w;
                }
                if (!(w_total > 0.0)) {
                    return std::numeric_limits<double>::infinity();
                }
                const double keep_mass = w_total * (1.0 - frac);
                double num = 0.0, den = 0.0;
                for (int k = 0; k < n; ++k) {
                    int i = order[static_cast<size_t>(k)];
                    double w = y_weights_(i);
                    if (!std::isfinite(w) || w <= 0.0) continue;
                    if (den + w > keep_mass && den > 0.0) break;
                    num += w * sq(i);
                    den += w;
                }
                return (den > 0.0) ? (num / den) : std::numeric_limits<double>::infinity();
            }
            int keep = std::max(1, static_cast<int>(std::llround(n * (1.0 - frac))));
            std::partial_sort(order.begin(), order.begin() + keep, order.end(),
                [&](int a, int b) { return sq(a) < sq(b); });
            double acc = 0.0;
            for (int k = 0; k < keep; ++k) acc += sq(order[static_cast<size_t>(k)]);
            return acc / static_cast<double>(keep);
        }

        // Student-t style heavy-tail loss: log(1 + (r/s)^2)
        double s = config_.huber_delta;
        if (!(s > 0.0) || !std::isfinite(s)) s = mad_scale(resid);
        s = std::max(s, 1e-12);
        Eigen::ArrayXd loss = (resid / s).square().log1p();
        return weighted_mean_of(loss);
    }

    double residual_mse_unweighted(const Eigen::ArrayXd& pred, const Eigen::ArrayXd& y) const {
        // Always plain MSE for raw_mse diagnostics / back-compat.
        // H-01: non-finite predictions must not yield NaN (ill-defined sort).
        if (pred.size() != y.size() || pred.size() == 0) {
            return std::numeric_limits<double>::infinity();
        }
        if (!pred.isFinite().all() || !y.isFinite().all()) {
            return std::numeric_limits<double>::infinity();
        }
        const double mse = (pred - y).square().mean();
        return std::isfinite(mse) ? mse : std::numeric_limits<double>::infinity();
    }

    // M-283 / §3.280 / §3.281: returns how many entries were sanitized (NaN/negative → 0).
    // Callers accumulate into prior_entries_sanitized_ so the Python result
    // can report it instead of zeroing silently.
    // §3.280: If all entries are invalid/zero, priors are reset to a balanced uniform
    // distribution instead of leaving an all-zero vector (which previously forced the
    // CDF to pick the last operator deterministically).
    static int normalize_prior_vector(std::vector<double>& priors) {
        int sanitized = 0;
        double sum = 0.0;
        for (double& p : priors) {
            if (!std::isfinite(p) || p < 0.0) {
                p = 0.0;
                ++sanitized;
            }
            sum += p;
        }
        if (sum > 0.0) {
            for (double& p : priors) {
                p /= sum;
            }
        } else if (!priors.empty()) {
            // §3.280: all-zero/invalid priors fallback to uniform
            double uniform_val = 1.0 / static_cast<double>(priors.size());
            for (double& p : priors) {
                p = uniform_val;
            }
        }
        return sanitized;
    }

    // §3.281: build_cdf with sum normalization before pinning endpoint
    static std::vector<double> build_cdf(const std::vector<double>& priors) {
        return build_prior_cdf(priors);
    }

    template <typename EnumT>
    static std::vector<int> sanitize_allowed_ops(const std::vector<int>& raw, int max_value) {
        std::vector<int> allowed;
        allowed.reserve(raw.size());
        for (int v : raw) {
            if (v >= 0 && v <= max_value && std::find(allowed.begin(), allowed.end(), v) == allowed.end()) {
                allowed.push_back(v);
            }
        }
        return allowed;
    }

    // S3.283 helpers: zero disallowed mass, then keep the uniform
    // fallback (all-masked) inside the allowed set instead of spreading
    // it back over disallowed ops.
    void mask_disallowed_priors(std::vector<double>& priors, size_t max_idx, bool unary) {
        for (size_t i = 0; i < priors.size() && i <= max_idx; ++i) {
            bool allowed = unary ? unary_op_allowed(static_cast<UnaryOp>(i))
                                 : binary_op_allowed(static_cast<BinaryOp>(i));
            if (!allowed) {
                if (priors[i] != 0.0) ++priors_masked_by_allowed_;
                priors[i] = 0.0;
            }
        }
        // S3.282: slots past the enum range are never sampled (sampler
        // breaks at the max); drop their mass so they cannot dilute the CDF.
        for (size_t i = max_idx + 1; i < priors.size(); ++i) {
            if (priors[i] != 0.0) ++priors_masked_by_allowed_;
            priors[i] = 0.0;
        }
    }
    void spread_uniform_over_allowed(std::vector<double>& priors, size_t max_idx, bool unary) {
        bool masks_active = unary ? !allowed_unary_ops_.empty() : !allowed_binary_ops_.empty();
        if (!masks_active || priors.empty()) return;
        double allowed_mass = 0.0;
        size_t allowed_count = 0;
        for (size_t i = 0; i < priors.size() && i <= max_idx; ++i) {
            bool allowed = unary ? unary_op_allowed(static_cast<UnaryOp>(i))
                                 : binary_op_allowed(static_cast<BinaryOp>(i));
            if (allowed) { allowed_mass += priors[i]; ++allowed_count; }
        }
        if (allowed_mass <= 0.0 && allowed_count > 0) {
            double uniform_val = 1.0 / static_cast<double>(allowed_count);
            for (size_t i = 0; i < priors.size() && i <= max_idx; ++i) {
                bool allowed = unary ? unary_op_allowed(static_cast<UnaryOp>(i))
                                     : binary_op_allowed(static_cast<BinaryOp>(i));
                priors[i] = allowed ? uniform_val : 0.0;
            }
        }
    }
    // P-83: membership was a linear scan of a vector that every mutation draw
    // re-walks. A fixed boolean table makes it one indexed load, and the
    // masks are small enough (6 unary / 3 binary ops) that the table costs
    // nothing to keep beside the vector.
    void build_allowed_op_tables() {
        unary_allowed_table_.fill(false);
        binary_allowed_table_.fill(false);
        for (int v : allowed_unary_ops_) {
            if (v >= 0 && v < static_cast<int>(unary_allowed_table_.size()))
                unary_allowed_table_[static_cast<std::size_t>(v)] = true;
        }
        for (int v : allowed_binary_ops_) {
            if (v >= 0 && v < static_cast<int>(binary_allowed_table_.size()))
                binary_allowed_table_[static_cast<std::size_t>(v)] = true;
        }
    }

    bool unary_op_allowed(UnaryOp op) const {
        if (allowed_unary_ops_.empty()) return true;
        const std::size_t value = static_cast<std::size_t>(op);
        if (value >= unary_allowed_table_.size()) return false;
        return unary_allowed_table_[value];
    }

    bool binary_op_allowed(BinaryOp op) const {
        if (allowed_binary_ops_.empty()) return true;
        const std::size_t value = static_cast<std::size_t>(op);
        if (value >= binary_allowed_table_.size()) return false;
        return binary_allowed_table_[value];
    }

    int tournament_select(int k = 5) {
        if (population_.empty()) return 0;
        std::uniform_int_distribution<int> dist(0, static_cast<int>(population_.size()) - 1);
        int best_idx = dist(rng_);
        // §3.423: stale finite fitness must not beat fresh scores. Prefer
        // fitness-valid candidates; all-invalid falls back to best-any so
        // early generations (nothing scored yet) still make progress.
        int best_valid_idx = population_[best_idx].fitness_valid ? best_idx : -1;
        for (int i = 1; i < k; ++i) {
            int idx = dist(rng_);
            if (is_better_champion(population_[idx], population_[best_idx])) {
                best_idx = idx;
            }
            if (population_[idx].fitness_valid &&
                (best_valid_idx < 0 ||
                 is_better_champion(population_[idx], population_[best_valid_idx]))) {
                best_valid_idx = idx;
            }
        }
        return best_valid_idx >= 0 ? best_valid_idx : best_idx;
    }
    double run_wall_time_sec_ = 0.0;

    void update_discovery_metrics(int generation, const std::chrono::steady_clock::time_point& start_time) {
        const bool is_exact = (early_stop_metric(best_overall_) < config_.early_stop_mse && best_overall_.nodes.size() <= static_cast<size_t>(config_.early_stop_max_nodes));
        // Acceptable band also uses raw MSE so robust objectives do not over-claim.
        const bool is_acceptable =
            (early_stop_metric(best_overall_) < config_.acceptable_mse &&
             static_cast<int>(best_overall_.nodes.size()) <= config_.acceptable_complexity);

        if (is_exact && first_exact_generation_ < 0) {
            first_exact_generation_ = generation;
            first_exact_time_sec_ = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - start_time
            ).count();
        }
        if (is_acceptable && first_acceptable_generation_ < 0) {
            first_acceptable_generation_ = generation;
            first_acceptable_time_sec_ = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - start_time
            ).count();
        }
    }

    // §3.270: non-finite doubles are not valid JSON (NaN/Inf). Emit null.
    static void json_write_finite(std::ostream& os, double v) {
        if (std::isfinite(v)) os << v;
        else os << "null";
    }

    static std::string json_escape(const std::string& s) {
        std::string out;
        out.reserve(s.size());
        for (char c : s) {
            switch (c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (static_cast<unsigned char>(c) < 0x20) out += "?";
                    else out += c;
            }
        }
        return out;
    }

    void trace_event(const char* event, int generation) {
        if (!trace_enabled_) return;

        trace_stream_ << "{\"event\":\"" << event << "\"";
        if (generation >= 0) trace_stream_ << ",\"generation\":" << generation;

        if (!population_.empty()) {
            const auto best_it = std::min_element(
                population_.begin(), population_.end(),
                [](const IndividualGraph& a, const IndividualGraph& b) { return a.fitness < b.fitness; }
            );
            trace_stream_ << ",\"best_fitness\":";
            json_write_finite(trace_stream_, best_it->fitness);
            trace_stream_ << ",\"best_raw_mse\":";
            json_write_finite(trace_stream_, best_it->raw_mse);
            trace_stream_ << ",\"best_complexity\":" << best_it->complexity();
            trace_stream_ << ",\"best_nodes\":" << best_it->nodes.size();
        }

        trace_stream_ << ",\"population\":[";
        for (size_t i = 0; i < population_.size(); ++i) {
            const auto& ind = population_[i];
            if (i) trace_stream_ << ",";
            trace_stream_ << "{\"idx\":" << i
                          << ",\"fitness\":";
            json_write_finite(trace_stream_, ind.fitness);
            trace_stream_ << ",\"raw_mse\":";
            json_write_finite(trace_stream_, ind.raw_mse);
            trace_stream_ << ",\"complexity\":" << ind.complexity()
                          << ",\"nodes\":" << ind.nodes.size()
                          << ",\"age\":" << ind.age;
            if (config_.trace_include_formulas) {
                std::string formula = get_formula_string(ind, static_cast<int>(X_.size()));
                trace_stream_ << ",\"formula\":\"" << json_escape(formula) << "\"";
            }
            trace_stream_ << "}";
        }
        trace_stream_ << "]";

        trace_stream_ << ",\"best_overall_fitness\":";
        json_write_finite(trace_stream_, best_overall_.fitness);
        trace_stream_ << ",\"best_overall_raw_mse\":";
        json_write_finite(trace_stream_, best_overall_.raw_mse);
        if (config_.trace_include_formulas && !best_overall_.nodes.empty()) {
            std::string best_formula = get_formula_string(best_overall_, static_cast<int>(X_.size()));
            trace_stream_ << ",\"best_overall_formula\":\"" << json_escape(best_formula) << "\"";
        }
        trace_stream_ << "}\n";
        trace_stream_.flush();
    }

    void sanitize_config() {
        config_.pop_size = std::max(1, config_.pop_size);
        config_.elite_size = std::max(1, std::min(config_.elite_size, config_.pop_size));
        config_.num_islands = std::max(1, config_.num_islands);
        config_.max_nodes = std::max(4, config_.max_nodes);
        config_.migration_size = std::max(1, config_.migration_size);
        config_.topology_phase_generations = std::max(0, config_.topology_phase_generations);
        config_.topology_refine_interval = std::max(1, config_.topology_refine_interval);
        config_.stagnation_window = std::max(5, config_.stagnation_window);
        config_.diversity_floor = std::clamp(config_.diversity_floor, 0.0, 1.0);
        config_.restart_fraction = std::clamp(config_.restart_fraction, 0.0, 0.8);
        config_.topology_phase_mutation_boost = std::max(1.0, config_.topology_phase_mutation_boost);
        config_.post_restart_mutation_boost = std::max(1.0, config_.post_restart_mutation_boost);
        config_.lm_max_iterations = std::max(1, config_.lm_max_iterations);
        config_.lm_lambda_init = std::max(1e-8, config_.lm_lambda_init);
    }
    
    // Sample a UnaryOp using classifier priors (if available) or uniform
    // §3.282: bounds-checked index casting ensures loop index never exceeds UnaryOp::Abs.
    // §3.285: document uniform fallback distribution (Periodic, Power, IntPow, Exp, Log).
    // §3.286: hardcoded fallback guards against returning disallowed ops.
    UnaryOp sample_unary_op() {
        std::uniform_real_distribution<double> u(0.0, 1.0);
        if (!op_cdf_.empty()) {
            for (int attempt = 0; attempt < 16; ++attempt) {
                double r = u(rng_);
                for (size_t i = 0; i < op_cdf_.size(); ++i) {
                    if (i > static_cast<size_t>(UnaryOp::Abs)) break;
                    UnaryOp op = static_cast<UnaryOp>(i);
                    if (r <= op_cdf_[i] && unary_op_allowed(op)) return op;
                }
            }
            for (int op = 0; op <= static_cast<int>(UnaryOp::Abs); ++op) {
                if (unary_op_allowed(static_cast<UnaryOp>(op))) {
                    return static_cast<UnaryOp>(op);
                }
            }
            return UnaryOp::Log;
        }
        // Uniform: 0=Periodic, 1=Power, 2=IntPow, 3=Exp, 4=Log
        const UnaryOp defaults[] = {
            UnaryOp::Periodic, UnaryOp::Power, UnaryOp::IntPow, UnaryOp::Exp, UnaryOp::Log
        };
        for (int attempt = 0; attempt < 16; ++attempt) {
            double op_choice = u(rng_);
            UnaryOp op = UnaryOp::Log;
            if (op_choice < 0.25) op = UnaryOp::Periodic;
            else if (op_choice < 0.50) op = UnaryOp::Power;
            else if (op_choice < 0.70) op = UnaryOp::IntPow;
            else if (op_choice < 0.85) op = UnaryOp::Exp;
            if (unary_op_allowed(op)) return op;
        }
        for (UnaryOp op : defaults) {
            if (unary_op_allowed(op)) return op;
        }
        // §3.286: if Log is disallowed, return any allowed unary op before bare Log fallback
        for (int op = 0; op <= static_cast<int>(UnaryOp::Abs); ++op) {
            if (unary_op_allowed(static_cast<UnaryOp>(op))) {
                return static_cast<UnaryOp>(op);
            }
        }
        return UnaryOp::Log;
    }

    BinaryOp sample_binary_op() {
        std::uniform_real_distribution<double> u(0.0, 1.0);
        if (!binary_op_cdf_.empty()) {
            for (int attempt = 0; attempt < 16; ++attempt) {
                double r = u(rng_);
                for (size_t i = 0; i < binary_op_cdf_.size(); ++i) {
                    if (i > static_cast<size_t>(BinaryOp::Aggregation)) break;
                    BinaryOp op = static_cast<BinaryOp>(i);
                    if (r <= binary_op_cdf_[i] && binary_op_allowed(op)) return op;
                }
            }
            for (int op = 0; op <= static_cast<int>(BinaryOp::Aggregation); ++op) {
                if (binary_op_allowed(static_cast<BinaryOp>(op))) {
                    return static_cast<BinaryOp>(op);
                }
            }
            return BinaryOp::Aggregation;
        }
        const BinaryOp defaults[] = {
            BinaryOp::Arithmetic, BinaryOp::Division, BinaryOp::Aggregation
        };
        for (int attempt = 0; attempt < 16; ++attempt) {
            double r = u(rng_);
            BinaryOp op = BinaryOp::Aggregation;
            if (r < 0.45) op = BinaryOp::Arithmetic;
            else if (r < 0.75) op = BinaryOp::Division;
            if (binary_op_allowed(op)) return op;
        }
        for (BinaryOp op : defaults) {
            if (binary_op_allowed(op)) return op;
        }
        // §3.286: if Aggregation is disallowed, return any allowed binary op before fallback
        for (int op = 0; op <= static_cast<int>(BinaryOp::Aggregation); ++op) {
            if (binary_op_allowed(static_cast<BinaryOp>(op))) {
                return static_cast<BinaryOp>(op);
            }
        }
        return BinaryOp::Aggregation;
    }

    bool unary_wrap_allowed(const IndividualGraph& graph, int child_idx,
                            UnaryOp op) const {
        return sr::unary_wrap_allowed(graph, child_idx, op);
    }

    // §3.286/§3.287: sample a wrap-safe unary op. Returns false when the
    // allowed mask and the wrap constraints have no overlap; callers must
    // then abandon the structural change instead of emitting a forbidden
    // nesting (the old fallback returned sample_unary_op() unchecked).
    bool sample_unary_op_for_child(const IndividualGraph& graph,
                                   int child_idx,
                                   UnaryOp& out) {
        return find_wrap_safe_unary_op(
            graph, child_idx,
            [&](UnaryOp op) { return unary_op_allowed(op); },
            [&]() { return sample_unary_op(); },
            out);
    }

    // §3.303 / §3.304: seed_arithmetic_gate initializes beta, gamma for
    // arithmetic gates (0=add, 1=mul, 2=soft_div_gate, 3=sub).
    // Note: soft_div_gate (beta=2, gamma=-1) blends soft division with arithmetic
    // branches in eval.h; distinct from protected BinaryOp::Division.
    void seed_arithmetic_gate(OpNode& node) {
        // §3.298: weighted gate-mode draw when a prior is configured.
        const int mode = sample_gate_mode_from_cdf(gate_mode_cdf_, rng_);
        switch (mode) {
            case 0:
                node.beta = 1.0;
                node.gamma = 1.0;
                break;
            case 1:
                node.beta = 2.0;
                node.gamma = 1.0;
                break;
            case 2:
                node.beta = 2.0;
                node.gamma = -1.0;
                break;
            default:
                node.beta = 1.0;
                node.gamma = -1.0;
                break;
        }
        node.tau = 1.0;
    }

    // H-03: keep unary inner params in safe ranges after Adam/LM/mutation.
    // Exp uses tighter omega/phi so omega*x+phi cannot explode into Inf.
    // §3.326/§3.327: Power exponent sampler honoring the configured domain.
    // Interesting-value table when it intersects [p_min, p_max]; bounded
    // continuous fallback when the range misses the table (never leaves an
    // unbounded Gaussian/default in place for Power nodes).
    double sample_power_exponent() {
        const double table[] = {-1.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0};
        std::vector<double> valid;
        for (double c : table) {
            if (c >= config_.p_min && c <= config_.p_max) valid.push_back(c);
        }
        if (!valid.empty()) {
            std::uniform_int_distribution<int> d(0, static_cast<int>(valid.size()) - 1);
            return valid[static_cast<size_t>(d(rng_))];
        }
        double lo = config_.p_min, hi = config_.p_max;
        if (!(lo < hi) || !std::isfinite(lo) || !std::isfinite(hi)) return 1.0;
        return std::uniform_real_distribution<double>(lo, hi)(rng_);
    }

    void clamp_unary_inner_params(OpNode& node) const {
        // §3.328/§3.329: IntPow's exponent is discrete and lives on 2..6.
        // Round and clamp it BEFORE the continuous [p_min, p_max] clamp; the
        // old order truncated 4..6 to p_max (default 3) on every pass. Doing
        // the round here also means a small continuous mutation of an already
        // integral exponent rounds back to the same integer, so a separate
        // discrete mutation operator is unnecessary (and changed replay).
        if (node.type == NodeType::Unary && node.unary_op == UnaryOp::IntPow) {
            if (!std::isfinite(node.p)) node.p = 2.0;
            // Round first, then clamp the rounded double: eval.h rounds and
            // clamps an int, but clamping in double avoids overflow on a huge
            // stored p before it reaches the 2..6 domain.
            node.p = std::clamp(std::round(node.p), 2.0, 6.0);
        } else {
            node.p = std::clamp(node.p, config_.p_min, config_.p_max);
            if (!std::isfinite(node.p)) node.p = 1.0;
        }
        if (node.type == NodeType::Unary && node.unary_op == UnaryOp::Exp) {
            node.omega = std::clamp(node.omega, config_.exp_omega_min, config_.exp_omega_max);
            node.phi = std::clamp(node.phi, config_.exp_phi_min, config_.exp_phi_max);
        } else {
            node.omega = std::clamp(node.omega, config_.omega_min, config_.omega_max);
            node.phi = std::clamp(node.phi, config_.phi_min, config_.phi_max);
        }
        if (!std::isfinite(node.omega)) node.omega = 1.0;
        if (!std::isfinite(node.phi)) node.phi = 0.0;
    }
    
    IndividualGraph create_random_individual(int n_inputs) {
        IndividualGraph ind;
        // §3.293: guard n_inputs <= 0 to avoid invalid distributions in child_dist(0, -1)
        if (n_inputs <= 0) {
            ind.nodes.resize(1);
            ind.nodes[0].type = NodeType::Constant;
            ind.nodes[0].value = 1.0;
            ind.output_weights = {1.0};
            ind.output_bias = 0.0;
            return ind;
        }
        std::uniform_int_distribution<int> num_nodes_dist(3, 8); // compact graphs
        int num_nodes = num_nodes_dist(rng_);
        ind.nodes.resize(num_nodes);

        std::uniform_real_distribution<double> runif(0.0, 1.0);
        std::normal_distribution<double> rnorm(0.0, 1.0);

        for (int i = 0; i < num_nodes; ++i) {
            auto& node = ind.nodes[i];
            node.p = 1.0 + rnorm(rng_)*0.5;
            node.omega = 1.0 + rnorm(rng_);

            // Inject seeded omegas if available
            if (!seed_omegas_.empty() && runif(rng_) < 0.6) {
                std::uniform_int_distribution<int> seed_dist(0, static_cast<int>(seed_omegas_.size()) - 1);
                node.omega = seed_omegas_[seed_dist(rng_)];
            }

            node.phi = rnorm(rng_);
            node.amplitude = 1.0;  // Fixed - SVD handles scaling via output_weights
            node.beta = 1.5 + rnorm(rng_)*0.5;
            node.gamma = 1.0 + rnorm(rng_)*0.5;
            node.tau = 1.0;

            // -- FIX: Only node 0 is Input. All others are Unary/Binary. --
            // This prevents multiple collinear 'x' columns in the SVD.
            if (i < n_inputs) {
                node.type = NodeType::Input;
                node.feature_idx = i;
            } else {
                if (runif(rng_) < 0.6 || i < n_inputs + 1) {
                    std::uniform_int_distribution<int> child_dist(0, i - 1);
                    const int new_child = child_dist(rng_);
                    UnaryOp chosen = UnaryOp::Periodic;
                    if (!sample_unary_op_for_child(ind, new_child, chosen)) {
                        // §3.287: no allowed wrap-safe unary op — use a
                        // constant instead of an illegal nested op.
                        node.type = NodeType::Constant;
                        node.value = 1.0;
                        normalize_node_fields(node);
                        continue;
                    }
                    node.type = NodeType::Unary;
                    node.left_child = new_child;
                    node.unary_op = chosen;
                    if (node.unary_op == UnaryOp::Power && runif(rng_) < 0.7) {
                        node.p = sample_power_exponent();
                    }
                    // §3.326: Power nodes keeping the pre-draw (30% branch)
                    // are clamped into the configured domain (was unbounded
                    // Gaussian). IntPow keeps its fixed 2..6 table below.
                    if (node.unary_op == UnaryOp::Power) {
                        node.p = std::clamp(node.p, config_.p_min, config_.p_max);
                    }
                    if (node.unary_op == UnaryOp::IntPow) {
                        const int intpow_candidates[] = {2, 3, 4, 5, 6};
                        std::uniform_int_distribution<int> ip_dist(0, 4);
                        node.p = static_cast<double>(intpow_candidates[ip_dist(rng_)]);
                    }
                    // Seed Exp nodes with useful omega values (including negative for exp(-x))
                    if (node.unary_op == UnaryOp::Exp) {
                        const double exp_omega_seeds[] = {-2.0, -1.0, -0.5, 0.5, 1.0, 2.0};
                        std::uniform_int_distribution<int> eo_dist(0, 5);
                        node.omega = exp_omega_seeds[eo_dist(rng_)];
                        node.phi = 0.0; // Exp shift is rarely needed at init
                    }
                } else {
                    node.type = NodeType::Binary;
                    node.binary_op = sample_binary_op();
                    // §3.298: random init left beta/gamma at a generic blend
                    // (1.5/1.0 Gaussian), so the gate-mode prior could never
                    // take effect. Seed a real mode for Arithmetic nodes.
                    if (node.binary_op == BinaryOp::Arithmetic) {
                        seed_arithmetic_gate(node);
                    }

                    std::uniform_int_distribution<int> child_dist(0, i - 1);
                    node.left_child = child_dist(rng_);
                    // Ensure different children for Binary to avoid (x+x)/2 == x
                    if (i >= 2) {
                        node.right_child = child_dist(rng_);
                        int tries = 0;
                        while (node.right_child == node.left_child && tries < 5) {
                            node.right_child = child_dist(rng_);
                            tries++;
                        }
                    } else {
                        node.right_child = node.left_child;
                    }
                }
            }
        }

        ind.output_weights.resize(num_nodes);
        for (int i = 0; i < num_nodes; ++i) {
            ind.output_weights[i] = rnorm(rng_) * 0.1;
        }
        ind.output_bias = rnorm(rng_) * 0.1;
        return ind;
    }

    // E3: seed capacity - allow up to seed_fraction of pop (default 50%).
    // §3.288: effective fraction uses the same [0.1, 0.9] bound as the pybind
    // boundary, so provenance and executed capacity cannot disagree.
    // §3.289: tiny islands keep a documented 25% anti-starvation floor, but a
    // request is never silently raised to pop-1, and at least one random slot
    // always survives when pop > 1.
    double effective_seed_fraction() const {
        double frac = config_.seed_fraction;
        if (!(frac > 0.0) || !std::isfinite(frac)) frac = 0.5;
        return std::clamp(frac, 0.1, 0.9);
    }

    int max_seed_capacity() const {
        const int pop = std::max(1, config_.pop_size);
        const int n_seeds = static_cast<int>(seed_graphs_.size());
        if (n_seeds <= 0) return 0;
        const double frac = effective_seed_fraction();
        int cap = std::max(1, static_cast<int>(std::ceil(frac * static_cast<double>(pop))));
        if (pop <= 12) {
            // Historical pop/4 starvation (e.g. 12 -> 3) is the floor we
            // refuse to go below; it no longer overrides a larger request.
            const int anti_starvation = std::max(1, pop / 4);
            cap = std::max(cap, std::min(anti_starvation, pop > 1 ? pop - 1 : 1));
        }
        cap = std::min(cap, pop);
        if (pop > 1) cap = std::min(cap, pop - 1);
        return std::min(cap, n_seeds);
    }

    // E5/E7(tracker): champion compare - lower penalized fitness wins; on near-ties
    // prefer better unweighted raw_mse (export/protocol accuracy).
    static bool is_better_champion(const IndividualGraph& cand, const IndividualGraph& best) {
        constexpr double kFitEps = 1e-12;
        if (!std::isfinite(cand.fitness)) return false;
        if (!std::isfinite(best.fitness)) return true;
        if (cand.fitness < best.fitness - kFitEps) return true;
        if (cand.fitness > best.fitness + kFitEps) return false;
        // Fitness tie (or numerically equal): prefer raw_mse, then fewer nodes.
        if (std::isfinite(cand.raw_mse) && std::isfinite(best.raw_mse)) {
            if (cand.raw_mse < best.raw_mse - kFitEps) return true;
            if (cand.raw_mse > best.raw_mse + kFitEps) return false;
        }
        return cand.nodes.size() < best.nodes.size();
    }

    void consider_champion(const IndividualGraph& cand) {
        if (cand.nodes.empty()) return;
        if (best_overall_.nodes.empty() || is_better_champion(cand, best_overall_)) {
            best_overall_ = cand;
        }
        // Dual archive: best plain MSE regardless of complexity penalty (export aid).
        // §3.422: the old test admitted any finite raw_mse — including graphs
        // whose penalized fitness is non-finite (never usable for export;
        // select_export_champion re-checks fitness before use). Require finite
        // fitness for admission; strict < keeps the incumbent on exact ties
        // (same stability rule as the fitness archive above).
        if (best_raw_overall_.nodes.empty()
            || (std::isfinite(cand.raw_mse) && std::isfinite(cand.fitness)
                && (!std::isfinite(best_raw_overall_.raw_mse)
                    || cand.raw_mse < best_raw_overall_.raw_mse))) {
            best_raw_overall_ = cand;
        }
    }

    // Prefer fitness champion; if dual raw archive is much better on raw_mse and
    // not much worse on fitness, export the raw champion (protocol accuracy).
    IndividualGraph select_export_champion() const {
        if (best_raw_overall_.nodes.empty()) return best_overall_;
        if (best_overall_.nodes.empty()) return best_raw_overall_;
        constexpr double kFitSlack = 0.05; // 5% fitness slack
        const double fit_lim = best_overall_.fitness * (1.0 + kFitSlack) + 1e-12;
        if (std::isfinite(best_raw_overall_.fitness)
            && best_raw_overall_.fitness <= fit_lim
            && std::isfinite(best_raw_overall_.raw_mse)
            && std::isfinite(best_overall_.raw_mse)
            && best_raw_overall_.raw_mse < best_overall_.raw_mse - 1e-15) {
            return best_raw_overall_;
        }
        return best_overall_;
    }

    void initialize_population() {
        current_structural_mutation_rate_ = config_.mutation_rate_structural;
        best_mse_history_ = 1e9;
        plateau_counter_ = 0;
        recent_best_.clear();
        recent_best_.reserve(config_.stagnation_window + 2);
        population_.resize(config_.pop_size);
        int n_inputs = static_cast<int>(X_.size());
        
        int seeded = 0;
        // E3: seed first max_seed graphs (capacity raised vs historical pop/4).
        int max_seed = max_seed_capacity();
        // Light shuffle of seed order under RNG so unused tails rotate across runs
        // when seeds > capacity (single-pop). Islands already shard seed lists.
        std::vector<int> seed_order(static_cast<size_t>(seed_graphs_.size()));
        for (int i = 0; i < static_cast<int>(seed_graphs_.size()); ++i) seed_order[static_cast<size_t>(i)] = i;
        if (seed_order.size() > 1) {
            std::shuffle(seed_order.begin(), seed_order.end(), rng_);
        }
        for (int i = 0; i < max_seed; ++i) {
            population_[i] = seed_graphs_[static_cast<size_t>(seed_order[static_cast<size_t>(i)])];
            // §3.295: reset transient/stale age and ranking state on inserted seeds
            // so initial non-dominated sort / AFPO treats fresh seeds cleanly.
            population_[i].age = 0;
            population_[i].pareto_rank = 0;
            population_[i].crowding_distance = 0.0;
            population_[i].fitness_valid = false;
            seeded++;
        }
        
        // Fill rest with random individuals
        for (int i = seeded; i < config_.pop_size; ++i) {
            population_[i] = create_random_individual(n_inputs);
        }
    }
    
    void evaluate_population() {
        int samples = static_cast<int>(y_.size());
        // Engine does not own X/y; eval lambda closes over EvolutionEngine data.
        ParallelExecutionEngine executor;

        // E6: skip re-eval of individuals already scored (elites carried over,
        // children scored at birth). Mutate/crossover clear fitness_valid.
        executor.evaluate_population(population_, [&](IndividualGraph& ind, SubtreeCache& tc) {
            if (ind.fitness_valid) return;
            evaluate_fitness_with_penalty(ind, X_, y_, samples, &tc);
        }, config_.eval_num_threads);

        // Pull the global merged cache out of executor
        gen_cache_ = executor.take_gen_cache();
    }

    uint64_t graph_signature(const IndividualGraph& graph) const {
        if (graph.nodes.empty()) return 0ULL;
        std::vector<uint64_t> node_hashes(graph.nodes.size(), 0ULL);
        for (int i = 0; i < static_cast<int>(graph.nodes.size()); ++i) {
            node_hashes[i] = compute_node_hash(graph, i, node_hashes);
        }

        uint64_t h = node_hashes.back();
        for (double w : graph.output_weights) {
            h = hash_combine(h, quantize(w));
        }
        h = hash_combine(h, quantize(graph.output_bias));
        return h;
    }

    double population_diversity_ratio(const std::vector<IndividualGraph>& pop) const {
        if (pop.empty()) return 0.0;
        std::unordered_set<uint64_t> signatures;
        signatures.reserve(pop.size());
        for (const auto& ind : pop) {
            signatures.insert(graph_signature(ind));
        }
        return static_cast<double>(signatures.size()) / static_cast<double>(pop.size());
    }

    void inject_restarts(std::vector<IndividualGraph>& pop) {
        int budget = static_cast<int>(std::floor(config_.restart_fraction * static_cast<double>(pop.size())));
        budget = std::max(1, std::min(budget, std::max(0, config_.pop_size - config_.elite_size)));
        if (budget <= 0) return;

        int n_inputs = static_cast<int>(X_.size());
        std::uniform_int_distribution<int> elite_dist(0, std::max(0, config_.elite_size - 1));
        for (int i = 0; i < budget; ++i) {
            int idx = static_cast<int>(pop.size()) - 1 - i;
            if (idx < config_.elite_size || idx < 0) break;

            if (i % 2 == 0 && config_.elite_size > 0) {
                int parent_idx = elite_dist(rng_);
                pop[idx] = macro_mutate(pop[parent_idx]);
            } else {
                // Random immigrant for diversity reset.
                IndividualGraph immigrant = create_random_individual(n_inputs);
                immigrant.age = 0;
                pop[idx] = std::move(immigrant);
            }
        }
    }
    
    // Evaluate fitness including complexity and soft rounding penalty.
    // raw_mse: always plain unweighted MSE (diagnostics / back-compat).
    // weighted_mse: search objective (weights and/or robust loss from residual_mse).
    // fitness: search objective * complexity penalty.
    double evaluate_fitness_with_penalty(IndividualGraph& graph, const std::vector<Eigen::ArrayXd>& X, const Eigen::ArrayXd& y, int num_samples, SubtreeCache* tc = nullptr) {
        // H-06: re-apply engine temperature on every fitness eval so this thread's
        // TLS (and, via set_arithmetic_temperature, the process default for fresh
        // OMP workers) matches config_. Concurrent engines keep independent TLS.
        set_arithmetic_temperature(config_.arithmetic_temperature);
        Eigen::ArrayXd pred;
        if (tc != nullptr) {
            std::vector<Eigen::ArrayXd> cache_out;
            pred = evaluate_graph_cached(graph, X, num_samples, cache_out, *tc);
        } else {
            pred = evaluate_graph_simple(graph, X, num_samples);
        }
        // H-01: non-finite pred/MSE → worst finite fitness so sort stays total-ordered.
        if (pred.size() != y.size() || !pred.isFinite().all()) {
            graph.raw_mse = std::numeric_limits<double>::infinity();
            graph.weighted_mse = std::numeric_limits<double>::infinity();
            graph.fitness = 1e30;
            graph.fitness_valid = true;
            return graph.fitness;
        }
        const double unweighted_mse = residual_mse_unweighted(pred, y);
        const double search_obj = residual_mse(pred, y);
        graph.raw_mse = unweighted_mse;
        graph.weighted_mse = search_obj;
        if (!std::isfinite(unweighted_mse) || !std::isfinite(search_obj)) {
            graph.raw_mse = std::numeric_limits<double>::infinity();
            graph.weighted_mse = std::numeric_limits<double>::infinity();
            graph.fitness = 1e30;
            graph.fitness_valid = true;
            return graph.fitness;
        }
        // Selection always uses search objective (weights + robust loss when set).
        const double mse = search_obj;
        
        double penalty = 0.0;
        if (config_.round_penalty_weight > 0) {
            for (const auto& node : graph.nodes) {
                if (node.type == NodeType::Unary) {
                    double frac_p = node.p - std::floor(node.p);
                    double dist_p = std::min(frac_p, 1.0 - frac_p);
                    penalty += dist_p * dist_p;
                    
                    double frac_o = node.omega - std::floor(node.omega);
                    double dist_o = std::min(frac_o, 1.0 - frac_o);
                    penalty += dist_o * dist_o;

                    // P8: soft anti-trig-bloat (shared predicates with hard ban below).
                    if (is_low_omega_periodic(node)) {
                        penalty += 5.0 * (0.1 - std::abs(node.omega));
                    }
                    if (is_nested_periodic(graph, node)) {
                        penalty += 5.0;
                    }
                }
                // P2: Arithmetic entropy penalty - push soft binary ops toward discrete
                // selection. Lower entropy = more committed to one operation.
                if (node.type == NodeType::Binary && node.binary_op == BinaryOp::Arithmetic) {
                    auto w = arithmetic_soft_weights(node);
                    double entropy = 0.0;
                    for (int k = 0; k < 4; ++k) {
                        if (w[k] > 1e-10) entropy -= w[k] * std::log(w[k]);
                    }
                    penalty += 0.1 * entropy;  // max entropy = ln(4) ≈ 1.39
                }
            }
        }
        
        // Parsimony pressure: penalize active weighted complexity, not just
        // graph length. This keeps dead columns cheap to prune while making
        // risky active operators pay their way.
        int active_complexity = graph.active_complexity();
        // S5-13: inactive count must use node count, not weighted complexity units.
        int inactive_nodes = std::max(0, static_cast<int>(graph.nodes.size()) - graph.active_node_count());
        
        // Scale-invariant parsimony: a graph must improve MSE by roughly 1.2%
        // per active complexity unit to justify added structure.
        double complexity_penalty_factor = 1.2e-2 * active_complexity + 5e-4 * inactive_nodes;
        if (static_cast<int>(graph.nodes.size()) > config_.max_nodes) {
            complexity_penalty_factor += 0.25 * (static_cast<int>(graph.nodes.size()) - config_.max_nodes);
        }

        // E8: under robust loss or sample weights, robust objectives compress outliers
        // so weak extra basis nodes can look cheap. Amplify parsimony so structure
        // must pay a larger MSE improvement (~2.1% per active unit) to survive.
        const bool robust_or_weighted =
            (config_.loss_mode != LossMode::Mse) || has_y_weights_;
        if (robust_or_weighted) {
            complexity_penalty_factor *= 1.75;
        }

        // Relax penalty if we have discovered an exact physical law
        if (mse < 1e-6) {
            complexity_penalty_factor *= 1e-4;
        }

        // Apply multiplicative complexity penalty to guarantee scale invariance
        graph.fitness = mse * (1.0 + complexity_penalty_factor) + config_.round_penalty_weight * penalty / std::max(1.0, static_cast<double>(graph.nodes.size()));

        // P8: hard anti-trig-bloat ban (same predicates as soft penalty above).
        for (const auto& node : graph.nodes) {
            if (is_low_omega_periodic(node)) {
                graph.fitness += 100.0;
            }
            if (is_nested_periodic(graph, node)) {
                graph.fitness += 100.0;
            }
        }

        // P7: Dimensional analysis penalty (only active when input_units provided).
        // M-147: the penalty is absolute (squared exponent mismatches added to
        // MSE), so its bite is target-scale dependent — dominant on tiny-MSE
        // targets, negligible on huge ones. Scale explicitly via
        // dim_penalty_weight; a scale-normalized objective is deferred.
        if (!config_.input_units.empty()) {
            graph.fitness += config_.dim_penalty_weight * dimensional_penalty(graph);
        }

        graph.fitness_valid = true;  // E6
        return graph.fitness;
    }
    
    IndividualGraph mutate_lamarckian(IndividualGraph parent, double structural_rate) {
        IndividualGraph child = parent;
        child.fitness_valid = false;  // E6: structure/params may change
        // §3.420: a mutated child is a NEW individual — inherited AFPO/NSGA-II
        // state (age, rank, crowding) describes the parent topology, not the
        // child. Random immigrants already start at age 0; mutated children
        // must too (NSGA-II recomputes ranks, but diagnostics/exports and
        // non-NSGA-II age paths would otherwise read parent values).
        child.age = 0;
        child.pareto_rank = 0;
        child.crowding_distance = 0.0;
        
        std::uniform_real_distribution<double> runif(0.0, 1.0);
        std::normal_distribution<double> rnorm(0.0, 0.5); 
        
        int n_inputs = static_cast<int>(X_.size());
        
        for (int i = 0; i < child.nodes.size(); ++i) {
            auto& node = child.nodes[i];
            
            if (runif(rng_) < structural_rate) {
                // Structural mutation - change node type or connections
                // §3.226/§3.227: a type change must not inherit stale
                // per-type fields (child pointers, ops, params). Eval/hash
                // read only live-op fields today, but exports and future
                // readers must not see garbage from the previous type.
                // normalize_node_fields keeps exactly the new type's fields.
                if (i == 0 || runif(rng_) < 0.2) {
                    // §3.228: a type-category change must not inherit the old
                    // basis weight. The previous output weight described a
                    // different operator/leaf; keeping it silently reinterprets
                    // a fresh constant/input as an evolved coefficient and can
                    // spike collinearity for the ridge solve. Restart at 0 —
                    // the post-mutation solve re-scores and re-fits weights.
                    const NodeType old_type_leaf = node.type;
                    if (runif(rng_) < 0.5 && n_inputs > 0) {
                        node.type = NodeType::Input;
                        std::uniform_int_distribution<int> feat_dist(0, n_inputs - 1);
                        node.feature_idx = feat_dist(rng_);
                    } else {
                        node.type = NodeType::Constant;
                        node.value += rnorm(rng_); 
                    }
                    normalize_node_fields(node);
                    if (node.type != old_type_leaf &&
                        i < static_cast<int>(child.output_weights.size())) {
                        child.output_weights[static_cast<size_t>(i)] = 0.0;
                    }
                } else {
                    // M-246: node 1 was forced Unary by `i < 2`, limiting
                    // structural diversity. A Binary with both children at 0
                    // is bottom-up valid, so let i==1 sample both types —
                    // child_dist(0, 0) deterministically yields (0, 0).
                    if (runif(rng_) < 0.6) {
                        const NodeType old_type_unary = node.type;
                        std::uniform_int_distribution<int> child_dist(0, i - 1);
                        const int new_child = child_dist(rng_);
                        UnaryOp chosen = UnaryOp::Periodic;
                        if (!sample_unary_op_for_child(child, new_child, chosen)) {
                            // §3.287: no allowed wrap-safe unary op. Leave the
                            // node untouched rather than emit a forbidden
                            // nesting or a disallowed operator.
                        } else {
                            node.type = NodeType::Unary;
                            node.left_child = new_child;
                            node.unary_op = chosen;
                            normalize_node_fields(node);
                            if (node.type != old_type_unary &&
                                i < static_cast<int>(child.output_weights.size())) {
                                child.output_weights[static_cast<size_t>(i)] = 0.0;
                            }
                            if (node.unary_op == UnaryOp::IntPow) {
                                const int intpow_candidates[] = {2, 3, 4, 5, 6};
                                std::uniform_int_distribution<int> ip_dist(0, 4);
                                node.p = static_cast<double>(intpow_candidates[ip_dist(rng_)]);
                            }
                        }
                    } else {
                        const NodeType old_type_binary = node.type;
                        node.type = NodeType::Binary;
                        node.binary_op = sample_binary_op();
                        if (node.binary_op == BinaryOp::Arithmetic) {
                            seed_arithmetic_gate(node);
                        }
                        std::uniform_int_distribution<int> child_dist(0, i - 1);
                        node.left_child = child_dist(rng_);
                        node.right_child = child_dist(rng_);
                        normalize_node_fields(node);
                        if (node.type != old_type_binary &&
                            i < static_cast<int>(child.output_weights.size())) {
                            child.output_weights[static_cast<size_t>(i)] = 0.0;
                        }
                    }
                }
            } else {
                // Continuous Parameter Mutation
                // M-247: mutate only LIVE parameters. The old code added
                // noise to p/omega/phi on every node type (Input/Constant/
                // Binary carry those fields dead), churning junk that
                // compaction must later normalize. Type-guarded blocks below
                // (Arithmetic/Aggregation/Constant) are unchanged.
                if (node.type == NodeType::Unary && runif(rng_) < 0.3) {
                    node.p += rnorm(rng_);
                    node.omega += rnorm(rng_);
                    node.phi += rnorm(rng_);
                    // amplitude is fixed at 1.0 - SVD handles scaling
                    // H-03: clamp p/omega/phi (Exp tighter) after parametric mutation.
                    clamp_unary_inner_params(node);
                    if (node.unary_op == UnaryOp::IntPow) {
                        node.p = static_cast<double>(std::clamp(static_cast<int>(std::round(node.p)), 2, 6));
                    }
                }
                if (node.type == NodeType::Constant && runif(rng_) < 0.3) {
                    node.value += rnorm(rng_);
                }
                // M-247 (cont.): keep the legacy 0.3 rate per live group —
                // separate draws replace the old shared draw (which also
                // paid 3 dead rnorms here). Streams shift vs older builds;
                // same-seed replay holds going forward.
                if (node.type == NodeType::Binary && node.binary_op == BinaryOp::Arithmetic &&
                    runif(rng_) < 0.3) {
                    node.beta = std::clamp(node.beta + rnorm(rng_) * 0.15, 0.5, 2.5);
                    node.gamma = std::clamp(node.gamma + rnorm(rng_) * 0.15, -1.5, 1.5);
                }
                if (node.type == NodeType::Binary && node.binary_op == BinaryOp::Aggregation &&
                    runif(rng_) < 0.3) {
                    node.tau = std::clamp(node.tau + rnorm(rng_) * 0.1, 0.1, 10.0);
                }
            }
        }
        
        return child;
    }

    // -- Macro-Mutations ----------------------------------------------------
    // Structural mutations that preserve building blocks:
    //   - Wrap:     f(x) -> sin(f(x)) or exp(f(x)) or |f(x)|^p
    //   - Multiply: f(x), g(x) -> f(x) * g(x)
    //   - Nest:     f(x), g(x) -> f(g(x))
    // M-298: deterministic fallback prefers an active (|w| above the eval
    // gate) node over blind (left+1)%n, which could graft an irrelevant
    // subtree. Falls back to legacy when nothing active qualifies.
    static int next_active_fallback(const IndividualGraph& graph, int left) {
        int n = static_cast<int>(graph.nodes.size());
        if (n <= 0) return 0;
        int w_count = static_cast<int>(graph.output_weights.size());
        for (int k = 1; k < n; ++k) {
            int cand = (left + k) % n;
            if (cand == left) continue;
            if (cand < w_count &&
                std::abs(graph.output_weights[static_cast<size_t>(cand)]) >
                    kOutputWeightActive)
                return cand;
        }
        return (left + 1) % n;
    }

    IndividualGraph macro_mutate(const IndividualGraph& parent) {
        IndividualGraph child = parent;
        child.fitness_valid = false;  // E6
        // §3.424: same new-individual reset as mutate_lamarckian — the
        // restart path (inject_restarts) builds on macro children, and the
        // random-immigrant branch already sets age=0 explicitly.
        child.age = 0;
        child.pareto_rank = 0;
        child.crowding_distance = 0.0;
        std::uniform_real_distribution<double> runif(0.0, 1.0);
        
        int n = static_cast<int>(child.nodes.size());
        if (n < 2) return mutate_lamarckian(child, 0.3); // Too small for macro
        if (n >= config_.max_nodes) {
            return mutate_lamarckian(child, 0.15);
        }

        // Mode thresholds from [wrap, multiply, divide, nest] weights (default historical).
        double w_wrap = 0.4, w_mul = 0.2, w_div = 0.2, w_nest = 0.2;
        if (config_.macro_mode_weights.size() >= 4) {
            w_wrap = std::max(0.0, config_.macro_mode_weights[0]);
            w_mul = std::max(0.0, config_.macro_mode_weights[1]);
            w_div = std::max(0.0, config_.macro_mode_weights[2]);
            w_nest = std::max(0.0, config_.macro_mode_weights[3]);
            double wsum = w_wrap + w_mul + w_div + w_nest;
            if (wsum > 1e-12) {
                w_wrap /= wsum; w_mul /= wsum; w_div /= wsum; w_nest /= wsum;
            } else {
                w_wrap = 0.4; w_mul = 0.2; w_div = 0.2; w_nest = 0.2;
            }
        }
        // E8: nest creates f(g(x)) compositions that bloat under noise; down-weight
        // nest when robust/weighted search can absorb weak structure into fitness.
        if ((config_.loss_mode != LossMode::Mse) || has_y_weights_) {
            w_nest *= 0.35;
            double wsum = w_wrap + w_mul + w_div + w_nest;
            if (wsum > 1e-12) {
                w_wrap /= wsum; w_mul /= wsum; w_div /= wsum; w_nest /= wsum;
            }
        }
        const double t_wrap = w_wrap;
        const double t_mul = t_wrap + w_mul;
        const double t_div = t_mul + w_div;
        
        double roll = runif(rng_);
        
        if (roll < t_wrap) {
            // -- Wrap Mutation --
            // Prefer active building blocks, falling back to random nodes.
            int target = sample_active_node(child, 1, n - 1);
            
            // Create new unary node that takes 'target' as input
            OpNode wrap_node;
            wrap_node.type = NodeType::Unary;
            wrap_node.left_child = target;
            UnaryOp wrap_op = UnaryOp::Periodic;
            if (!sample_unary_op_for_child(child, target, wrap_op)) {
                // §3.287: no allowed wrap-safe op — fall back to a plain
                // structural mutation instead of forcing an illegal wrap.
                return mutate_lamarckian(child, 0.3);
            }
            wrap_node.unary_op = wrap_op;
            wrap_node.p = 1.0;
            wrap_node.omega = 1.0;
            wrap_node.phi = 0.0;
            wrap_node.amplitude = 1.0;
            
            // If wrapping with Power, use interesting exponents honoring
            // the configured domain (§3.327: bounded fallback, not 1.0).
            if (wrap_node.unary_op == UnaryOp::Power) {
                wrap_node.p = sample_power_exponent();
            }
            if (wrap_node.unary_op == UnaryOp::IntPow) {
                const int intpow_candidates[] = {2, 3, 4, 5, 6};
                std::uniform_int_distribution<int> ip_dist(0, 4);
                wrap_node.p = static_cast<double>(intpow_candidates[ip_dist(rng_)]);
            }
            // If wrapping with Periodic, seed useful frequencies
            if (wrap_node.unary_op == UnaryOp::Periodic) {
                double freqs[] = {1.0, 2.0, 3.0, 0.5};
                std::uniform_int_distribution<int> freq_dist(0, 3);
                wrap_node.omega = freqs[freq_dist(rng_)];
            }
            
            child.nodes.push_back(wrap_node);
            child.output_weights.push_back(0.5); // Small initial weight
            // §3.231: additive wrap semantics are INTENTIONAL. The original
            // target stays active, so the model becomes target + 0.5*f(target)
            // and the ridge refit rebalances both columns. This preserves the
            // existing basis (no destructive replacement); complexity cost is
            // paid through the active-complexity penalty at scoring.
            
        } else if (roll < t_mul) {
            // -- Multiply Mutation --
            // Recombine active modules into a product candidate.
            int left = sample_active_node(child, 0, n - 1);
            int right = sample_active_node(child, 0, n - 1);
            int attempts = 0;
            while (right == left && n > 1 && attempts++ < 8) {
                right = sample_active_node(child, 0, n - 1);
            }
            if (right == left && n > 1) {
                // M-298: next active node, not blind (left+1)%n.
                right = next_active_fallback(child, left);
            }
            
            OpNode mul_node;
            mul_node.type = NodeType::Binary;
            mul_node.binary_op = BinaryOp::Arithmetic;
            // §3.302: construct multiply node directly without dead gate RNG draw
            mul_node.beta = 2.0;  // 2.0 = multiply mode
            mul_node.gamma = 1.0;
            mul_node.tau = 1.0;
            mul_node.left_child = left;
            mul_node.right_child = right;
            
            // §3.414: computed BEFORE the push — afterwards the new active
            // root reaches both operands trivially and everything is "shared".
            const bool shared_left =
                is_shared_basis(child.nodes, child.output_weights, left);
            const bool shared_right =
                is_shared_basis(child.nodes, child.output_weights, right);
            child.nodes.push_back(mul_node);
            child.output_weights.push_back(1.0);

            // P3: Zero out children's additive contribution — but only when
            // the child is exclusive to the new product (§3.414). A child
            // that also feeds another active root keeps an independent
            // contribution; dropping it would remove basis the solver uses.
            // Shared-basis flags were computed on the pre-push graph (the
            // new node itself always reaches both operands by construction).
            if (!shared_left &&
                left < static_cast<int>(child.output_weights.size())) {
                child.output_weights[left] = 0.0;
            }
            if (!shared_right &&
                right < static_cast<int>(child.output_weights.size())) {
                child.output_weights[right] = 0.0;
            }
            // §3.230: descendants consumed by the product must not also stay
            // active as separate additive terms.
            zero_composed_descendant_weights(
                child.nodes, child.output_weights, left, right,
                static_cast<int>(child.nodes.size()) - 1);
            
        } else if (roll < t_div) {
            // -- Divide / Rational Mutation --
            // Prefer useful numerator/denominator modules (Analytic Quotient).
            int left = sample_active_node(child, 0, n - 1);
            int right = sample_active_node(child, 0, n - 1);
            int attempts = 0;
            while (right == left && n > 1 && attempts++ < 8) {
                right = sample_active_node(child, 0, n - 1);
            }
            if (right == left && n > 1) {
                // M-298: next active node, not blind (left+1)%n.
                right = next_active_fallback(child, left);
            }
            
            OpNode div_node;
            div_node.type = NodeType::Binary;
            // §3.301: divide macro mode restricts to Arithmetic (with div-like gate)
            // or BinaryOp::Division rather than sampling unrelated Aggregation.
            div_node.binary_op = BinaryOp::Division;
            div_node.beta = 2.0;
            div_node.gamma = -1.0;
            div_node.tau = 1.0;
            div_node.left_child = left;
            div_node.right_child = right;
            
            // §3.414: same shared-basis guard as multiply (pre-push graph).
            const bool div_shared_left =
                is_shared_basis(child.nodes, child.output_weights, left);
            const bool div_shared_right =
                is_shared_basis(child.nodes, child.output_weights, right);
            child.nodes.push_back(div_node);
            child.output_weights.push_back(1.0);
            
            if (!div_shared_left &&
                left < static_cast<int>(child.output_weights.size())) {
                child.output_weights[left] = 0.0;
            }
            if (!div_shared_right &&
                right < static_cast<int>(child.output_weights.size())) {
                child.output_weights[right] = 0.0;
            }
            // §3.230: same descendant cleanup as the multiply macro.
            zero_composed_descendant_weights(
                child.nodes, child.output_weights, left, right,
                static_cast<int>(child.nodes.size()) - 1);
            
        } else {
            // -- Nest Mutation --
            // Pick a unary node f and change its input to another node g
            // Creating f(g(x)) from f(old_input) and g(x)
            (void)w_nest;
            std::vector<int> unary_indices;
            for (int i = 0; i < n; ++i) {
                if (child.nodes[i].type == NodeType::Unary) {
                    unary_indices.push_back(i);
                }
            }
            
            if (unary_indices.empty()) {
                // §3.229: no unary nodes — fall back without recursion.
                // Recursive macro_mutate() retry redrew the mode and could
                // pick nest again (unbounded stack, geometrically decaying).
                return mutate_lamarckian(child, 0.3);
            }
            
            int f_idx = sample_active_from_candidates(child, unary_indices);
            
            // Pick an active lower-index module as the new input.
            int g_idx = sample_active_node(child, 0, f_idx > 0 ? f_idx - 1 : 0);
            
            // Rewire: f's input becomes g (creating f(g(x)) composition)
            child.nodes[f_idx].left_child = g_idx;
        }
        
        // §3.417/M-252: the old code returned the UNMUTATED parent with its
        // original fitness-valid state — callers could not distinguish
        // "mutation produced a parent clone" from a real no-op, and
        // duplicates re-entered the pool. Fall back to an in-place
        // Lamarckian step on the parent instead: size never grows there,
        // the child is genuinely mutated, and fitness flows through the
        // normal invalidate → re-score path (same fallback as the entry
        // guard for n >= max_nodes above).
        if (static_cast<int>(child.nodes.size()) > config_.max_nodes) {
            return mutate_lamarckian(parent, 0.15);
        }
        return child;
    }
    
    // -- Subtree Crossover --------------------------------------------------
    // Swaps a contiguous subtree between two parents to produce one child.
    // A "subtree" here is all nodes reachable from a selected crossover point.
    // Bottom-up topology + required-children validation shared by
    // crossover grafting (§3.235) and cleanup (§3.238/§3.239). Rejects
    // forward references and operator nodes with missing children instead
    // of silently repairing them.
    static bool is_valid_topology(const IndividualGraph& g) {
        int total = static_cast<int>(g.nodes.size());
        for (int i = 0; i < total; ++i) {
            const auto& n = g.nodes[i];
            if (n.type == NodeType::Unary || n.type == NodeType::Binary) {
                if (n.left_child < 0 || n.left_child >= i) return false;
            }
            if (n.type == NodeType::Binary) {
                if (n.right_child < 0 || n.right_child >= i) return false;
            }
        }
        return true;
    }

    IndividualGraph crossover(const IndividualGraph& parent_a, const IndividualGraph& parent_b) {
        ++crossover_attempts_;
        last_crossover_valid_ = false;
        IndividualGraph child = parent_a; // Start from parent A

        // §3.232: failure returns below must never look like an evaluated
        // offspring. Invalidate fitness so a parent-A clone always flows
        // through mutation + re-evaluation (callers already do), and success
        // diagnostics stop undercounting real genetic contributions.
        // M-251: count failures by reason (size vs topology/graft) instead
        // of a single attempts counter.
        auto crossover_fail = [&](bool size_reason) -> IndividualGraph {
            if (size_reason) ++crossover_failures_size_;
            else ++crossover_failures_topology_;
            IndividualGraph c = parent_a;
            c.fitness = 1e9;
            c.raw_mse = 1e9;
            c.weighted_mse = 1e9;
            c.fitness_valid = false;
            return c;
        };

        if (parent_a.nodes.size() < 3 || parent_b.nodes.size() < 3) {
            return crossover_fail(true); // Too small for meaningful crossover
        }

        // Prefer active crossover points so recombination exchanges useful modules.
        int xo_a = sample_active_node(parent_a, 1, static_cast<int>(parent_a.nodes.size()) - 1);
        int xo_b = sample_active_node(parent_b, 1, static_cast<int>(parent_b.nodes.size()) - 1);

        // Collect the subtree rooted at xo_b in parent B
        // (all nodes whose index >= xo_b that are reachable from xo_b)
        std::vector<int> subtree_b = collect_subtree(parent_b, xo_b);
        if (subtree_b.empty()) {
            return crossover_fail(false); // Degenerate, just return parent A
        }

        // Collect subtree rooted at xo_a in parent A (to remove)
        std::vector<int> subtree_a = collect_subtree(parent_a, xo_a);

        // Strategy: replace node at xo_a with the donated subtree from B.
        // To keep things simple and avoid complex re-indexing, we do a
        // "graft" approach: copy the subtree_b nodes into the child,
        // adjusting child pointers by offset.

        // Remove subtree_a nodes from child (replace with donated subtree_b)
        // Build new node list: [nodes before xo_a] + [donated subtree] + [nodes after subtree_a]
        std::vector<OpNode> new_nodes;
        new_nodes.reserve(child.nodes.size());

        // 1. Copy nodes before the crossover point
        for (int i = 0; i < xo_a; ++i) {
            new_nodes.push_back(child.nodes[i]);
        }

        // 2. Insert donated subtree from parent B, adjusting child pointers
        int offset = xo_a - xo_b; // Index shift: donated node i maps to i + offset
        for (int idx : subtree_b) {
            OpNode donated = parent_b.nodes[idx];
            // Adjust child pointers by the offset
            if (donated.left_child >= 0) {
                int new_left = donated.left_child + offset;
                if (new_left < 0 || new_left >= static_cast<int>(xo_a + subtree_b.size())) {
                    return crossover_fail(false);
                }
                donated.left_child = new_left;
            }
            if (donated.right_child >= 0) {
                int new_right = donated.right_child + offset;
                if (new_right < 0 || new_right >= static_cast<int>(xo_a + subtree_b.size())) {
                    return crossover_fail(false);
                }
                donated.right_child = new_right;
            }
            new_nodes.push_back(donated);
        }

        // 3. Copy remaining nodes from parent A after the subtree_a region
        int end_of_subtree_a = subtree_a.empty() ? xo_a + 1 : subtree_a.back() + 1;
        int size_diff = static_cast<int>(subtree_b.size()) - (end_of_subtree_a - xo_a);
        for (int i = end_of_subtree_a; i < static_cast<int>(parent_a.nodes.size()); ++i) {
            OpNode n = parent_a.nodes[i];
            // Adjust child pointers for the size change.
            // §3.234: children pointing into the REMOVED range
            // [xo_a, end_of_subtree_a) no longer exist — rewire to the
            // donated root (index xo_a) instead of merely shifting, which
            // could land inside the unrelated donated subtree.
            if (n.left_child >= xo_a) {
                if (n.left_child < end_of_subtree_a) {
                    n.left_child = xo_a;
                } else {
                    int shifted = n.left_child + size_diff;
                    if (shifted < 0) return crossover_fail(false);
                    n.left_child = shifted;
                }
            }
            if (n.right_child >= xo_a) {
                if (n.right_child < end_of_subtree_a) {
                    n.right_child = xo_a;
                } else {
                    int shifted = n.right_child + size_diff;
                    if (shifted < 0) return crossover_fail(false);
                    n.right_child = shifted;
                }
            }
            new_nodes.push_back(n);
        }

        // Safety: cap graph size to prevent bloat
        if (new_nodes.size() > static_cast<size_t>(config_.max_nodes)) {
            return crossover_fail(true);
        }

        // Reject offspring that violate DAG invariants; do not silently repair.
        {
            IndividualGraph probe;
            probe.nodes = new_nodes;
            if (!is_valid_topology(probe)) return crossover_fail(false);
        }

        child.nodes = std::move(new_nodes);

        // §3.233: remap retained parent-A weights to their shifted indices.
        // The old resize kept stale index alignment (suffix weights followed
        // removed nodes; the tail got random weights). Donated region
        // inherits parent-B weights.
        {
            std::vector<double> remapped(child.nodes.size(), 0.0);
            int na = static_cast<int>(parent_a.output_weights.size());
            int nb = static_cast<int>(parent_b.output_weights.size());
            for (int i = 0; i < xo_a && i < na; ++i) {
                remapped[static_cast<size_t>(i)] =
                    parent_a.output_weights[static_cast<size_t>(i)];
            }
            for (size_t k = 0; k < subtree_b.size(); ++k) {
                int bidx = subtree_b[k];
                double w = 0.0;
                if (bidx >= 0 && bidx < nb) {
                    w = parent_b.output_weights[static_cast<size_t>(bidx)];
                }
                remapped[static_cast<size_t>(xo_a) + k] = w;
            }
            for (int i = end_of_subtree_a; i < static_cast<int>(parent_a.nodes.size()); ++i) {
                int ni = i + size_diff;
                if (ni >= 0 && ni < static_cast<int>(remapped.size()) && i < na) {
                    remapped[static_cast<size_t>(ni)] =
                        parent_a.output_weights[static_cast<size_t>(i)];
                }
            }
            child.output_weights = std::move(remapped);
        }

        // §3.235: a donation no suffix node references and whose root output
        // weight is inactive is dead code, not recombination. Fail the graft
        // (retry may produce a live one) instead of bloating the child.
        {
            bool referenced = false;
            int new_total = static_cast<int>(child.nodes.size());
            int donated_end = xo_a + static_cast<int>(subtree_b.size());
            for (int i = donated_end; i < new_total; ++i) {
                const auto& n = child.nodes[static_cast<size_t>(i)];
                if (n.left_child == xo_a || n.right_child == xo_a) {
                    referenced = true;
                    break;
                }
            }
            bool root_active =
                xo_a < static_cast<int>(child.output_weights.size()) &&
                std::abs(child.output_weights[static_cast<size_t>(xo_a)]) > 1e-8;
            if (!referenced && !root_active) return crossover_fail(false);
        }

        child.fitness = 1e9; // Mark for re-evaluation
        child.raw_mse = 1e9;
        child.weighted_mse = 1e9;
        child.fitness_valid = false;  // E6
        last_crossover_valid_ = true;
        ++crossover_successes_;
        return child;
    }

    IndividualGraph crossover_with_retry(const IndividualGraph& parent_a,
                                         const IndividualGraph& parent_b,
                                         int max_attempts = 3) {
        IndividualGraph child = parent_a;
        int attempts = std::max(1, max_attempts);
        for (int i = 0; i < attempts; ++i) {
            child = crossover(parent_a, parent_b);
            if (last_crossover_valid_) {
                return child;
            }
        }
        return child;
    }

    // Collect all node indices reachable from `root` via child pointers (DFS)
    std::vector<int> collect_subtree(const IndividualGraph& graph, int root) {
        std::vector<int> result;
        if (root < 0 || root >= static_cast<int>(graph.nodes.size())) return result;

        std::vector<bool> visited(graph.nodes.size(), false);
        std::vector<int> stack = {root};

        while (!stack.empty()) {
            int idx = stack.back();
            stack.pop_back();
            if (idx < 0 || idx >= static_cast<int>(graph.nodes.size()) || visited[idx]) continue;
            visited[idx] = true;
            result.push_back(idx);

            const auto& n = graph.nodes[idx];
            // Children are at lower indices (DAG invariant), but we collect them anyway
            if (n.type == NodeType::Unary || n.type == NodeType::Binary) {
                if (n.left_child >= 0 && n.left_child < static_cast<int>(graph.nodes.size())) {
                    stack.push_back(n.left_child);
                }
            }
            if (n.type == NodeType::Binary) {
                if (n.right_child >= 0 && n.right_child < static_cast<int>(graph.nodes.size())) {
                    stack.push_back(n.right_child);
                }
            }
        }

        std::sort(result.begin(), result.end());
        return result;
    }

    std::vector<double> compute_activity_scores(const IndividualGraph& graph) {
        int n = static_cast<int>(graph.nodes.size());
        std::vector<double> scores(n, 1e-3);
        int w_count = static_cast<int>(graph.output_weights.size());

        for (int i = 0; i < n; ++i) {
            if (i < w_count) {
                scores[i] += std::abs(graph.output_weights[i]);
            }
        }

        // Active output terms make their dependencies valuable modules too.
        for (int root = 0; root < n && root < w_count; ++root) {
            double root_weight = std::abs(graph.output_weights[root]);
            if (root_weight < 1e-8) continue;

            std::vector<bool> visited(n, false);
            std::vector<std::pair<int, double>> stack;
            stack.emplace_back(root, root_weight * 0.5);

            while (!stack.empty()) {
                int idx = stack.back().first;
                double contribution = stack.back().second;
                stack.pop_back();
                if (idx < 0 || idx >= n || visited[idx] || contribution < 1e-6) continue;
                visited[idx] = true;
                scores[idx] += contribution;

                const auto& node = graph.nodes[idx];
                double child_contribution = contribution * 0.65;
                if ((node.type == NodeType::Unary || node.type == NodeType::Binary) &&
                    node.left_child >= 0 && node.left_child < idx) {
                    stack.emplace_back(node.left_child, child_contribution);
                }
                if (node.type == NodeType::Binary &&
                    node.right_child >= 0 && node.right_child < idx) {
                    stack.emplace_back(node.right_child, child_contribution);
                }
            }
        }

        for (int i = 0; i < n; ++i) {
            if (graph.nodes[i].type == NodeType::Constant) {
                scores[i] *= 0.25;
            }
            if (!std::isfinite(scores[i]) || scores[i] <= 0.0) {
                scores[i] = 1e-3;
            }
        }
        return scores;
    }

    // M-249: inclusive bounds [min_idx, max_idx]. Inverted/empty ranges
    // (lo > hi after clamping, or degenerate graphs) deterministically
    // return the clamped lower bound — never an out-of-range index and
    // never an RNG draw on an empty distribution (discrete_distribution
    // on an empty range is UB). All in-tree call sites pass valid ranges
    // (wrap n>=2, nest lo<=hi by construction); this is the loud contract
    // for future callers.
    int sample_active_node(const IndividualGraph& graph, int min_idx, int max_idx) {
        int n = static_cast<int>(graph.nodes.size());
        if (n == 0) return 0;
        min_idx = std::max(0, min_idx);
        max_idx = std::min(n - 1, max_idx);
        if (min_idx >= max_idx) return min_idx;

        auto scores = compute_activity_scores(graph);
        std::vector<double> weights;
        weights.reserve(max_idx - min_idx + 1);
        for (int i = min_idx; i <= max_idx; ++i) {
            double weight = scores[i];
            if (graph.nodes[i].type == NodeType::Input && min_idx > 0) {
                weight *= 0.2;
            }
            weights.push_back(std::max(1e-6, weight));
        }

        std::discrete_distribution<int> dist(weights.begin(), weights.end());
        return min_idx + dist(rng_);
    }

    int sample_active_from_candidates(const IndividualGraph& graph,
                                      const std::vector<int>& candidates) {
        if (candidates.empty()) return 0;
        if (candidates.size() == 1) return candidates.front();

        auto scores = compute_activity_scores(graph);
        std::vector<double> weights;
        weights.reserve(candidates.size());
        for (int idx : candidates) {
            double weight = (idx >= 0 && idx < static_cast<int>(scores.size())) ? scores[idx] : 1e-3;
            weights.push_back(std::max(1e-6, weight));
        }

        std::discrete_distribution<int> dist(weights.begin(), weights.end());
        return candidates[dist(rng_)];
    }
    
    // -- Ridge Regression solver for output weights ----------------------
    // Replaces bare SVD with (A^T W A + λI)^{-1} A^T W b to prevent
    // multicollinearity from producing massive cancelling coefficients.
    // When y_weights_ are set, W is diag(weights); otherwise W = I.
    // Phase 4 tighten: Huber / trimmed / student_t use a few IRLS iterations
    // so linear output coeffs are fit under the same robust objective as fitness.
    // Returns true if solve succeeded.
    // §3.359: a broken-off robust refit keeps the last good w (legacy) but
    // now reports it — irls_converged_out=false means the coefficients came
    // from the non-robust first iterate or an incomplete IRLS chain. Trailing
    // optional args: existing callers are untouched. pruned_out reports the
    // §3.360 prune count for the same reason.
    bool solve_output_weights(IndividualGraph& ind, const std::vector<Eigen::ArrayXd>& cache, bool* irls_converged_out = nullptr, int* pruned_out = nullptr) {
        int n_samples = static_cast<int>(y_.size());
        int num_features = static_cast<int>(ind.nodes.size());
        if (num_features == 0) {
            if (irls_converged_out) *irls_converged_out = false;
            if (pruned_out) *pruned_out = 0;
            return false;
        }
        
        // Build Design Matrix A: [nodes | 1 (bias)]
        Eigen::MatrixXd A(n_samples, num_features + 1);
        for (int i = 0; i < num_features; ++i) {
            if (cache[i].size() == n_samples && cache[i].isFinite().all()) {
                A.col(i) = cache[i].matrix();
            } else {
                A.col(i).setZero();
            }
        }
        A.col(num_features).setOnes();
        
        Eigen::VectorXd b = y_.matrix();
        Eigen::VectorXd w;

        // Base sample weights (Phase 3) or uniform.
        Eigen::ArrayXd base_w = Eigen::ArrayXd::Ones(n_samples);
        if (has_y_weights_ && y_weights_.size() == n_samples) {
            base_w = y_weights_;
        }

        const bool robust =
            config_.loss_mode == LossMode::Huber
            || config_.loss_mode == LossMode::TrimmedMse
            || config_.loss_mode == LossMode::StudentT;
        const int irls_iters = robust ? 4 : 1;
        const double lambda = 1e-4;

        // P-99 base pieces: constant across the IRLS chain (see ridge_solve).
        Eigen::MatrixXd G_base;
        Eigen::VectorXd rhs_base;
        bool base_ready = false;
        auto ensure_base = [&]() {
            if (base_ready) return;
            Eigen::MatrixXd WbA = base_w.matrix().asDiagonal() * A;
            G_base.noalias() = A.transpose() * WbA;
            rhs_base.noalias() = A.transpose() * (base_w * y_).matrix();
            base_ready = true;
        };
        auto build_direct = [&](const Eigen::ArrayXd& ww,
                                Eigen::MatrixXd& G,
                                Eigen::VectorXd& rhs) {
            Eigen::MatrixXd WA = ww.matrix().asDiagonal() * A;
            G.noalias() = A.transpose() * WA;
            rhs.noalias() = A.transpose() * (ww * y_).matrix();
        };
        auto ridge_from_gram = [&](Eigen::MatrixXd G,
                                   Eigen::VectorXd rhs,
                                   Eigen::VectorXd& w_out) -> bool {
            // §3.361: LDLT is valid here, not merely convenient. Sample
            // weights are validated non-negative at the FFI boundary and
            // wsum > 0 is checked by the caller, so with lambda = 1e-4 > 0 the
            // regularized normal matrix is positive-definite by construction;
            // w_out.allFinite() gates the rest.
            G.diagonal().array() += lambda;
            w_out = G.ldlt().solve(rhs);
            return w_out.allFinite();
        };

        // P-99: the IRLS chain changes only the robust reweighting `rw`
        // (caller weights are base_w .* rw / norm), so the base-weighted
        // Gramian A^T diag(base_w) A and cross product A^T (base_w .* y) are
        // built once and each iteration adds only the rows whose weight
        // actually moved. Huber/trimmed down-weight a small minority of rows —
        // precisely the case the old per-iteration full rebuild (O(n p^2))
        // paid for. When most rows move (student-t) the direct build is
        // cheaper, so the delta path is capped at half the rows. Both paths
        // solve the same normal equations; only summation order differs.
        auto ridge_solve = [&](const Eigen::ArrayXd& rw, double norm,
                              Eigen::VectorXd& w_out) -> bool {
            try {
                if (!(norm > 0.0) || !std::isfinite(norm)) return false;
                double wsum = (base_w * rw).sum();
                if (!(wsum > 0.0) || !std::isfinite(wsum)) return false;
                ensure_base();
                int n_delta = 0;
                for (int i = 0; i < n_samples; ++i) {
                    if (rw(i) != 1.0 && base_w(i) != 0.0) ++n_delta;
                }
                Eigen::MatrixXd G;
                Eigen::VectorXd rhs;
                if (n_delta * 2 > n_samples) {
                    build_direct(base_w * rw, G, rhs);
                } else {
                    G = G_base;
                    rhs = rhs_base;
                    for (int i = 0; i < n_samples; ++i) {
                        if (rw(i) == 1.0 || base_w(i) == 0.0) continue;
                        const double d = base_w(i) * (rw(i) - 1.0);
                        Eigen::VectorXd ai = A.row(i).transpose();
                        G.noalias() += d * ai * ai.transpose();
                        rhs.noalias() += (d * y_(i)) * ai;
                    }
                }
                G *= 1.0 / norm;
                rhs *= 1.0 / norm;
                return ridge_from_gram(std::move(G), std::move(rhs), w_out);
            } catch (...) {
                return false;
            }
        };

        auto pred_from_w = [&](const Eigen::VectorXd& coef) -> Eigen::ArrayXd {
            Eigen::ArrayXd pred = Eigen::ArrayXd::Constant(n_samples, coef(num_features));
            for (int f = 0; f < num_features; ++f) {
                pred += coef(f) * A.col(f).array();
            }
            return pred;
        };

        // §3.136: frozen robust scale. Re-estimating mad_scale from current
        // residuals every iteration changes the objective each pass (no
        // single Huber/Student-t loss decreases monotonically). Estimate once
        // from the initial residual; explicit huber_delta stays frozen as set.
        double frozen_scale = std::numeric_limits<double>::quiet_NaN();
        auto irls_weights = [&](const Eigen::ArrayXd& resid) -> Eigen::ArrayXd {
            Eigen::ArrayXd rw = Eigen::ArrayXd::Ones(n_samples);
            if (config_.loss_mode == LossMode::Huber) {
                double d = config_.huber_delta;
                if (!(d > 0.0) || !std::isfinite(d)) {
                    if (!std::isfinite(frozen_scale)) {
                        frozen_scale = mad_scale(resid);
                    }
                    d = frozen_scale;
                }
                d = std::max(d, 1e-12);
                for (int i = 0; i < n_samples; ++i) {
                    double a = std::abs(resid(i));
                    // Standard Huber IRLS: w = 1 if |r|<=d else d/|r|
                    rw(i) = (a <= d || a < 1e-15) ? 1.0 : (d / a);
                }
            } else if (config_.loss_mode == LossMode::TrimmedMse) {
                // §3.139: the trimmed IRLS surrogate now matches the fitness
                // objective exactly — the same by-mass (weighted) / by-count
                // (unweighted) keep rule, and a HARD zero weight on dropped
                // rows instead of the old 1e-6 soft weight. trim_fraction is
                // capped at 0.45, so at least 55% of the rows stay in the
                // solve; if the hard-trim system still fails, the IRLS loop
                // retries with the soft weights (counted, not silent).
                Eigen::ArrayXd sq = resid.square();
                double frac = std::clamp(config_.trim_fraction, 0.0, 0.45);
                std::vector<int> order(static_cast<size_t>(n_samples));
                for (int i = 0; i < n_samples; ++i) order[static_cast<size_t>(i)] = i;
                std::sort(order.begin(), order.end(),
                          [&](int a, int b) { return sq(a) > sq(b); });
                if (has_y_weights_ && y_weights_.size() == n_samples) {
                    double w_total = 0.0;
                    for (int i = 0; i < n_samples; ++i) {
                        double w = y_weights_(i);
                        if (std::isfinite(w) && w > 0.0) w_total += w;
                    }
                    if (w_total > 0.0) {
                        const double drop_mass = w_total * frac;
                        double removed = 0.0;
                        for (int k = 0; k < n_samples && removed < drop_mass; ++k) {
                            int i = order[static_cast<size_t>(k)];
                            double w = y_weights_(i);
                            if (!std::isfinite(w) || w <= 0.0) continue;
                            rw(i) = 0.0;
                            removed += w;
                            ++trimmed_hard_drops_;
                        }
                    }
                } else {
                    int keep = std::max(
                        1, static_cast<int>(std::llround(n_samples * (1.0 - frac))));
                    int drop = std::clamp(n_samples - keep, 0, n_samples - 1);
                    for (int k = 0; k < drop; ++k) {
                        rw(order[static_cast<size_t>(k)]) = 0.0;
                        ++trimmed_hard_drops_;
                    }
                }
            } else if (config_.loss_mode == LossMode::StudentT) {
                double s = config_.huber_delta;
                if (!(s > 0.0) || !std::isfinite(s)) {
                    if (!std::isfinite(frozen_scale)) {
                        frozen_scale = mad_scale(resid);
                    }
                    s = frozen_scale;
                }
                s = std::max(s, 1e-12);
                // IRLS for log(1+(r/s)^2): weight ∝ 1 / (1 + (r/s)^2)
                for (int i = 0; i < n_samples; ++i) {
                    double z = resid(i) / s;
                    rw(i) = 1.0 / (1.0 + z * z);
                }
            }
            return rw;
        };

        Eigen::ArrayXd cur_rw = Eigen::ArrayXd::Ones(n_samples);
        if (!ridge_solve(cur_rw, 1.0, w)) {
            if (irls_converged_out) *irls_converged_out = false;
            if (pruned_out) *pruned_out = 0;
            return false;
        }

        bool irls_ok = true;
        for (int it = 1; it < irls_iters; ++it) {
            Eigen::ArrayXd resid = pred_from_w(w) - y_;
            if (!resid.isFinite().all()) { irls_ok = false; break; }
            Eigen::ArrayXd rw = irls_weights(resid);
            // Renormalize mean ~1 for numerical stability with ridge scale.
            const double mean_w = (base_w * rw).mean();
            const double norm = (mean_w > 0.0 && std::isfinite(mean_w)) ? mean_w : 1.0;
            Eigen::VectorXd w_next;
            bool solved = ridge_solve(rw, norm, w_next);
            if (!solved && config_.loss_mode == LossMode::TrimmedMse) {
                // §3.139 fallback: hard trim left too few independent rows for
                // the ridge solve. Soften the dropped rows to the legacy 1e-6
                // surrogate and count it instead of aborting the IRLS chain.
                Eigen::ArrayXd soft = rw;
                for (int i = 0; i < n_samples; ++i) {
                    if (soft(i) == 0.0) soft(i) = 1e-6;
                }
                solved = ridge_solve(soft, norm, w_next);
                if (solved) ++trimmed_soft_fallbacks_;
            }
            if (!solved) { irls_ok = false; break; }
            // §3.137: stop when the IRLS fixed point settles instead of
            // always running the full fixed iteration budget.
            double w_change = (w_next - w).cwiseAbs().maxCoeff();
            w = w_next;
            if (std::isfinite(w_change) && w_change < 1e-10) break;
        }
        // §3.359: non-robust mode has no IRLS chain (vacuously converged).
        if (irls_converged_out) *irls_converged_out = (!robust || irls_ok);
        
        // Coefficient pruning: zero out weak weights.
        // §3.360: pruning is an explicit, counted step BEFORE fitness
        // evaluation by design — every caller re-scores after solve
        // (refine_constants, Adam phase 2, cleanup), so the accepted state
        // always reflects pruned coefficients. Small-but-high-leverage
        // columns can be cut; the count is reported via pruned_out instead
        // of silently vanishing.
        double max_w = 0.0;
        for (int i = 0; i < num_features; ++i) {
            if (std::isfinite(w(i))) {
                max_w = std::max(max_w, std::abs(w(i)));
            } else {
                w(i) = 0.0;
            }
        }

        int n_pruned = 0;
        for (int i = 0; i < num_features; ++i) {
            if (std::abs(w(i)) < config_.prune_threshold * max_w || std::abs(w(i)) < 1e-4) {
                ind.output_weights[i] = 0.0;
                ++n_pruned;
            } else {
                ind.output_weights[i] = w(i);
            }
        }
        if (pruned_out) *pruned_out = n_pruned;
        
        if (std::isfinite(w(num_features)) && std::abs(w(num_features)) >= 1e-4) {
            ind.output_bias = w(num_features);
        } else {
            ind.output_bias = 0.0;
        }
        // E6: output layer changed - cached fitness is stale until re-scored.
        ind.fitness_valid = false;
        return true;
    }
    
    // Fast analytical solver for linear weights (used during evolution)
    void refine_constants(IndividualGraph& ind) {
        // §3.354: island initialization/reproduction calls this on fresh OpenMP
        // workers before evaluate_fitness_with_penalty has seeded their TLS.
        // Bind the engine temperature up front so the direct evaluate_graph_cached
        // below (which feeds the output-weight solve) matches config, not the
        // process default left by another engine.
        ScopedArithmeticTemperature temp_guard(config_.arithmetic_temperature);
        int n_samples = static_cast<int>(y_.size());
        
        std::vector<Eigen::ArrayXd> cache;
        evaluate_graph_cached(ind, X_, n_samples, cache, gen_cache_);
        
        if (!ind.nodes.empty()) {
            solve_output_weights(ind, cache);
            evaluate_fitness_with_penalty(ind, X_, y_, n_samples);
            // NOTE: refine_inner_params is NOT called here - too expensive
            // for per-child use. It runs once on the best graph in cleanup_graph.
        }
    }
    
    // -- Finite-Difference Adam Optimizer for Inner Parameters ------------
    // Alternates between: (1) Adam steps on {p, omega, phi},
    // then (2) SVD refit of output weights. This ensures linear weights
    // stay in sync with the refined inner parameters.

    // S5-8: unaries that participate in any active output basis (including nested
    // ancestors), not only those with nonzero *output* weight.
    // Reachable nodes under active output weights (direct basis + nested).
    // Used for unary refine and for binary Arithmetic snap (H-05).
    std::vector<char> collect_active_reachable_mask(const IndividualGraph& ind) const {
        const int n = static_cast<int>(ind.nodes.size());
        std::vector<char> reachable(static_cast<size_t>(std::max(0, n)), 0);
        if (n <= 0) return reachable;
        std::vector<int> stack;
        stack.reserve(static_cast<size_t>(n));
        for (int i = 0; i < n && i < static_cast<int>(ind.output_weights.size()); ++i) {
            if (std::abs(ind.output_weights[static_cast<size_t>(i)]) > kOutputWeightActive) {
                stack.push_back(i);
            }
        }
        while (!stack.empty()) {
            int idx = stack.back();
            stack.pop_back();
            if (idx < 0 || idx >= n || reachable[static_cast<size_t>(idx)]) continue;
            reachable[static_cast<size_t>(idx)] = 1;
            const auto& node = ind.nodes[static_cast<size_t>(idx)];
            if ((node.type == NodeType::Unary || node.type == NodeType::Binary) && node.left_child >= 0) {
                stack.push_back(node.left_child);
            }
            if (node.type == NodeType::Binary && node.right_child >= 0) {
                stack.push_back(node.right_child);
            }
        }
        return reachable;
    }

    std::vector<int> collect_active_unary_indices(const IndividualGraph& ind) const {
        std::vector<int> out;
        if (ind.nodes.empty()) return out;
        const int n = static_cast<int>(ind.nodes.size());
        const std::vector<char> reachable = collect_active_reachable_mask(ind);
        for (int i = 0; i < n; ++i) {
            if (!reachable[static_cast<size_t>(i)]) continue;
            if (ind.nodes[static_cast<size_t>(i)].type == NodeType::Unary) {
                out.push_back(i);
            }
        }
        return out;
    }

    // §3.3: analytical LM Jacobian multiplies the local node derivative by
    // the direct output weight wi, omitting downstream nonlinear ancestors.
    // Detect whether any *other* reachable op node transitively consumes
    // node_idx; when true the chain term is missing and FD is required.
    bool has_nonlinear_downstream(const IndividualGraph& g, int node_idx,
                                  const std::vector<char>& reachable) const {
        const int n = static_cast<int>(g.nodes.size());
        if (node_idx < 0 || node_idx >= n) return false;
        for (int j = 0; j < n; ++j) {
            if (j == node_idx) continue;
            if (j < static_cast<int>(reachable.size()) && !reachable[static_cast<size_t>(j)]) continue;
            const auto& cand = g.nodes[static_cast<size_t>(j)];
            const bool is_op = (cand.type == NodeType::Unary || cand.type == NodeType::Binary);
            if (!is_op) continue;
            // DFS from candidate down through children seeking node_idx.
            std::vector<int> stack;
            stack.push_back(j);
            std::vector<char> seen(static_cast<size_t>(n), 0);
            while (!stack.empty()) {
                int cur = stack.back();
                stack.pop_back();
                if (cur == node_idx) return true;
                if (cur < 0 || cur >= n || seen[static_cast<size_t>(cur)]) continue;
                seen[static_cast<size_t>(cur)] = 1;
                const auto& nd = g.nodes[static_cast<size_t>(cur)];
                if (nd.type == NodeType::Unary && nd.left_child >= 0) {
                    if (nd.left_child == node_idx) return true;
                    stack.push_back(nd.left_child);
                } else if (nd.type == NodeType::Binary) {
                    if (nd.left_child == node_idx || nd.right_child == node_idx) return true;
                    if (nd.left_child >= 0) stack.push_back(nd.left_child);
                    if (nd.right_child >= 0) stack.push_back(nd.right_child);
                }
            }
        }
        return false;
    }

    void refine_inner_params_adam(IndividualGraph& ind) {
        if (ind.nodes.empty()) return;
        int n_samples = static_cast<int>(y_.size());
        
        // Collect unaries in active output subtrees (S5-8 nested refine).
        std::vector<int> active_unary = collect_active_unary_indices(ind);
        if (active_unary.empty()) return;
        // E6: about to mutate inner params - force re-score if interrupted/early-exit.
        ind.fitness_valid = false;

        // §3.365: score once before archiving — weighted_mse/raw_mse may be
        // stale or at the 1e9 fallback sentinel, and the final restore below
        // compares every later state against this first snapshot.
        evaluate_fitness_with_penalty(ind, X_, y_, n_samples);
        
        // Adam hyperparameters
        const double lr = 0.02;
        const double beta1 = 0.9, beta2 = 0.999, eps_adam = 1e-8;
        const double epsilon = 1e-4; // Finite difference step
        const int adam_steps_per_round = 25;  // P2: boosted from 10 for better constant discovery
        const int num_rounds = 3; // Alternate Adam -> SVD this many times

        // P-04: which of {p, omega, phi} actually enter the eval for each op.
        // p feeds only Power/IntPow; omega/phi feed only Periodic/Exp;
        // Log/Abs have no inner parameters at all. Probing inert slots cost
        // two full-graph evals per slot per step for pure finite-difference
        // noise (analytically zero gradient).
        static constexpr bool kParamLive[6][3] = {
            /*Periodic*/ {false, true,  true},
            /*Power*/    {true,  false, false},
            /*IntPow*/   {true,  false, false},
            /*Exp*/      {false, true,  true},
            /*Log*/      {false, false, false},
            /*Abs*/      {false, false, false},
        };
        auto slot_live = [&](const OpNode& node, int pi) -> bool {
            if (!config_.fd_skip_inert_params) return true;
            const int op = static_cast<int>(node.unary_op);
            return op >= 0 && op < 6 && kParamLive[op][pi];
        };

        int n_params = static_cast<int>(active_unary.size()) * 3; // {p, omega, phi} - NOT amplitude (redundant with SVD output_weight)
        std::vector<double> m(n_params, 0.0), v(n_params, 0.0);

        double best_mse = objective_mse(ind);
        IndividualGraph best_snapshot = ind; // Keep best seen
        int global_step = 0;

        for (int round = 0; round < num_rounds; ++round) {
            // -- Phase 1: Adam steps on inner params --
            for (int step = 0; step < adam_steps_per_round; ++step) {
                // P-04: one base cache + prediction per step; every FD probe
                // below recomputes only the perturbed subtree
                // (evaluate_graph_partial + value deltas onto base_pred)
                // instead of re-evaluating the whole graph twice per parameter.
                std::vector<Eigen::ArrayXd> base_cache;
                evaluate_graph(ind, X_, n_samples, base_cache);
                Eigen::ArrayXd base_pred = assemble_prediction(ind, base_cache, n_samples);

                std::vector<double> grads(n_params, 0.0);

                for (int ai = 0; ai < static_cast<int>(active_unary.size()); ++ai) {
                    int node_idx = active_unary[ai];
                    auto& node = ind.nodes[node_idx];
                    // Only optimize {p, omega, phi} - amplitude handled by SVD
                    double* params[3] = {&node.p, &node.omega, &node.phi};

                    for (int pi = 0; pi < 3; ++pi) {
                        fd_probes_total_ += 2;  // P-04: plus/minus probe pair
                        if (!slot_live(node, pi)) {
                            fd_probes_skipped_inert_ += 2;
                            continue;
                        }

                        double original = *params[pi];

                        *params[pi] = original + epsilon;
                        Eigen::ArrayXd pred_plus = evaluate_perturbed_pred(
                            ind, node_idx, base_cache, base_pred, n_samples);
                        double mse_plus = residual_mse(pred_plus, y_);

                        *params[pi] = original - epsilon;
                        Eigen::ArrayXd pred_minus = evaluate_perturbed_pred(
                            ind, node_idx, base_cache, base_pred, n_samples);
                        double mse_minus = residual_mse(pred_minus, y_);

                        *params[pi] = original;

                        double grad = (mse_plus - mse_minus) / (2.0 * epsilon);
                        if (!std::isfinite(grad)) grad = 0.0;
                        grads[ai * 3 + pi] = grad;
                    }
                }
                
                // Adam update
                for (int ai = 0; ai < static_cast<int>(active_unary.size()); ++ai) {
                    int node_idx = active_unary[ai];
                    auto& node = ind.nodes[node_idx];
                    double* params[3] = {&node.p, &node.omega, &node.phi};
                    
                    for (int pi = 0; pi < 3; ++pi) {
                        int idx = ai * 3 + pi;
                        double g = grads[idx];
                        
                        m[idx] = beta1 * m[idx] + (1.0 - beta1) * g;
                        v[idx] = beta2 * v[idx] + (1.0 - beta2) * g * g;
                        
                        double m_hat = m[idx] / (1.0 - std::pow(beta1, global_step + 1));
                        double v_hat = v[idx] / (1.0 - std::pow(beta2, global_step + 1));
                        
                        double update = lr * m_hat / (std::sqrt(v_hat) + eps_adam);
                        *params[pi] -= update;
                    }
                    
                    clamp_unary_inner_params(node);
                }
                global_step++;
            }
            
            // -- Phase 2: Ridge refit of output weights --
            // Inner params changed, so re-solve the linear layer analytically
            {
                std::vector<Eigen::ArrayXd> cache;
                evaluate_graph(ind, X_, n_samples, cache);
                if (!solve_output_weights(ind, cache)) {
                    // §3.366: a failed refit keeps prior coefficients, so the
                    // Adam-mutated inner params must still be re-scored —
                    // otherwise the best-tracking below compares stale fitness.
                    evaluate_fitness_with_penalty(ind, X_, y_, n_samples);
                    continue;
                }
            }
            
            // Evaluate and track best
            evaluate_fitness_with_penalty(ind, X_, y_, n_samples);
            if (objective_mse(ind) < best_mse) {
                best_mse = objective_mse(ind);
                best_snapshot = ind;
            }
            
            // Early exit if already excellent
            if (objective_mse(ind) < 1e-10) break;
        }
        
        // Restore best seen (in case later rounds degraded)
        if (objective_mse(best_snapshot) < objective_mse(ind)) {
            ind = best_snapshot;
        }
    }

    // -- Levenberg-Marquardt-style optimizer for inner nonlinear params --─
    // Optimizes unary {p, omega, phi} while analytically refitting output
    // weights for each trial point (variable projection style).
    bool refine_inner_params_lm(IndividualGraph& ind) {
        // §3.364: one frozen-weight quadratic map per iteration drives the
        // varpro projection, both Jacobian branches (analytical and FD
        // probes refit under the same frozen ridge — no pruning flips) and
        // the gradient; the weights are the acceptance objective's IRLS
        // weights at the base residual (sample weights × robust weight,
        // trimmed keep-set included). The ACCEPTANCE gate below still
        // compares only the exact configured objective (trial_mse <
        // base_mse, both from evaluate_residual with its robust/pruned
        // refit), so a step is never kept unless that objective improves.
        // In unweighted MSE mode every weight is 1 and the map reduces to
        // the previous raw-residual GN step exactly.
        if (ind.nodes.empty()) return false;
        const int n_samples = static_cast<int>(y_.size());
        if (n_samples <= 0) return false;

        std::vector<int> active_unary = collect_active_unary_indices(ind);
        if (active_unary.empty()) return false;

        const int n_params = static_cast<int>(active_unary.size()) * 3;
        if (n_params <= 0) return false;

        auto pack_params = [&](const IndividualGraph& g) {
            Eigen::VectorXd theta(n_params);
            for (int ai = 0; ai < static_cast<int>(active_unary.size()); ++ai) {
                const auto& node = g.nodes[active_unary[ai]];
                theta(ai * 3 + 0) = node.p;
                theta(ai * 3 + 1) = node.omega;
                theta(ai * 3 + 2) = node.phi;
            }
            return theta;
        };

        auto unpack_params = [&](IndividualGraph& g, const Eigen::VectorXd& theta) {
            for (int ai = 0; ai < static_cast<int>(active_unary.size()); ++ai) {
                auto& node = g.nodes[active_unary[ai]];
                node.p = theta(ai * 3 + 0);
                node.omega = theta(ai * 3 + 1);
                node.phi = theta(ai * 3 + 2);
                // H-03: clamp p/omega/phi (Exp gets tighter omega/phi bounds).
                clamp_unary_inner_params(node);
            }
        };

        auto evaluate_residual = [&](IndividualGraph& g, Eigen::VectorXd* residual_out = nullptr) {
            std::vector<Eigen::ArrayXd> cache;
            evaluate_graph(g, X_, n_samples, cache);
            if (!solve_output_weights(g, cache)) {
                return std::numeric_limits<double>::infinity();
            }

            Eigen::ArrayXd pred = Eigen::ArrayXd::Constant(n_samples, g.output_bias);
            for (size_t i = 0; i < g.output_weights.size() && i < cache.size(); ++i) {
                if (std::abs(g.output_weights[i]) > 1e-12) pred += g.output_weights[i] * cache[i];
            }

            Eigen::ArrayXd residual = pred - y_;
            double mse = residual_mse(pred, y_);
            if (!std::isfinite(mse)) return std::numeric_limits<double>::infinity();

            if (residual_out != nullptr) {
                *residual_out = residual.matrix();
            }
            return mse;
        };

        // §3.364: frozen per-iteration row weights (sqrt scale) shared by
        // the varpro projection, both Jacobian branches and the gradient.
        // Mirrors the acceptance objective's derivative weights at the base
        // residual: sample weights × robust IRLS weight (Huber min(1,d/|r|),
        // Student-t 1/(1+(r/s)^2), TrimmedMse the exact residual_mse
        // keep-set). Degenerate totals fall back to the unweighted map.
        auto frozen_sqrt_weights = [&](const Eigen::VectorXd& rvec) -> Eigen::VectorXd {
            const int n = n_samples;
            Eigen::VectorXd sw = Eigen::VectorXd::Ones(n);
            Eigen::ArrayXd base_w = Eigen::ArrayXd::Ones(n);
            if (has_y_weights_ && y_weights_.size() == n) base_w = y_weights_;
            Eigen::ArrayXd rw = Eigen::ArrayXd::Ones(n);
            const Eigen::ArrayXd resid = rvec.array();
            if (config_.loss_mode == LossMode::Huber) {
                double d = config_.huber_delta;
                if (!(d > 0.0) || !std::isfinite(d)) d = mad_scale(resid);
                d = std::max(d, 1e-12);
                for (int i = 0; i < n; ++i) {
                    double a = std::abs(resid(i));
                    rw(i) = (a <= d || a < 1e-15) ? 1.0 : (d / a);
                }
            } else if (config_.loss_mode == LossMode::TrimmedMse) {
                const Eigen::ArrayXd sq = resid.square();
                const double frac = std::clamp(config_.trim_fraction, 0.0, 0.45);
                std::vector<int> order(static_cast<size_t>(n));
                for (int i = 0; i < n; ++i) order[static_cast<size_t>(i)] = i;
                if (has_y_weights_ && y_weights_.size() == n) {
                    std::sort(order.begin(), order.end(),
                              [&](int a, int b) { return sq(a) < sq(b); });
                    double w_total = 0.0;
                    for (int i = 0; i < n; ++i) {
                        double w = y_weights_(i);
                        if (std::isfinite(w) && w > 0.0) w_total += w;
                    }
                    if (w_total > 0.0) {
                        // Mirror residual_mse's by-mass keep rule exactly.
                        const double keep_mass = w_total * (1.0 - frac);
                        double den = 0.0;
                        for (int k = 0; k < n; ++k) {
                            const int i = order[static_cast<size_t>(k)];
                            const double w = y_weights_(i);
                            if (!std::isfinite(w) || w <= 0.0) { rw(i) = 0.0; continue; }
                            if (den + w > keep_mass && den > 0.0) {
                                for (int kk = k; kk < n; ++kk)
                                    rw(order[static_cast<size_t>(kk)]) = 0.0;
                                break;
                            }
                            den += w;
                        }
                    }
                } else {
                    const int keep =
                        std::max(1, static_cast<int>(std::llround(n * (1.0 - frac))));
                    std::partial_sort(order.begin(), order.begin() + keep, order.end(),
                                      [&](int a, int b) { return sq(a) < sq(b); });
                    for (int k = keep; k < n; ++k) rw(order[static_cast<size_t>(k)]) = 0.0;
                }
            } else if (config_.loss_mode == LossMode::StudentT) {
                double s = config_.huber_delta;
                if (!(s > 0.0) || !std::isfinite(s)) s = mad_scale(resid);
                s = std::max(s, 1e-12);
                for (int i = 0; i < n; ++i) {
                    const double z = resid(i) / s;
                    rw(i) = 1.0 / (1.0 + z * z);
                }
            }
            const Eigen::ArrayXd w = base_w * rw;
            if (!(w.sum() > 0.0) || !w.isFinite().all()) {
                return sw;  // degenerate weights: legacy unweighted map
            }
            const Eigen::ArrayXd sqrt_arr = w.sqrt();
            return sqrt_arr.matrix();
        };

        Eigen::VectorXd theta = pack_params(ind);
        double lambda = config_.lm_lambda_init;
        IndividualGraph best_snapshot = ind;
        Eigen::VectorXd residual;
        double best_mse = evaluate_residual(best_snapshot, &residual);
        if (!std::isfinite(best_mse)) return false;

        bool improved_any = false;
        const double fd_eps = 1e-4;

        // P-100: reuse the LM setup across outer iterations that see the same
        // base state. Every rejected trial doubles lambda and previously
        // re-ran the whole setup (graph evaluation, ridge refit, A^T A, QR of
        // the projection system) even though best_snapshot had not changed.
        // The signature covers topology + inner parameters + output weights,
        // so a hit guarantees the design matrix, factors, residual and
        // objective are byte-for-byte the ones the last iteration used. A miss
        // (accepted step) rebuilds; only the perturbed subtree's columns
        // actually changed, but the factorization is not updatable in place.
        auto graph_state_signature = [](const IndividualGraph& g) -> uint64_t {
            uint64_t h = 1469598103934665603ULL;
            auto mix = [&h](uint64_t v) {
                h ^= v;
                h *= 1099511628211ULL;
            };
            auto mix_d = [&mix](double v) {
                uint64_t bits = 0;
                std::memcpy(&bits, &v, sizeof(bits));
                mix(bits);
            };
            mix(static_cast<uint64_t>(g.nodes.size()));
            for (const auto& nd : g.nodes) {
                mix(static_cast<uint64_t>(static_cast<int>(nd.type)));
                mix(static_cast<uint64_t>(static_cast<int>(nd.unary_op)));
                mix(static_cast<uint64_t>(static_cast<int>(nd.binary_op)));
                mix(static_cast<uint64_t>(static_cast<uint32_t>(nd.feature_idx)));
                mix(static_cast<uint64_t>(static_cast<uint32_t>(nd.left_child)));
                mix(static_cast<uint64_t>(static_cast<uint32_t>(nd.right_child)));
                mix_d(nd.value);
                mix_d(nd.p);
                mix_d(nd.omega);
                mix_d(nd.phi);
                mix_d(nd.amplitude);
                mix_d(nd.beta);
                mix_d(nd.gamma);
                mix_d(nd.tau);
            }
            mix(static_cast<uint64_t>(g.output_weights.size()));
            for (double w : g.output_weights) mix_d(w);
            mix_d(g.output_bias);
            return h;
        };

        struct LmBaseCache {
            bool valid = false;
            uint64_t sig = 0;
            std::vector<Eigen::ArrayXd> cache;
            Eigen::VectorXd base_w;
            Eigen::VectorXd residual;
            // §3.364: frozen sqrt row weights for this base state (shared by
            // the projection, Jacobians, FD refits and the gradient).
            Eigen::VectorXd sqrt_w;
            double base_mse = std::numeric_limits<double>::infinity();
            Eigen::MatrixXd A;
            Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr;
        } lm_cache;

        // P-108 / §3.407: only parameters with a non-zero Jacobian column need
        // a slot. Log/Abs carry no inner parameters, so all three of their
        // columns are identically zero, and a zero column decouples from the
        // rest under the ridge diagonal (H = J^T J + lambda I is block
        // diagonal there, so its delta entry is 0/lambda = 0). Dropping them
        // therefore leaves the accepted step unchanged while shrinking J from
        // n_samples x 3*n_unary to n_samples x n_live and the normal-equation
        // solve from (3*n_unary)^2 to n_live^2 — the old shape was quadratic in
        // nodes that cannot move.
        const int n_active_unary = static_cast<int>(active_unary.size());
        std::vector<int> live_theta;
        std::vector<int> theta_to_col(static_cast<std::size_t>(n_params), -1);
        for (int ai = 0; ai < n_active_unary; ++ai) {
            const int node_idx = active_unary[static_cast<std::size_t>(ai)];
            if (node_idx < 0 || node_idx >= static_cast<int>(ind.nodes.size())) continue;
            const auto op = ind.nodes[static_cast<std::size_t>(node_idx)].unary_op;
            if (op == UnaryOp::Log || op == UnaryOp::Abs) continue;
            for (int pi = 0; pi < 3; ++pi) {
                theta_to_col[static_cast<std::size_t>(ai * 3 + pi)] =
                    static_cast<int>(live_theta.size());
                live_theta.push_back(ai * 3 + pi);
            }
        }
        const int n_live = static_cast<int>(live_theta.size());
        if (n_live <= 0) return false;

        // §3.408: FD probes share one cache/residual workspace instead of
        // allocating a full node cache (and two residual vectors) per
        // perturbation — six times per inactive node per iteration. With a
        // topologically ordered graph only the perturbed node's subtree is
        // recomputed; every other column is copied from the cached base, which
        // an inner-parameter perturbation cannot change.
        std::vector<Eigen::ArrayXd> fd_cache;
        std::vector<int> fd_changed;
        Eigen::VectorXd fd_r_plus;
        Eigen::VectorXd fd_r_minus;
        // Partial re-evaluation requires children-before-parents ordering; the
        // same invariant cleanup_graph relies on.
        const bool fd_partial_ok = is_valid_topology(best_snapshot);

        for (int iter = 0; iter < config_.lm_max_iterations; ++iter) {
            IndividualGraph base_graph = best_snapshot;
            unpack_params(base_graph, theta);

            const uint64_t sig = graph_state_signature(best_snapshot);
            const bool cache_hit = lm_cache.valid
                && lm_cache.sig == sig
                && lm_cache.cache.size() == best_snapshot.nodes.size();
            if (!cache_hit) {
                std::vector<Eigen::ArrayXd> base_cache;
                evaluate_graph(base_graph, X_, n_samples, base_cache);

                Eigen::VectorXd r_true;
                double base_mse = evaluate_residual(base_graph, &r_true);
                if (!std::isfinite(base_mse)) {
                    lambda *= 10.0;
                    continue;
                }
                // §3.364: frozen-weight varpro map. Base weights, the
                // projection below and the GN gradient all use this one
                // weighting (see header comment); evaluate_residual above
                // remains authoritative for the acceptance objective.
                const Eigen::VectorXd sqrt_w = frozen_sqrt_weights(r_true);
                int n_features = static_cast<int>(base_cache.size());
                // Build A matrix for the VARPRO projection step.
                Eigen::MatrixXd A(n_samples, n_features + 1);
                for (int i = 0; i < n_features; ++i) A.col(i) = base_cache[i].matrix();
                A.col(n_features).setOnes();
                const Eigen::MatrixXd Aw = sqrt_w.asDiagonal() * A;
                const Eigen::VectorXd yw = sqrt_w.cwiseProduct(y_.matrix());
                Eigen::MatrixXd G_ridge = Aw.transpose() * Aw;
                G_ridge.diagonal().array() += 1e-4;
                Eigen::VectorXd base_w =
                    G_ridge.colPivHouseholderQr().solve(Aw.transpose() * yw);
                if (!base_w.allFinite()) {
                    lambda *= 10.0;
                    continue;
                }
                // Precompute the projection factorization:
                // v - Aw * (Aw^T Aw + lambda I)^{-1} Aw^T * v
                lm_cache.qr.compute(G_ridge);
                // Frozen-map residual: consistent with the coefficient map
                // both Jacobian branches differentiate.
                Eigen::VectorXd rho = Aw * base_w - yw;

                lm_cache.cache = std::move(base_cache);
                lm_cache.base_w = std::move(base_w);
                lm_cache.residual = std::move(rho);
                lm_cache.sqrt_w = sqrt_w;
                lm_cache.base_mse = base_mse;
                lm_cache.A = std::move(Aw);
                lm_cache.sig = sig;
                lm_cache.valid = true;
            }

            const std::vector<Eigen::ArrayXd>& base_cache = lm_cache.cache;
            const Eigen::VectorXd& base_w = lm_cache.base_w;
            const Eigen::VectorXd& r = lm_cache.residual;
            const Eigen::MatrixXd& A = lm_cache.A;
            auto& qr = lm_cache.qr;
            const double base_mse = lm_cache.base_mse;

            Eigen::MatrixXd J(n_samples, n_live);
            J.setZero();
            
            for (int ai = 0; ai < static_cast<int>(active_unary.size()); ++ai) {
                int node_idx = active_unary[ai];
                if (node_idx < 0 || node_idx >= static_cast<int>(base_graph.nodes.size())) continue;
                const auto& node = base_graph.nodes[static_cast<size_t>(node_idx)];
                // H-04: bounds-check left_child before indexing cache.
                const int n_nodes = static_cast<int>(base_graph.nodes.size());
                const int child_idx = node.left_child;
                const bool child_ok = (child_idx >= 0 && child_idx < n_nodes
                    && child_idx < static_cast<int>(base_cache.size())
                    && base_cache[static_cast<size_t>(child_idx)].size() == n_samples);
                double wi = (node_idx < base_w.size()) ? base_w(node_idx) : 0.0;
                // Nested unaries often have near-zero direct output weight; the
                // analytical path multiplies by wi and starves gradients. Fall
                // back to residual finite differences when |wi| is tiny (H-04).
                // §3.3: even with large |wi|, a downstream nonlinear ancestor
                // contributes a chain term the wi-only product omits, so nested
                // nodes must also take FD (exact up to FD error).
                constexpr double kDirectWeightEps = 1e-6;
                bool use_fd = !child_ok || !(std::abs(wi) > kDirectWeightEps)
                    || node_idx >= static_cast<int>(base_cache.size())
                    || base_cache[static_cast<size_t>(node_idx)].size() != n_samples;
                if (!use_fd) {
                    const std::vector<char> reach_mask =
                        collect_active_reachable_mask(base_graph);
                    if (has_nonlinear_downstream(base_graph, node_idx, reach_mask)) {
                        use_fd = true;
                    }
                }

                // P-04: Log/Abs have no inner parameters — all three Jacobian
                // columns are analytically zero. Skip entirely; count the six
                // FD residual evals avoided only when this node would have
                // taken the finite-difference fallback (the analytical branch
                // merely wasted zero-column Gramian work, not evals).
                // P-108/§3.407: Log/Abs contribute no live column at all, so
                // skip them whether or not the probe-skipping fast path is
                // configured. The counters keep their old meaning (probes
                // avoided) only when that path is enabled.
                if (node.unary_op == UnaryOp::Log || node.unary_op == UnaryOp::Abs) {
                    if (use_fd && config_.fd_skip_inert_params) {
                        fd_probes_total_ += 6;
                        fd_probes_skipped_inert_ += 6;
                    }
                    continue;
                }

                if (use_fd) {
                    auto& mut_node = base_graph.nodes[static_cast<size_t>(node_idx)];
                    // §3.408: the base columns are unchanged by perturbing this
                    // node's own inner params, so the probe can start from them
                    // and recompute only the affected subtree.
                    const bool partial_ok = fd_partial_ok
                        && lm_cache.cache.size() == base_graph.nodes.size();
                    auto probe_residual = [&](Eigen::VectorXd& out) {
                        if (partial_ok) {
                            evaluate_graph_partial(base_graph, node_idx,
                                                   lm_cache.cache, fd_cache, fd_changed);
                        } else {
                            evaluate_graph(base_graph, X_, n_samples, fd_cache);
                        }
                        // §3.364: refit under the iteration's frozen-weight
                        // ridge map (same map as the analytical branch). The
                        // old per-probe solve_output_weights refit could flip
                        // coefficient pruning between the +eps/-eps probes,
                        // injecting a discontinuity into the FD Jacobian.
                        const int n_fd_features = static_cast<int>(fd_cache.size());
                        Eigen::MatrixXd A_fd(n_samples, n_fd_features + 1);
                        for (int f = 0; f < n_fd_features; ++f) {
                            if (fd_cache[f].size() == n_samples && fd_cache[f].isFinite().all()) {
                                A_fd.col(f) = fd_cache[f].matrix();
                            } else {
                                A_fd.col(f).setZero();
                            }
                        }
                        A_fd.col(n_fd_features).setOnes();
                        const Eigen::VectorXd& sqrt_w = lm_cache.sqrt_w;
                        const Eigen::MatrixXd Aw_fd = sqrt_w.asDiagonal() * A_fd;
                        Eigen::MatrixXd G_fd = Aw_fd.transpose() * Aw_fd;
                        G_fd.diagonal().array() += 1e-4;
                        const Eigen::VectorXd yw_fd = sqrt_w.cwiseProduct(y_.matrix());
                        Eigen::VectorXd w_fd =
                            G_fd.colPivHouseholderQr().solve(Aw_fd.transpose() * yw_fd);
                        if (!w_fd.allFinite()) {
                            out.resize(0);
                            return;
                        }
                        out = Aw_fd * w_fd - yw_fd;
                    };
                    double* params[3] = {&mut_node.p, &mut_node.omega, &mut_node.phi};
                    for (int pi = 0; pi < 3; ++pi) {
                        const double original = *params[pi];
                        *params[pi] = original + fd_eps;
                        probe_residual(fd_r_plus);
                        *params[pi] = original - fd_eps;
                        probe_residual(fd_r_minus);
                        *params[pi] = original;
                        const int cidx = theta_to_col[static_cast<std::size_t>(ai * 3 + pi)];
                        if (cidx < 0) continue;
                        if (fd_r_plus.size() == n_samples && fd_r_minus.size() == n_samples) {
                            J.col(cidx) = (fd_r_plus - fd_r_minus) / (2.0 * fd_eps);
                            if (!J.col(cidx).allFinite()) J.col(cidx).setZero();
                        }
                    }
                    // Restore graph params from theta (FD may have left clamps).
                    unpack_params(base_graph, theta);
                    continue;
                }

                const auto& child_out = base_cache[static_cast<size_t>(child_idx)];

                Eigen::ArrayXd df_dp, df_domega, df_dphi;

                switch (node.unary_op) {
                    case UnaryOp::Periodic: {
                        Eigen::ArrayXd arg = node.omega * child_out + node.phi;
                        Eigen::ArrayXd cos_arg = arg.cos();
                        df_domega = node.amplitude * child_out * cos_arg;
                        df_dphi   = node.amplitude * cos_arg;
                        df_dp     = Eigen::ArrayXd::Zero(n_samples);
                        break;
                    }
                    case UnaryOp::Exp: {
                        // base_cache[node_idx] is exactly exp(omega*x + phi) * amplitude
                        Eigen::ArrayXd val = base_cache[static_cast<size_t>(node_idx)];
                        df_domega = child_out * val;
                        df_dphi   = val;
                        df_dp     = Eigen::ArrayXd::Zero(n_samples);
                        break;
                    }
                    case UnaryOp::Power: {
                        // derivative of |x|^p w.r.t p is |x|^p * ln(|x|)
                        Eigen::ArrayXd abs_x = child_out.abs() + 1e-10;
                        df_dp     = base_cache[static_cast<size_t>(node_idx)] * abs_x.log();
                        df_domega = Eigen::ArrayXd::Zero(n_samples);
                        df_dphi   = Eigen::ArrayXd::Zero(n_samples);
                        break;
                    }
                    default:
                        df_dp = df_domega = df_dphi = Eigen::ArrayXd::Zero(n_samples);
                }

                Eigen::ArrayXd* derivs[3] = {&df_dp, &df_domega, &df_dphi};
                for (int pi = 0; pi < 3; ++pi) {
                    // §3.364: row-weight the derivative so the analytical
                    // branch differentiates the same frozen-weight map as
                    // the FD probes (lm_cache.A/qr are the weighted forms).
                    Eigen::VectorXd dAw = (((*derivs[pi]) * wi).matrix())
                                              .cwiseProduct(lm_cache.sqrt_w);
                    
                    // Varpro correction projection v = dAw - A * (A^T A + \lambda I)^{-1} A^T * dAw
                    Eigen::VectorXd AtdAw = A.transpose() * dAw;
                    Eigen::VectorXd correction = A * qr.solve(AtdAw);
                    
                    const int cidx = theta_to_col[static_cast<std::size_t>(ai * 3 + pi)];
                    if (cidx < 0) continue;
                    J.col(cidx) = dAw - correction;
                    // §3.410: same finite sanitization as the FD branch —
                    // clamped node outputs times large log terms can still
                    // yield non-finite entries that would poison H/g_grad.
                    if (!J.col(cidx).allFinite()) J.col(cidx).setZero();
                }
            }

            Eigen::MatrixXd H = J.transpose() * J;
            Eigen::VectorXd g_grad = J.transpose() * r;

            H.diagonal().array() += lambda;

            Eigen::VectorXd delta = H.ldlt().solve(-g_grad);
            if (!delta.allFinite()) {
                lambda *= 10.0;
                continue;
            }

            if (delta.norm() < 1e-8) break;

            // §3.407: delta is indexed by live parameter only; scatter it back
            // onto the full theta (inert slots keep their current value, which
            // is what a zero Jacobian column + ridge diagonal produces).
            Eigen::VectorXd theta_trial = theta;
            for (int k = 0; k < n_live; ++k) {
                theta_trial(live_theta[static_cast<std::size_t>(k)]) += delta(k);
            }
            IndividualGraph trial_graph = base_graph;
            unpack_params(trial_graph, theta_trial);
            
            // Trial step evaluation uses full pruned path to ensure validity
            double trial_mse = evaluate_residual(trial_graph, nullptr);

            if (std::isfinite(trial_mse) && trial_mse < base_mse) {
                theta = theta_trial;
                best_snapshot = trial_graph;
                best_mse = trial_mse;
                improved_any = true;
                lambda = std::max(1e-8, lambda * 0.5);
                if (best_mse < 1e-12) break;
            } else {
                lambda = std::min(1e6, lambda * 2.0);
            }
        }

        if (improved_any && std::isfinite(best_mse)) {
            evaluate_fitness_with_penalty(best_snapshot, X_, y_, n_samples);
            ind = std::move(best_snapshot);
            return true;
        }
        return false;
    }

    // Entry point: prefer LM-style optimizer, fallback to Adam if requested.
    void refine_inner_params(IndividualGraph& ind) {
        // §3.354: both optimizers evaluate the graph directly (FD probes / LM
        // residuals) and run on island workers outside evaluate_fitness_with_penalty,
        // so bind the engine temperature here instead of inheriting the global
        // default.
        ScopedArithmeticTemperature temp_guard(config_.arithmetic_temperature);
        if (config_.use_lm_inner_optimizer) {
            const bool lm_ok = refine_inner_params_lm(ind);
            if (!lm_ok && config_.lm_fallback_to_adam) {
                refine_inner_params_adam(ind);
            }
            return;
        }
        refine_inner_params_adam(ind);
    }
    
    // -- Post-Evolution Graph Cleanup ------------------------------------─
    // Uses output-correlation-based deduplication (like PyTorch pruning.py).
    // §3.237: this is OUTPUT-layer deduplication only — direct active output
    // terms with (near-)identical vectors are merged. It is not structural
    // CSE: identical nested subexpressions without direct output weight are
    // never merged here (see the active-weight gates below).
    // This catches x == (x+x)/2 == (x+x+x)/3 etc. at the output layer.
    void cleanup_graph(IndividualGraph& ind) {
        // §3.354: cleanup/snapping evaluate and refit directly on the calling
        // thread. In island mode that is the parent thread after the parallel
        // region, whose TLS may never have been seeded by a fitness call; bind
        // the engine temperature so snapping trials do not run at another
        // engine's process default.
        ScopedArithmeticTemperature temp_guard(config_.arithmetic_temperature);
        if (ind.nodes.empty()) return;
        // §3.238/§3.239: the passes below assume bottom-up topology and
        // valid children. Never silently repair invalid graphs (no
        // Constant-0 conversion, no Unary demotion): skip cleanup and leave
        // selection to rout around the invalid individual.
        // §3.421: invalidate loudly on this path — the caller archives are
        // compared by select_export_champion on their fitness/raw_mse
        // fields, so returning with pre-cleanup values would export stale
        // state. (Every other path re-evaluates at step 4 at the latest.)
        if (!is_valid_topology(ind)) {
            ind.raw_mse = std::numeric_limits<double>::infinity();
            ind.weighted_mse = std::numeric_limits<double>::infinity();
            ind.fitness = 1e30;
            ind.fitness_valid = false;
            return;
        }
        int n_samples = static_cast<int>(y_.size());
        
        // -- Step 1: Evaluate all nodes to get their actual output vectors --
        std::vector<Eigen::ArrayXd> cache;
        evaluate_graph(ind, X_, n_samples, cache);
        
        // -- Step 2: Correlation-based deduplication --
        // Group nodes that produce (nearly) identical outputs
        int n_nodes = static_cast<int>(ind.nodes.size());
        std::vector<int> canonical(n_nodes); // Maps each node to its canonical representative
        for (int i = 0; i < n_nodes; ++i) canonical[i] = i;

        // P-75: hoist per-node reductions out of the O(N^2) pair loop and add
        // a normalized-fingerprint gate. Previously var_j and max|.| were
        // recomputed for every i, and each pair paid several full n_samples
        // passes before the cheap correlation decision.
        std::vector<char> node_usable(n_nodes, 0);
        std::vector<double> node_mean(n_nodes, 0.0);
        std::vector<double> node_var(n_nodes, 0.0);
        std::vector<double> node_maxabs(n_nodes, 0.0);
        std::vector<Eigen::ArrayXd> node_centered(n_nodes);
        for (int i = 0; i < n_nodes; ++i) {
            if (i >= static_cast<int>(ind.output_weights.size())) continue;
            if (std::abs(ind.output_weights[i]) < 1e-8) continue; // Skip dead
            if (!cache[i].isFinite().all()) continue;
            const double mean_i = cache[i].mean();
            node_usable[i] = 1;
            node_mean[i] = mean_i;
            node_var[i] = (cache[i] - mean_i).square().mean();
            node_maxabs[i] = cache[i].abs().maxCoeff();
            node_centered[i] = cache[i] - mean_i;
        }

        // For unit-RMS vectors E[(a-b)^2] = 2(1-corr), so a pair that can pass
        // corr > 0.9999 is pointwise close almost everywhere. Sampling 16
        // positions is a conservative prefilter: a missed merge only keeps a
        // redundant column (the refit absorbs it), never changes predictions.
        auto fingerprint_may_match = [&](int a, int b) -> bool {
            const double sa = std::sqrt(std::max(node_var[a], 0.0));
            const double sb = std::sqrt(std::max(node_var[b], 0.0));
            if (!(sa > 1e-12) || !(sb > 1e-12)) return true;
            const Eigen::ArrayXd& va = node_centered[a];
            const Eigen::ArrayXd& vb = node_centered[b];
            const int len = static_cast<int>(va.size());
            if (len <= 0) return true;
            const int k_samples = std::min(16, len);
            if (k_samples <= 1) return true;
            for (int s = 0; s < k_samples; ++s) {
                const int idx = (s * (len - 1)) / (k_samples - 1);
                const double d = std::abs(va[idx] / sa - vb[idx] / sb);
                if (!std::isfinite(d)) return true;
                if (d > 0.1) return false;
            }
            return true;
        };
        
        for (int i = 0; i < n_nodes; ++i) {
            if (canonical[i] != i) continue; // Already merged
            if (!node_usable[i]) continue;
            const double var_i = node_var[i];
            
            for (int j = i + 1; j < n_nodes; ++j) {
                if (canonical[j] != j) continue;
                if (!node_usable[j]) continue;
                
                // Check if outputs are identical (or proportional)
                // Use normalized correlation: sum((a-mean(a)) * (b-mean(b))) / (std(a)*std(b)*N)
                const double var_j = node_var[j];
                
                bool is_duplicate = false;
                
                if (var_i < 1e-12 && var_j < 1e-12) {
                    // Both constant - check if same constant.
                    // M-254: absolute 1e-6 merged 1e-9 vs 2e-9 (2x apart)
                    // yet split 1e9 vs 1e9+500 (5e-7 apart). Scale the
                    // tolerance to the constants' magnitude (unit scale
                    // keeps the legacy 1e-6 exactly).
                    const double mi = node_mean[i], mj = node_mean[j];
                    const double cscale =
                        std::max(1.0, std::max(std::abs(mi), std::abs(mj)));
                    is_duplicate = std::abs(mi - mj) < 1e-6 * cscale;
                } else if (var_i > 1e-12 && var_j > 1e-12) {
                    if (!fingerprint_may_match(i, j)) continue;
                    // Both non-constant - check correlation AND scale
                    Eigen::ArrayXd diff = cache[i] - cache[j];
                    double max_abs_diff = diff.abs().maxCoeff();
                    // M-253: denominator used only candidate i's magnitude —
                    // a tiny i against a huge j measured j's scale by i's
                    // ruler. Use the pair maximum (symmetric, order-free).
                    double max_abs_val = std::max(node_maxabs[i],
                                                  node_maxabs[j]);
                    
                    if (max_abs_val > 1e-10) {
                        // Relative error check: are they the same output?
                        double rel_err = max_abs_diff / max_abs_val;
                        is_duplicate = (rel_err < 1e-4);
                    } else {
                        is_duplicate = (max_abs_diff < 1e-10);
                    }
                    
                    // Also check for proportional outputs (a = k*b, k > 0).
                    // §3.236: require positive correlation only — f vs -f
                    // merge drops the sign with no coefficient transfer;
                    // surviving column cannot represent negation without
                    // global refit compensation. Keep both signs distinct.
                    if (!is_duplicate) {
                        double corr = (node_centered[i] * node_centered[j]).mean() /
                                     (std::sqrt(var_i * var_j) + 1e-15);
                        is_duplicate = (corr > 0.9999);
                    }
                }
                
                if (is_duplicate) {
                    canonical[j] = i; // j is a duplicate of i
                }
            }
        }
        
        // Merge: for each group, keep canonical node, zero out duplicates
        // Don't sum weights - let SVD refit handle optimal weights
        for (int j = 0; j < n_nodes; ++j) {
            if (canonical[j] != j && j < static_cast<int>(ind.output_weights.size())) {
                ind.output_weights[j] = 0.0;
            }
        }
        
        // -- Step 3: Remove dead nodes (zero output weight, not a dependency) --
        std::vector<bool> keep(n_nodes, false);
        
        // First pass: mark nodes with non-zero weight
        for (int i = 0; i < n_nodes; ++i) {
            if (i < static_cast<int>(ind.output_weights.size()) && 
                std::abs(ind.output_weights[i]) > 1e-8) {
                keep[i] = true;
            }
        }
        
        // Second pass: mark dependencies of kept nodes
        for (int i = n_nodes - 1; i >= 0; --i) {
            if (keep[i]) {
                const auto& n = ind.nodes[i];
                if (n.left_child >= 0 && n.left_child < n_nodes) keep[n.left_child] = true;
                if (n.right_child >= 0 && n.right_child < n_nodes) keep[n.right_child] = true;
            }
        }
        
        // Build compacted graph
        std::vector<OpNode> clean_nodes;
        std::vector<double> clean_weights;
        std::vector<int> old_to_new(n_nodes, -1);
        
        for (int i = 0; i < n_nodes; ++i) {
            if (keep[i]) {
                old_to_new[i] = static_cast<int>(clean_nodes.size());
                clean_nodes.push_back(ind.nodes[i]);
                if (i < static_cast<int>(ind.output_weights.size())) {
                    clean_weights.push_back(ind.output_weights[i]);
                } else {
                    clean_weights.push_back(0.0);
                }
            }
        }
        
        // Remap child pointers. §3.239: no silent type changes here —
        // entry validation plus transitive dependency marking guarantee
        // every used child is kept, so remap targets always resolve.
        for (auto& node : clean_nodes) {
            if (node.left_child >= 0 && node.left_child < n_nodes) {
                node.left_child = old_to_new[node.left_child];
            }
            if (node.right_child >= 0 && node.right_child < n_nodes) {
                node.right_child = old_to_new[node.right_child];
            }
        }
        
        // Only accept the cleanup if graph got smaller
        if (clean_nodes.size() < ind.nodes.size()) {
            ind.nodes = std::move(clean_nodes);
            ind.output_weights = std::move(clean_weights);
        }
        
        // -- Step 4: Ridge refit on clean graph --
        if (!ind.nodes.empty()) {
            std::vector<Eigen::ArrayXd> new_cache;
            evaluate_graph(ind, X_, n_samples, new_cache);
            solve_output_weights(ind, new_cache);
        }
        
        evaluate_fitness_with_penalty(ind, X_, y_, n_samples);
        double baseline_mse = objective_mse(ind);
        
        // -- Step 5: Iterative Backward Elimination --
        // Greedily remove least-important node, re-solve Ridge, repeat
        // until removing any more node degrades MSE too much.
        // §3.241: eliminated nodes stay excluded via mask. Without it, each
        // trial re-solves the full column set, so an eliminated node can be
        // silently resurrected with nonzero weight (and dead columns keep
        // influencing the ridge fit). Caches still evaluate all nodes
        // (perf note); semantics are exclusion-correct.
        std::vector<char> eliminated(ind.nodes.size(), 0);
        // §3.240: ranking basis for weakest-node choice (refreshed on every
        // accepted elimination; structure is unchanged by elimination so
        // columns stay comparable across iterations).
        std::vector<Eigen::ArrayXd> elim_base_cache;
        evaluate_graph(ind, X_, n_samples, elim_base_cache);
        for (int elim_iter = 0; elim_iter < 10; ++elim_iter) {

            // Find least important node. §3.240: raw |output_weight| alone
            // prefers small-scale columns even when their basis contribution
            // dominates — rank by contribution |w| * rms(column), the linear
            // model's RMS impact. (Full ablation/subtree trials stay future
            // work; nested-only nodes remain out of scope for removal.)
            int weakest = -1;
            double weakest_key = 1e18;
            for (int i = 0; i < static_cast<int>(ind.nodes.size()); ++i) {
                if (i < static_cast<int>(eliminated.size()) && eliminated[static_cast<size_t>(i)]) continue;
                if (ind.nodes[i].type == NodeType::Input) continue;
                if (i >= static_cast<int>(ind.output_weights.size())) continue;
                double w = std::abs(ind.output_weights[i]);
                if (w < 1e-6) continue; // Skip already-dead nodes
                double key = w;
                if (i < static_cast<int>(elim_base_cache.size()) &&
                    elim_base_cache[static_cast<size_t>(i)].size() == n_samples) {
                    const double col_rms = std::sqrt(
                        elim_base_cache[static_cast<size_t>(i)].square().mean());
                    if (std::isfinite(col_rms)) key = w * col_rms;
                }
                if (key < weakest_key) {
                    weakest_key = key;
                    weakest = i;
                }
            }

            if (weakest < 0) break; // No more removable nodes

            // Try removing it
            IndividualGraph candidate = ind;
            candidate.output_weights[weakest] = 0.0;

            // Re-evaluate without that node and re-solve
            std::vector<Eigen::ArrayXd> trial_cache;
            evaluate_graph(candidate, X_, n_samples, trial_cache);
            for (size_t f = 0; f < eliminated.size() && f < trial_cache.size(); ++f) {
                if (eliminated[f]) trial_cache[f].setZero();
            }
            if (weakest >= 0 && weakest < static_cast<int>(trial_cache.size())) {
                trial_cache[static_cast<size_t>(weakest)].setZero();
            }
            solve_output_weights(candidate, trial_cache);
            evaluate_fitness_with_penalty(candidate, X_, y_, n_samples);
            
            // Accept if MSE is still acceptable (within 5% of baseline)
            if (objective_mse(candidate) < baseline_mse * 1.05 + 1e-8) {
                ind = candidate;
                elim_base_cache = trial_cache; // same structure; refresh ranking basis
                if (weakest >= 0 && weakest < static_cast<int>(ind.output_weights.size())) {
                    ind.output_weights[static_cast<size_t>(weakest)] = 0.0;
                }
                if (weakest >= 0 && weakest < static_cast<int>(eliminated.size())) {
                    eliminated[static_cast<size_t>(weakest)] = 1;
                }
                baseline_mse = objective_mse(ind);
            } else {
                break; // Can't remove any more without hurting accuracy
            }
        }
        
        // -- Step 6: Parameter & Coefficient Snapping ------------------------─
        // Try rounding inner parameters and output weights to clean values.
        // This converts 0.9997*sin(2.998*x + 0.0012) -> sin(3*x).
        {
            evaluate_fitness_with_penalty(ind, X_, y_, n_samples);
            double snap_baseline_mse = objective_mse(ind);

            // Finding 3: Initialize base cache and Gramian for batch snapping
            int n_feat = static_cast<int>(ind.nodes.size());
            std::vector<Eigen::ArrayXd> base_cache;
            evaluate_graph(ind, X_, n_samples, base_cache);
            DifferentialGramian dg;
            dg.initialize(base_cache, y_, has_y_weights_ ? y_weights_ : Eigen::ArrayXd());
            // §3.243: trial ridge matches final solve_output_weights (1e-4).
            // Was 1e-8: snaps accepted under weaker regularization could
            // disagree with exported coefficients after final re-regularize.
            double ridge_lambda = 1e-4;

            auto compute_mse_from_trial = [&](const Eigen::VectorXd& w, 
                                              const std::vector<Eigen::ArrayXd>& cache) -> double {
                int ns = static_cast<int>(y_.size());
                // solve_ridge returns [weights | bias]
                Eigen::ArrayXd pred = Eigen::ArrayXd::Constant(ns, w(n_feat));
                for (int f = 0; f < n_feat; ++f) {
                    if (std::abs(w(f)) > 1e-15) {
                        pred += w(f) * cache[f];
                    }
                }
                double mse = residual_mse(pred, y_);
                return std::isfinite(mse) ? mse : std::numeric_limits<double>::infinity();
            };

            enum class SnapTier {
                Integer,
                Fraction,
                Special,
            };

            auto snap_accept_ratio = [](SnapTier tier) -> double {
                switch (tier) {
                    case SnapTier::Integer:
                        return 1.01;
                    case SnapTier::Fraction:
                        return 1.02;
                    case SnapTier::Special:
                        // §3.242: was 1.05 — accepted 4.9% worse fit with no
                        // parsimony tradeoff. Cap at 1.02 like Fraction; clean
                        // constants still get 2% headroom for interpretability.
                        return 1.02;
                }
                return 1.02;
            };

            auto snap_accepts = [&](double baseline_mse, double candidate_mse, SnapTier tier) -> bool {
                // Add a small constant slack (1e-7) to allow exact matches even if noisy baseline is slightly better.
                return candidate_mse < baseline_mse * snap_accept_ratio(tier) + 1e-7;
            };

            auto is_near = [](double a, double b) -> bool {
                return std::abs(a - b) < 1e-9;
            };

            auto classify_p_tier = [&](double candidate) -> SnapTier {
                return std::abs(candidate - std::round(candidate)) < 1e-9 ? SnapTier::Integer : SnapTier::Fraction;
            };

            auto classify_omega_tier = [&](double candidate) -> SnapTier {
                if (is_near(candidate, kPi) || is_near(candidate, 2.0 * kPi) || is_near(candidate, kPi / 2.0)) {
                    return SnapTier::Special;
                }
                return std::abs(candidate - std::round(candidate)) < 1e-9 ? SnapTier::Integer : SnapTier::Fraction;
            };

            auto classify_phi_tier = [&](double candidate) -> SnapTier {
                return std::abs(candidate - std::round(candidate)) < 1e-9 ? SnapTier::Integer : SnapTier::Special;
            };
            
            // 6a. Inner parameter snapping (p, omega, phi)
            // S5-8: allow nested unaries under active outputs, not only direct basis terms.
            // H-05: full reachable mask (Unary + Binary) so Arithmetic gate snap can run.
            std::vector<char> snap_active_nodes = collect_active_reachable_mask(ind);
            // Alias kept for unary snap loops (same mask; Binary bits are simply unused there).
            const std::vector<char>& snap_active_unary = snap_active_nodes;
            const double snap_candidates_p[] = {-2, -1.5, -1, -0.5, 0, 0.25, 1.0/3.0, 0.5, 2.0/3.0, 0.75, 1, 1.5, 2, 2.5, 3, 4, 5};
            const int n_snap_p = sizeof(snap_candidates_p) / sizeof(snap_candidates_p[0]);
            
            const double snap_candidates_omega[] = {0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, kPi, 2*kPi, kPi/2};
            const int n_snap_omega = sizeof(snap_candidates_omega) / sizeof(snap_candidates_omega[0]);
            
            const double snap_candidates_phi[] = {0.0, kPi/4, kPi/2, kPi, 3*kPi/2, -kPi/4, -kPi/2, -kPi};
            const int n_snap_phi = sizeof(snap_candidates_phi) / sizeof(snap_candidates_phi[0]);
            
            for (int i = 0; i < static_cast<int>(ind.nodes.size()); ++i) {
                if (ind.nodes[i].type != NodeType::Unary) continue;
                if (i < 0 || i >= static_cast<int>(snap_active_unary.size()) || !snap_active_unary[static_cast<size_t>(i)]) continue; // S5-8 nested-active
                
                auto& node = ind.nodes[i];
                
                // Try snapping p
                {
                    double original_p = node.p;
                    double best_snap_p = original_p;
                    double best_snap_mse = std::numeric_limits<double>::infinity();
                    
                    for (int si = 0; si < n_snap_p; ++si) {
                        double candidate = snap_candidates_p[si];
                        if (std::abs(original_p - candidate) > 0.3) continue;
                        // §3.333: snaps must respect the configured power
                        // domain (a p_max=2 config must not snap to 5), and
                        // IntPow nodes only take integer exponents
                        // (evaluation rounds; fractional snaps lie).
                        if (candidate < config_.p_min || candidate > config_.p_max) continue;
                        if (node.unary_op == UnaryOp::IntPow &&
                            std::abs(candidate - std::round(candidate)) > 1e-9) continue;

                        node.p = candidate;
                        
                        // Finding 3: Incremental Trial
                        std::vector<Eigen::ArrayXd> trial_cache;
                        std::vector<int> changed;
                        evaluate_graph_partial(ind, i, base_cache, trial_cache, changed);
                        
                        dg.update_nodes(changed, base_cache, trial_cache);
                        Eigen::VectorXd w_trial;
                        if (dg.solve_ridge(ridge_lambda, w_trial)) {
                            double trial_mse = compute_mse_from_trial(w_trial, trial_cache);
                            if (snap_accepts(snap_baseline_mse, trial_mse, classify_p_tier(candidate)) &&
                                trial_mse < best_snap_mse) {
                                best_snap_p = candidate;
                                best_snap_mse = trial_mse;
                            }
                        }
                        // REVERT Gramian to base state for next candidate
                        dg.update_nodes(changed, trial_cache, base_cache);
                    }
                    
                    node.p = best_snap_p;
                    if (best_snap_p != original_p) {
                        // Permanent update of base_cache and dg
                        std::vector<int> changed;
                        std::vector<Eigen::ArrayXd> new_cache;
                        evaluate_graph_partial(ind, i, base_cache, new_cache, changed);
                        dg.update_nodes(changed, base_cache, new_cache);
                        base_cache = std::move(new_cache);
                        
                        // Sync weights/bias
                        Eigen::VectorXd w_final;
                        if (dg.solve_ridge(ridge_lambda, w_final)) {
                            for (int f = 0; f < n_feat; ++f) ind.output_weights[f] = w_final(f);
                            ind.output_bias = w_final(n_feat);
                        }
                        evaluate_fitness_with_penalty(ind, X_, y_, n_samples);
                        snap_baseline_mse = objective_mse(ind);
                    }
                }
                
                // Try snapping omega
                if (node.unary_op == UnaryOp::Periodic) {
                    double original_omega = node.omega;
                    double best_snap_omega = original_omega;
                    double best_snap_mse = std::numeric_limits<double>::infinity();
                    
                    double nearest_int = std::round(original_omega);
                    
                    for (int si = 0; si < n_snap_omega; ++si) {
                        double candidate = snap_candidates_omega[si];
                        if (std::abs(original_omega - candidate) > 0.3) continue;
                        
                        node.omega = candidate;
                        
                        // Finding 3: Incremental Trial
                        std::vector<Eigen::ArrayXd> trial_cache;
                        std::vector<int> changed;
                        evaluate_graph_partial(ind, i, base_cache, trial_cache, changed);
                        
                        dg.update_nodes(changed, base_cache, trial_cache);
                        Eigen::VectorXd w_trial;
                        if (dg.solve_ridge(ridge_lambda, w_trial)) {
                            double trial_mse = compute_mse_from_trial(w_trial, trial_cache);
                            if (snap_accepts(snap_baseline_mse, trial_mse, classify_omega_tier(candidate)) &&
                                trial_mse < best_snap_mse) {
                                best_snap_omega = candidate;
                                best_snap_mse = trial_mse;
                            }
                        }
                        // REVERT
                        dg.update_nodes(changed, trial_cache, base_cache);
                    }
                    // Try nearest integer
                    if (nearest_int >= 1.0 && nearest_int <= 10.0 && std::abs(original_omega - nearest_int) <= 0.3) {
                        node.omega = nearest_int;
                        
                        // Finding 3: Incremental Trial
                        std::vector<Eigen::ArrayXd> trial_cache;
                        std::vector<int> changed;
                        evaluate_graph_partial(ind, i, base_cache, trial_cache, changed);
                        
                        dg.update_nodes(changed, base_cache, trial_cache);
                        Eigen::VectorXd w_trial;
                        if (dg.solve_ridge(ridge_lambda, w_trial)) {
                            double trial_mse = compute_mse_from_trial(w_trial, trial_cache);
                            if (snap_accepts(snap_baseline_mse, trial_mse, SnapTier::Integer) &&
                                trial_mse < best_snap_mse) {
                                best_snap_omega = nearest_int;
                                best_snap_mse = trial_mse;
                            }
                        }
                        // REVERT
                        dg.update_nodes(changed, trial_cache, base_cache);
                    }
                    
                    node.omega = best_snap_omega;
                    if (best_snap_omega != original_omega) {
                        // Permanent update
                        std::vector<int> changed;
                        std::vector<Eigen::ArrayXd> new_cache;
                        evaluate_graph_partial(ind, i, base_cache, new_cache, changed);
                        dg.update_nodes(changed, base_cache, new_cache);
                        base_cache = std::move(new_cache);
                        
                        // Sync weights/bias
                        Eigen::VectorXd w_final;
                        if (dg.solve_ridge(ridge_lambda, w_final)) {
                            for (int f = 0; f < n_feat; ++f) ind.output_weights[f] = w_final(f);
                            ind.output_bias = w_final(n_feat);
                        }
                        evaluate_fitness_with_penalty(ind, X_, y_, n_samples);
                        snap_baseline_mse = objective_mse(ind);
                    }
                    
                    // Try snapping phi
                    double original_phi = node.phi;
                    double best_snap_phi = original_phi;
                    best_snap_mse = std::numeric_limits<double>::infinity();
                    
                    for (int si = 0; si < n_snap_phi; ++si) {
                        double candidate = snap_candidates_phi[si];
                        if (std::abs(original_phi - candidate) > 0.3) continue;
                        
                        node.phi = candidate;
                        
                        // Finding 3: Incremental Trial
                        std::vector<Eigen::ArrayXd> trial_cache;
                        std::vector<int> changed;
                        evaluate_graph_partial(ind, i, base_cache, trial_cache, changed);
                        
                        dg.update_nodes(changed, base_cache, trial_cache);
                        Eigen::VectorXd w_trial;
                        if (dg.solve_ridge(ridge_lambda, w_trial)) {
                            double trial_mse = compute_mse_from_trial(w_trial, trial_cache);
                            if (snap_accepts(snap_baseline_mse, trial_mse, classify_phi_tier(candidate)) &&
                                trial_mse < best_snap_mse) {
                                best_snap_phi = candidate;
                                best_snap_mse = trial_mse;
                            }
                        }
                        // REVERT
                        dg.update_nodes(changed, trial_cache, base_cache);
                    }
                    node.phi = best_snap_phi;
                    if (best_snap_phi != original_phi) {
                        // Permanent update
                        std::vector<int> changed;
                        std::vector<Eigen::ArrayXd> new_cache;
                        evaluate_graph_partial(ind, i, base_cache, new_cache, changed);
                        dg.update_nodes(changed, base_cache, new_cache);
                        base_cache = std::move(new_cache);
                        
                        // Sync weights/bias
                        Eigen::VectorXd w_final;
                        if (dg.solve_ridge(ridge_lambda, w_final)) {
                            for (int f = 0; f < n_feat; ++f) ind.output_weights[f] = w_final(f);
                            ind.output_bias = w_final(n_feat);
                        }
                        evaluate_fitness_with_penalty(ind, X_, y_, n_samples);
                        snap_baseline_mse = objective_mse(ind);
                    }
                }
            }
            
            // 6a.2 Exp omega/phi snapping: exp(omega*x + phi)
            // Key snaps: omega ∈ {-3, -2, -1.5, -1, -0.5, 0.5, 1, 1.5, 2, 3}
            for (int i = 0; i < static_cast<int>(ind.nodes.size()); ++i) {
                if (ind.nodes[i].type != NodeType::Unary) continue;
                if (ind.nodes[i].unary_op != UnaryOp::Exp) continue;
                if (i < 0 || i >= static_cast<int>(snap_active_unary.size()) || !snap_active_unary[static_cast<size_t>(i)]) continue;
                
                auto& node = ind.nodes[i];
                
                // Snap omega for Exp
                const double snap_exp_omega[] = {-3.0, -2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0, 3.0};
                const int n_snap_exp_omega = sizeof(snap_exp_omega) / sizeof(snap_exp_omega[0]);
                
                double original_omega = node.omega;
                double best_snap_omega = original_omega;
                double best_snap_mse = std::numeric_limits<double>::infinity();
                
                    for (int si = 0; si < n_snap_exp_omega; ++si) {
                        double candidate = snap_exp_omega[si];
                        if (std::abs(original_omega - candidate) > 0.3) continue;
                        
                        node.omega = candidate;
                        
                        // Finding 3: Incremental Trial
                        std::vector<Eigen::ArrayXd> trial_cache;
                        std::vector<int> changed;
                        evaluate_graph_partial(ind, i, base_cache, trial_cache, changed);
                        
                        dg.update_nodes(changed, base_cache, trial_cache);
                        Eigen::VectorXd w_trial;
                        if (dg.solve_ridge(ridge_lambda, w_trial)) {
                            double trial_mse = compute_mse_from_trial(w_trial, trial_cache);
                            if (snap_accepts(snap_baseline_mse, trial_mse, classify_omega_tier(candidate)) &&
                                trial_mse < best_snap_mse) {
                                best_snap_omega = candidate;
                                best_snap_mse = trial_mse;
                            }
                        }
                        // REVERT
                        dg.update_nodes(changed, trial_cache, base_cache);
                    }
                    double nearest_int_e = std::round(original_omega);
                    // Also try nearest integer
                    if (std::abs(nearest_int_e) >= 1.0 && std::abs(nearest_int_e) <= 5.0 && 
                        std::abs(original_omega - nearest_int_e) <= 0.3) {
                        node.omega = nearest_int_e;
                        
                        // Finding 3: Incremental Trial
                        std::vector<Eigen::ArrayXd> trial_cache;
                        std::vector<int> changed;
                        evaluate_graph_partial(ind, i, base_cache, trial_cache, changed);
                        
                        dg.update_nodes(changed, base_cache, trial_cache);
                        Eigen::VectorXd w_trial;
                        if (dg.solve_ridge(ridge_lambda, w_trial)) {
                            double trial_mse = compute_mse_from_trial(w_trial, trial_cache);
                            if (snap_accepts(snap_baseline_mse, trial_mse, SnapTier::Integer) &&
                                trial_mse < best_snap_mse) {
                                best_snap_omega = nearest_int_e;
                                best_snap_mse = trial_mse;
                            }
                        }
                        // REVERT
                        dg.update_nodes(changed, trial_cache, base_cache);
                    }
                    
                    node.omega = best_snap_omega;
                    if (best_snap_omega != original_omega) {
                        // Permanent update
                        std::vector<int> changed;
                        std::vector<Eigen::ArrayXd> new_cache;
                        evaluate_graph_partial(ind, i, base_cache, new_cache, changed);
                        dg.update_nodes(changed, base_cache, new_cache);
                        base_cache = std::move(new_cache);
                        
                        // Sync weights/bias
                        Eigen::VectorXd w_final;
                        if (dg.solve_ridge(ridge_lambda, w_final)) {
                            for (int f = 0; f < n_feat; ++f) ind.output_weights[f] = w_final(f);
                            ind.output_bias = w_final(n_feat);
                        }
                        evaluate_fitness_with_penalty(ind, X_, y_, n_samples);
                        snap_baseline_mse = objective_mse(ind);
                    }
                
                // Snap phi for Exp
                const double snap_exp_phi[] = {0.0, -1.0, -0.5, 0.5, 1.0};
                const int n_snap_exp_phi = sizeof(snap_exp_phi) / sizeof(snap_exp_phi[0]);
                
                double original_phi = node.phi;
                double best_snap_phi = original_phi;
                best_snap_mse = std::numeric_limits<double>::infinity();
                
                    for (int si = 0; si < n_snap_exp_phi; ++si) {
                        double candidate = snap_exp_phi[si];
                        if (std::abs(original_phi - candidate) > 0.3) continue;
                        
                        node.phi = candidate;
                        
                        // Finding 3: Incremental Trial
                        std::vector<Eigen::ArrayXd> trial_cache;
                        std::vector<int> changed;
                        evaluate_graph_partial(ind, i, base_cache, trial_cache, changed);
                        
                        dg.update_nodes(changed, base_cache, trial_cache);
                        Eigen::VectorXd w_trial;
                        if (dg.solve_ridge(ridge_lambda, w_trial)) {
                            double trial_mse = compute_mse_from_trial(w_trial, trial_cache);
                            if (snap_accepts(snap_baseline_mse, trial_mse, classify_phi_tier(candidate)) &&
                                trial_mse < best_snap_mse) {
                                best_snap_phi = candidate;
                                best_snap_mse = trial_mse;
                            }
                        }
                        // REVERT
                        dg.update_nodes(changed, trial_cache, base_cache);
                    }
                    node.phi = best_snap_phi;
                    if (best_snap_phi != original_phi) {
                        // Permanent update
                        std::vector<int> changed;
                        std::vector<Eigen::ArrayXd> new_cache;
                        evaluate_graph_partial(ind, i, base_cache, new_cache, changed);
                        dg.update_nodes(changed, base_cache, new_cache);
                        base_cache = std::move(new_cache);
                        
                        // Sync weights/bias
                        Eigen::VectorXd w_final;
                        if (dg.solve_ridge(ridge_lambda, w_final)) {
                            for (int f = 0; f < n_feat; ++f) ind.output_weights[f] = w_final(f);
                            ind.output_bias = w_final(n_feat);
                        }
                        evaluate_fitness_with_penalty(ind, X_, y_, n_samples);
                        snap_baseline_mse = objective_mse(ind);
                    }
            }
            
            // 6a.5 Trigonometric identity simplification
            // -sin(x + pi) = sin(x), -sin(x - pi) = sin(x)
            // sin(x + 2*pi) = sin(x), etc.
            for (int i = 0; i < static_cast<int>(ind.nodes.size()); ++i) {
                if (ind.nodes[i].type != NodeType::Unary) continue;
                if (ind.nodes[i].unary_op != UnaryOp::Periodic) continue;
                if (i < 0 || i >= static_cast<int>(snap_active_unary.size()) || !snap_active_unary[static_cast<size_t>(i)]) continue;
                
                auto& node = ind.nodes[i];
                double w = ind.output_weights[i];
                
                // Remove full 2*pi multiples from phi
                if (std::abs(node.phi) > kPi) {
                    double reduced = std::fmod(node.phi, 2.0 * kPi);
                    if (reduced > kPi) reduced -= 2.0 * kPi;
                    if (reduced < -kPi) reduced += 2.0 * kPi;
                    node.phi = reduced;
                }
                
                // -sin(x + pi) = sin(x): if phi ≈ ±π and weight is negative,
                // flip weight sign and zero out phi
                if (std::abs(std::abs(node.phi) - kPi) < 0.05 && w < 0) {
                    node.phi = 0.0;
                    ind.output_weights[i] = -w;  // Flip sign
                }
                // sin(x + pi) with positive weight -> -sin(x)
                else if (std::abs(std::abs(node.phi) - kPi) < 0.05 && w > 0) {
                    node.phi = 0.0;
                    ind.output_weights[i] = -w;  // Flip sign
                }
                
                // -sin(x + pi/2) = -cos(x) ... leave as-is (no simplification needed)
                
                // If phi is now ~0, finalize it
                if (std::abs(node.phi) < 0.05) {
                    node.phi = 0.0;
                }
                
                // If amplitude is negative, absorb into output weight
                if (node.amplitude < 0) {
                    ind.output_weights[i] = -ind.output_weights[i];
                    node.amplitude = -node.amplitude;
                }
            }
            
            // Re-evaluate after trig simplification
            evaluate_fitness_with_penalty(ind, X_, y_, n_samples);
            snap_baseline_mse = objective_mse(ind);

            // 6a.6 Arithmetic gate snapping
            // If an arithmetic blend is already close to a discrete operator,
            // snap it only when the fitted MSE stays effectively unchanged.
            // H-05: gate on full active-subtree mask (Binary nodes are reachable
            // there; the old unary-only mask made this entire loop dead code).
            for (int i = 0; i < static_cast<int>(ind.nodes.size()); ++i) {
                if (ind.nodes[i].type != NodeType::Binary) continue;
                if (ind.nodes[i].binary_op != BinaryOp::Arithmetic) continue;
                if (i < 0 || i >= static_cast<int>(snap_active_nodes.size()) || !snap_active_nodes[static_cast<size_t>(i)]) continue;

                auto& node = ind.nodes[i];
                const double original_beta = node.beta;
                const double original_gamma = node.gamma;

                struct ArithmeticSnapCandidate {
                    double beta;
                    double gamma;
                    SnapTier tier;
                };

                const ArithmeticSnapCandidate candidates[] = {
                    {1.0, 1.0, SnapTier::Integer},   // add
                    {2.0, 1.0, SnapTier::Integer},   // mul
                    {2.0, -1.0, SnapTier::Integer},  // div-like arithmetic gate
                    {1.0, -1.0, SnapTier::Integer},  // sub
                };

                double best_beta = original_beta;
                double best_gamma = original_gamma;
                double best_snap_mse = std::numeric_limits<double>::infinity();

                for (const auto& candidate : candidates) {
                    double dist = std::sqrt(
                        (original_beta - candidate.beta) * (original_beta - candidate.beta) +
                        (original_gamma - candidate.gamma) * (original_gamma - candidate.gamma)
                    );
                    if (dist > 0.35) continue;

                    node.beta = candidate.beta;
                    node.gamma = candidate.gamma;

                    std::vector<Eigen::ArrayXd> trial_cache;
                    evaluate_graph(ind, X_, n_samples, trial_cache);
                    solve_output_weights(ind, trial_cache);
                    evaluate_fitness_with_penalty(ind, X_, y_, n_samples);

                    if (snap_accepts(snap_baseline_mse, objective_mse(ind), candidate.tier) &&
                        objective_mse(ind) < best_snap_mse) {
                        best_beta = candidate.beta;
                        best_gamma = candidate.gamma;
                        best_snap_mse = objective_mse(ind);
                    }
                }

                node.beta = best_beta;
                node.gamma = best_gamma;
                if (best_beta != original_beta || best_gamma != original_gamma) {
                    std::vector<Eigen::ArrayXd> updated_cache;
                    evaluate_graph(ind, X_, n_samples, updated_cache);
                    solve_output_weights(ind, updated_cache);
                    evaluate_fitness_with_penalty(ind, X_, y_, n_samples);
                    snap_baseline_mse = objective_mse(ind);
                } else {
                    node.beta = original_beta;
                    node.gamma = original_gamma;
                }
            }
            
            // Build node output cache for 6b/6c - weight/bias snapping only
            // changes output coefficients, not node params, so we can compute
            // MSE from cached outputs instead of re-evaluating the full graph.
            std::vector<Eigen::ArrayXd> snap_base_cache;
            evaluate_graph(ind, X_, n_samples, snap_base_cache);
            
            // Helper: compute MSE from cached node outputs + current weights/bias.
            // Used for 6b/6c where only output weights change, not node parameters.
            auto mse_from_cache = [&](const IndividualGraph& graph,
                                      const std::vector<Eigen::ArrayXd>& cache) -> double {
                int ns = static_cast<int>(y_.size());
                Eigen::ArrayXd pred = Eigen::ArrayXd::Constant(ns, graph.output_bias);
                for (int f = 0; f < static_cast<int>(graph.output_weights.size()); ++f) {
                    if (std::abs(graph.output_weights[f]) > 1e-15 &&
                        f < static_cast<int>(cache.size()) && cache[f].size() == ns) {
                        pred += graph.output_weights[f] * cache[f];
                    }
                }
                double mse = residual_mse(pred, y_);
                return std::isfinite(mse) ? mse : std::numeric_limits<double>::infinity();
            };

            // P-76: rank-one residual bookkeeping for output-coefficient snaps.
            // mse_from_cache is O(n * n_feat) per candidate; a scalar weight or
            // bias change only needs
            //   SSR(d) = SSR + 2 d (r, col) + d^2 (col, col)
            // with the dot products built once per base state, so every trial
            // drops to O(n) instead of a full prediction sweep. Only the plain
            // (optionally y-weighted) MSE objective is quadratic in the
            // residual, so robust losses keep the explicit scan.
            const int snap_ns = static_cast<int>(y_.size());
            const bool snap_weighted = has_y_weights_ && y_weights_.size() == snap_ns;
            const bool snap_quadratic = (config_.loss_mode == LossMode::Mse)
                && (!snap_weighted
                    || (y_weight_sum_ > 0.0 && std::isfinite(y_weight_sum_)));
            const double snap_den = snap_weighted ? y_weight_sum_
                                                  : static_cast<double>(snap_ns);
            Eigen::ArrayXd snap_resid;
            std::vector<double> snap_col_dot;
            std::vector<double> snap_col_ss;
            double snap_rr = 0.0;
            double snap_bias_dot = 0.0;
            double snap_bias_ss = 0.0;

            auto snap_wdot = [&](const Eigen::ArrayXd& a, const Eigen::ArrayXd& b) -> double {
                return snap_weighted ? (y_weights_ * a * b).sum() : (a * b).sum();
            };
            auto rebuild_snap_state = [&]() {
                snap_resid = Eigen::ArrayXd::Constant(snap_ns, ind.output_bias);
                for (int f = 0; f < static_cast<int>(ind.output_weights.size()); ++f) {
                    if (std::abs(ind.output_weights[f]) > 1e-15
                        && f < static_cast<int>(snap_base_cache.size())
                        && snap_base_cache[static_cast<size_t>(f)].size() == snap_ns) {
                        snap_resid += ind.output_weights[f]
                            * snap_base_cache[static_cast<size_t>(f)];
                    }
                }
                snap_resid -= y_;
                snap_rr = snap_wdot(snap_resid, snap_resid);
                const int nf = static_cast<int>(snap_base_cache.size());
                snap_col_dot.assign(static_cast<size_t>(nf), 0.0);
                snap_col_ss.assign(static_cast<size_t>(nf), 0.0);
                for (int f = 0; f < nf; ++f) {
                    const auto& col = snap_base_cache[static_cast<size_t>(f)];
                    if (col.size() != snap_ns) continue;
                    snap_col_dot[static_cast<size_t>(f)] = snap_wdot(snap_resid, col);
                    snap_col_ss[static_cast<size_t>(f)] = snap_wdot(col, col);
                }
                Eigen::ArrayXd ones = Eigen::ArrayXd::Ones(snap_ns);
                snap_bias_dot = snap_wdot(snap_resid, ones);
                snap_bias_ss = snap_wdot(ones, ones);
            };
            if (snap_quadratic) rebuild_snap_state();

            // MSE for a hypothetical scalar change to one output coefficient
            // (col < 0 means the bias). Callers have already written the
            // candidate into `ind`, matching mse_from_cache's contract.
            auto trial_mse_for = [&](int col, double new_value, double old_value) -> double {
                if (!snap_quadratic) return mse_from_cache(ind, snap_base_cache);
                const double dot = (col < 0)
                    ? snap_bias_dot
                    : snap_col_dot[static_cast<size_t>(col)];
                const double ss = (col < 0)
                    ? snap_bias_ss
                    : snap_col_ss[static_cast<size_t>(col)];
                double rr = snap_rr + 2.0 * (new_value - old_value) * dot
                    + (new_value - old_value) * (new_value - old_value) * ss;
                if (rr < 0.0) rr = 0.0;  // rounding on an exact fit
                const double m = rr / snap_den;
                return std::isfinite(m) ? m : std::numeric_limits<double>::infinity();
            };

            // 6b. Output weight snapping - using cached node outputs (no graph re-eval)
            // §3.244: track explicitly-snapped coefficients so the final
            // refit below can be checked for snap-fidelity drift.
            std::vector<char> snapped_w(ind.output_weights.size(), 0);
            std::vector<double> snapped_w_val(ind.output_weights.size(), 0.0);
            bool snapped_b = false;
            double snapped_b_val = ind.output_bias;
            {
                const double snap_weight_values[] = {
                    0.0, 0.25, 1.0/3.0, 0.5, 2.0/3.0, 0.75,
                    1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0,
                    kPi, kE, std::sqrt(2.0), std::sqrt(3.0)
                };
                const int n_snap_w = sizeof(snap_weight_values) / sizeof(snap_weight_values[0]);
                
                for (int i = 0; i < static_cast<int>(ind.output_weights.size()); ++i) {
                    double w = ind.output_weights[i];
                    if (std::abs(w) < 1e-6) continue; // Already zero
                    
                    double abs_w = std::abs(w);
                    double sign_w = (w >= 0) ? 1.0 : -1.0;
                    
                    double best_snap_w = w;
                    double best_snap_mse = snap_baseline_mse;
                    
                    for (int si = 0; si < n_snap_w; ++si) {
                        double candidate = sign_w * snap_weight_values[si];
                        double rel_dist = (abs_w > 1e-8) ? std::abs(abs_w - snap_weight_values[si]) / abs_w : 1.0;
                        if (rel_dist > 0.15 && std::abs(w - candidate) > 0.3) continue;
                        
                        double original_w = ind.output_weights[i];
                        ind.output_weights[i] = candidate;
                        double trial_mse = trial_mse_for(i, candidate, original_w);

                        // §3.242: 1.05 allowed 5% degrade for clean constants;
                        // cap at 1.02 (elimination path keeps its own 1.05).
                        if (trial_mse < snap_baseline_mse * 1.02 + 1e-8 && trial_mse < best_snap_mse) {
                            best_snap_w = candidate;
                            best_snap_mse = trial_mse;
                        }
                        ind.output_weights[i] = original_w; // Restore
                    }
                    
                    if (best_snap_w != w) {
                        ind.output_weights[i] = best_snap_w;
                        snapped_w[static_cast<size_t>(i)] = 1;
                        snapped_w_val[static_cast<size_t>(i)] = best_snap_w;
                        evaluate_fitness_with_penalty(ind, X_, y_, n_samples); // Update fitness/raw_mse
                        snap_baseline_mse = objective_mse(ind);
                        if (snap_quadratic) rebuild_snap_state();
                    }
                }
            }
            
            // 6c. Output bias snapping - using cached node outputs (no graph re-eval)
            {
                double bias = ind.output_bias;
                if (std::abs(bias) > 1e-6) {
                    const double snap_bias_values[] = {
                        0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0,
                        -0.25, -0.5, -0.75, -1.0, -1.5, -2.0, -3.0, -4.0, -5.0,
                        kPi, -kPi, kE, -kE
                    };
                    const int n_snap_b = sizeof(snap_bias_values) / sizeof(snap_bias_values[0]);
                    
                    double best_snap_b = bias;
                    double best_snap_mse = snap_baseline_mse;
                    
                    for (int si = 0; si < n_snap_b; ++si) {
                        double candidate = snap_bias_values[si];
                        if (std::abs(bias - candidate) > 0.5) continue;
                        
                        ind.output_bias = candidate;
                        double trial_mse = trial_mse_for(-1, candidate, bias);

                        // §3.242: see weight-snapping note above.
                        if (trial_mse < snap_baseline_mse * 1.02 + 1e-8 && trial_mse < best_snap_mse) {
                            best_snap_b = candidate;
                            best_snap_mse = trial_mse;
                        }
                    }
                    // Also try nearest integer
                    double nearest_int = std::round(bias);
                    if (std::abs(bias - nearest_int) <= 0.3) {
                        ind.output_bias = nearest_int;
                        double trial_mse = trial_mse_for(-1, nearest_int, bias);
                        if (trial_mse < snap_baseline_mse * 1.02 + 1e-8 && trial_mse < best_snap_mse) {
                            best_snap_b = nearest_int;
                            best_snap_mse = trial_mse;
                        }
                    }
                    
                    // P-76: the trial loop leaves ind.output_bias on the last
                    // candidate; restore the accepted value (best_snap_b is the
                    // original bias when nothing improved) so a rejected snap
                    // never mutates the graph.
                    ind.output_bias = best_snap_b;
                    if (best_snap_b != bias) {
                        snapped_b = true;
                        snapped_b_val = best_snap_b;
                        evaluate_fitness_with_penalty(ind, X_, y_, n_samples);
                        snap_baseline_mse = objective_mse(ind);
                        if (snap_quadratic) rebuild_snap_state();
                    }
                }
            }

            // Final Ridge refit after all snapping
            if (!ind.nodes.empty()) {
                std::vector<Eigen::ArrayXd> final_cache;
                evaluate_graph(ind, X_, n_samples, final_cache);
                solve_output_weights(ind, final_cache);
            }

            // §3.244: the refit above can drift explicitly-snapped
            // coefficients away from their accepted clean values. Restore
            // drifted snaps when fidelity costs ~nothing (within 0.5%),
            // otherwise keep the refit.
            {
                IndividualGraph post_refit = ind;
                bool restored_any = false;
                for (size_t i = 0; i < snapped_w.size() && i < ind.output_weights.size(); ++i) {
                    if (!snapped_w[i]) continue;
                    double acc = snapped_w_val[i];
                    double tol = std::max(1e-9, 1e-3 * std::abs(acc));
                    if (std::abs(ind.output_weights[i] - acc) > tol) {
                        ind.output_weights[i] = acc;
                        restored_any = true;
                    }
                }
                if (snapped_b) {
                    double tol = std::max(1e-9, 1e-3 * std::abs(snapped_b_val));
                    if (std::abs(ind.output_bias - snapped_b_val) > tol) {
                        ind.output_bias = snapped_b_val;
                        restored_any = true;
                    }
                }
                if (restored_any) {
                    evaluate_fitness_with_penalty(ind, X_, y_, n_samples);
                    evaluate_fitness_with_penalty(post_refit, X_, y_, n_samples);
                    double m_restored = objective_mse(ind);
                    double m_refit = objective_mse(post_refit);
                    if (!(m_restored <= m_refit * 1.005 + 1e-9)) {
                        ind = post_refit;
                    }
                }
            }
        }

        // Final inner param refinement on the clean graph.
        // §3.245: refinement runs after gated snapping without a global
        // acceptance check — gate it: revert when the combined change
        // worsens the snapped-state objective beyond numerical noise.
        {
            IndividualGraph pre_refine = ind;
            double mse_before = objective_mse(ind);
            refine_inner_params(ind);
            evaluate_fitness_with_penalty(ind, X_, y_, n_samples);
            double mse_after = objective_mse(ind);
            if (!(mse_after <= mse_before * 1.0 + 1e-9)) {
                ind = pre_refine;
            }
        }
    }

    // -- P5: NSGA-II Non-Dominated Sort ------------------------------------
    // Assigns pareto_rank to each individual in the population.
    // Objectives: minimize raw_mse, minimize complexity(), minimize age (AFPO).
    void non_dominated_sort(std::vector<IndividualGraph>& pop) {
        int n = static_cast<int>(pop.size());
        if (n == 0) return;

        // domination_count[i] = how many solutions dominate i
        std::vector<int> domination_count(n, 0);
        // dominated_set[i] = list of solutions that i dominates
        std::vector<std::vector<int>> dominated_set(n);

        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                // 3-objective dominance: minimize raw_mse, complexity, age
                // §3.102: non-finite raw_mse never earns rank 0 on
                // complexity/age alone; use (is_finite, mse) as the key.
                double mse_i = pop[i].raw_mse, mse_j = pop[j].raw_mse;
                const bool fin_i = std::isfinite(mse_i);
                const bool fin_j = std::isfinite(mse_j);
                int comp_i = pop[i].active_complexity(), comp_j = pop[j].active_complexity();
                int age_i = pop[i].age, age_j = pop[j].age;

                bool i_leq_j;
                bool i_lt_j;
                bool j_leq_i;
                bool j_lt_i;
                if (fin_i && fin_j) {
                    i_leq_j = (mse_i <= mse_j) && (comp_i <= comp_j) && (age_i <= age_j);
                    i_lt_j  = (mse_i < mse_j) || (comp_i < comp_j) || (age_i < age_j);
                    j_leq_i = (mse_j <= mse_i) && (comp_j <= comp_i) && (age_j <= age_i);
                    j_lt_i  = (mse_j < mse_i) || (comp_j < comp_i) || (age_j < age_i);
                } else if (fin_i && !fin_j) {
                    // Finite always dominates non-finite (strict on mse).
                    i_leq_j = true; i_lt_j = true;
                    j_leq_i = false; j_lt_i = false;
                } else if (!fin_i && fin_j) {
                    i_leq_j = false; i_lt_j = false;
                    j_leq_i = true; j_lt_i = true;
                } else {
                    // Both non-finite: neither dominates on mse; fall back to
                    // complexity/age only so invalid models cannot reach rank 0
                    // unless nothing finite exists, and crowding keeps them grouped.
                    i_leq_j = (comp_i <= comp_j) && (age_i <= age_j);
                    i_lt_j  = (comp_i < comp_j) || (age_i < age_j);
                    j_leq_i = (comp_j <= comp_i) && (age_j <= age_i);
                    j_lt_i  = (comp_j < comp_i) || (age_j < age_i);
                    // Demote both: require strict finite win for rank 0.
                    // Handled by rank reassignment below; keep pairwise neutral
                    // when equal so they share the worst front.
                }
                bool i_dom_j = i_leq_j && i_lt_j;
                
                bool j_dom_i = j_leq_i && j_lt_i;

                if (i_dom_j) {
                    dominated_set[i].push_back(j);
                    domination_count[j]++;
                } else if (j_dom_i) {
                    dominated_set[j].push_back(i);
                    domination_count[i]++;
                }
            }
        }

        // Assign ranks front-by-front
        std::vector<int> current_front;
        for (int i = 0; i < n; ++i) {
            if (domination_count[i] == 0) {
                pop[i].pareto_rank = 0;
                current_front.push_back(i);
            }
        }

        int rank = 0;
        while (!current_front.empty()) {
            std::vector<int> next_front;
            for (int i : current_front) {
                for (int j : dominated_set[i]) {
                    domination_count[j]--;
                    if (domination_count[j] == 0) {
                        pop[j].pareto_rank = rank + 1;
                        next_front.push_back(j);
                    }
                }
            }
            rank++;
            current_front = std::move(next_front);
        }
    }

    // -- P5: Crowding Distance Assignment ----------------------------------
    // Assigns crowding_distance to individuals within the same Pareto front.
    // 3 objectives: raw_mse, complexity, age (AFPO).
    void crowding_distance_assignment(std::vector<IndividualGraph*>& front) {
        if (front.empty()) return;
        std::vector<double> mse(front.size());
        std::vector<double> complexity(front.size());
        std::vector<double> age(front.size());
        for (size_t i = 0; i < front.size(); ++i) {
            mse[i] = front[i]->raw_mse;
            complexity[i] = static_cast<double>(front[i]->active_complexity());
            age[i] = static_cast<double>(front[i]->age);
        }
        const std::vector<double> distances =
            robust_crowding_distances(mse, complexity, age);
        for (size_t i = 0; i < front.size(); ++i) {
            front[i]->crowding_distance = distances[i];
        }
    }

    // -- P5: NSGA-II Selection --------------------------------------------─
    // Select pop_size individuals from a combined pool using NSGA-II ranking.
    std::vector<IndividualGraph> nsga2_select(std::vector<IndividualGraph>& combined, int target_size) {
        non_dominated_sort(combined);

        // Group by rank
        int max_rank = 0;
        for (auto& ind : combined) max_rank = std::max(max_rank, ind.pareto_rank);

        std::vector<IndividualGraph> selected;
        selected.reserve(target_size);

        for (int r = 0; r <= max_rank && static_cast<int>(selected.size()) < target_size; ++r) {
            std::vector<IndividualGraph*> front;
            for (auto& ind : combined) {
                if (ind.pareto_rank == r) front.push_back(&ind);
            }
            crowding_distance_assignment(front);

            // Sort this front by crowding distance (descending)
            std::sort(front.begin(), front.end(),
                      [](const IndividualGraph* a, const IndividualGraph* b) {
                          return a->crowding_distance > b->crowding_distance;
                      });

            for (auto* ind : front) {
                if (static_cast<int>(selected.size()) >= target_size) break;
                selected.push_back(*ind);
            }
        }

        return selected;
    }

    // -- P6: Single-generation evolution step (for island model) ----------─
    // -- P6: Single-generation evolution step (used by island model and run()) ---
    void evolve_one_generation(int gen) {
        evaluate_population();
        trace_event("generation.post_eval", gen);

        bool in_topology_phase = config_.use_staged_schedule && (gen < config_.topology_phase_generations);
        double scheduled_mutation_rate = current_structural_mutation_rate_;
        if (in_topology_phase) {
            scheduled_mutation_rate = std::min(1.0, current_structural_mutation_rate_ * config_.topology_phase_mutation_boost);
        }

        // P5: NSGA-II selection or standard sort
        if (config_.use_nsga2) {
            // Create offspring pool
            std::vector<IndividualGraph> combined;
            combined.reserve(population_.size() + static_cast<size_t>(config_.pop_size));
            for (auto& ind : population_) {
                ind.age++;  // AFPO: existing population ages
                combined.push_back(ind);
            }

            std::uniform_int_distribution<int> p_dist(0, std::max(0, static_cast<int>(population_.size()) - 1));
            std::uniform_real_distribution<double> co(0.0, 1.0);
            const double macro_rate = std::clamp(config_.macro_mutation_rate, 0.0, 0.9);

            for (int i = 0; i < config_.pop_size; ++i) {
                // §3.257: stop reproducing once the run budget is spent;
                // nsga2_select below still gets a valid (smaller) pool.
                if ((i & 7) == 7 && deadline_exceeded()) {
                    deadline_truncated_children_ += config_.pop_size - i;
                    break;
                }
                IndividualGraph child;
                double roll = co(rng_);
                if (roll < macro_rate) {
                    child = macro_mutate(population_[p_dist(rng_)]);
                } else if (config_.elite_size >= 2 && roll < macro_rate + config_.crossover_rate) {
                    int p1 = p_dist(rng_), p2 = p_dist(rng_);
                    while (p2 == p1) p2 = p_dist(rng_);
                    child = crossover_with_retry(population_[p1], population_[p2], 3);
                    if (last_crossover_valid_) {
                        child = mutate_lamarckian(child, scheduled_mutation_rate * 0.3);
                    } else {
                        // §3.418: no valid graft survived the retries. Do not
                        // let the returned parent-A clone enter as an offspring;
                        // run a full-rate mutation of parent A instead.
                        ++crossover_fallback_mutations_;
                        child = mutate_lamarckian(population_[p1], scheduled_mutation_rate);
                    }
                } else {
                    child = mutate_lamarckian(population_[p_dist(rng_)], scheduled_mutation_rate);
                }
                child.age = 0;  // AFPO: new children start young

                bool do_refine = in_topology_phase
                    ? (gen % config_.topology_refine_interval == 0)
                    : (gen % 5 == 0);
                if (do_refine) {
                    refine_constants(child);
                } else {
                    evaluate_fitness_with_penalty(child, X_, y_, static_cast<int>(y_.size()));
                }
                combined.push_back(std::move(child));
            }

            // NSGA-II selection from combined pool
            population_ = nsga2_select(combined, config_.pop_size);

            // Track best (fitness primary, raw_mse secondary)
            for (auto& ind : population_) {
                consider_champion(ind);
            }

            if (gen % 10 == 9) {
                for (int i = 0; i < std::min(5, config_.elite_size) && i < static_cast<int>(population_.size()); ++i) {
                    refine_inner_params(population_[i]);
                }
            }

            trace_event("generation.post_reproduce", gen);
            return;
        }

        // Standard single-objective sort (raw_mse tie-break)
        std::sort(population_.begin(), population_.end(),
                  [](const IndividualGraph& a, const IndividualGraph& b) {
                      return is_better_champion(a, b);
                  });

        // Track best (fitness primary, raw_mse secondary)
        if (!population_.empty()) {
            consider_champion(population_[0]);
        }

        // Dynamic mutation decay based on plateauing
        if (best_overall_.fitness >= best_mse_history_ * 0.99) {
            plateau_counter_++;
        } else {
            plateau_counter_ = 0;
            best_mse_history_ = best_overall_.fitness;
            // §3.425: recovery event — improvement resumed, so restore the
            // configured baseline rate. Without this, a restart-elevated
            // rate (or plateau-decayed rate) persists for the rest of the
            // run even after the search recovers.
            current_structural_mutation_rate_ = config_.mutation_rate_structural;
        }

        if (plateau_counter_ > 50) {
            current_structural_mutation_rate_ = std::max(0.05, current_structural_mutation_rate_ * 0.9);
            plateau_counter_ = 0;
        }

        recent_best_.push_back(best_overall_.fitness);
        if (recent_best_.size() > static_cast<size_t>(config_.stagnation_window)) {
            recent_best_.erase(recent_best_.begin());
        }

        bool should_restart = false;
        if (config_.use_adaptive_restart && recent_best_.size() >= static_cast<size_t>(config_.stagnation_window)) {
            double window_improvement = recent_best_.front() - recent_best_.back();
            double diversity = population_diversity_ratio(population_);
            should_restart = (window_improvement < config_.stagnation_min_improvement) && (diversity < config_.diversity_floor);
        }

        // Create next generation
        std::vector<IndividualGraph> next_gen;
        next_gen.reserve(config_.pop_size);

        // Elitism ensures top survivors pass verbatim (age incremented)
        int elite_count = std::min(config_.elite_size, static_cast<int>(population_.size()));
        for (int i = 0; i < elite_count; ++i) {
            IndividualGraph elite = population_[i];
            elite.age++;  // AFPO: survivors age
            next_gen.push_back(std::move(elite));
        }

        int num_explorers = static_cast<int>(config_.pop_size * config_.explorer_fraction);
        int main_pop_target = std::max(elite_count, config_.pop_size - num_explorers);
        // §3.426: record the effective split (diagnostics, no behavior change).
        last_num_explorers_ = num_explorers;
        last_main_pop_target_ = main_pop_target;
        last_main_population_elites_only_ = (main_pop_target <= elite_count);

        std::uniform_int_distribution<int> parent_dist(0, std::max(0, elite_count - 1));
        std::uniform_real_distribution<double> coin(0.0, 1.0);
        const double macro_rate = std::clamp(config_.macro_mutation_rate, 0.0, 0.9);

        // Fill remainder of main population with crossover + mutated offspring
        while (static_cast<int>(next_gen.size()) < main_pop_target) {
            // §3.257: deadline-aware reproduction.
            if (deadline_exceeded()) {
                deadline_truncated_children_ +=
                    main_pop_target - static_cast<int>(next_gen.size());
                break;
            }
            IndividualGraph child;
            double roll = coin(rng_);

            if (roll < macro_rate) {
                int parent_idx = parent_dist(rng_);
                child = macro_mutate(population_[parent_idx]);
            } else if (elite_count >= 2 && roll < macro_rate + config_.crossover_rate) {
                int p1 = parent_dist(rng_);
                int p2 = parent_dist(rng_);
                while (p2 == p1) p2 = parent_dist(rng_);
                child = crossover_with_retry(population_[p1], population_[p2], 3);
                if (last_crossover_valid_) {
                    child = mutate_lamarckian(child, scheduled_mutation_rate * 0.3);
                } else {
                    // §3.418: same fallback as the main loop — a failed graft
                    // must not re-enter the pool as an unmutated parent clone.
                    ++crossover_fallback_mutations_;
                    child = mutate_lamarckian(population_[p1], scheduled_mutation_rate);
                }
            } else {
                int parent_idx = tournament_select();
                child = mutate_lamarckian(population_[parent_idx], scheduled_mutation_rate);
            }

            child.age = 0;  // AFPO: new children start young

            bool do_refine = in_topology_phase
                ? (gen % config_.topology_refine_interval == 0)
                : (gen % 5 == 0);
            if (do_refine) {
                refine_constants(child);
            } else {
                evaluate_fitness_with_penalty(child, X_, y_, static_cast<int>(y_.size()));
            }
            next_gen.push_back(std::move(child));
        }

        // Fill explorer population
        while (static_cast<int>(next_gen.size()) < config_.pop_size) {
            if (deadline_exceeded()) {
                deadline_truncated_children_ +=
                    config_.pop_size - static_cast<int>(next_gen.size());
                break;
            }
            int parent_idx = tournament_select();
            double explorer_rate = std::min(1.0, scheduled_mutation_rate * config_.explorer_mutation_multiplier);
            IndividualGraph explorer;
            if (coin(rng_) < 0.2) {
                explorer = macro_mutate(population_[parent_idx]);
            } else {
                explorer = mutate_lamarckian(population_[parent_idx], explorer_rate);
            }
            explorer.age = 0;  // AFPO: explorers start young
            if (gen % 10 == 0) {
                refine_constants(explorer);
            } else {
                evaluate_fitness_with_penalty(explorer, X_, y_, static_cast<int>(y_.size()));
            }
            next_gen.push_back(std::move(explorer));
        }

        population_ = std::move(next_gen);

        if (should_restart) {
            inject_restarts(population_);
            current_structural_mutation_rate_ = std::min(1.0, current_structural_mutation_rate_ * config_.post_restart_mutation_boost);
            trace_event("population.restart", gen);
        }

        // Periodic inner-param refinement on top elite only (every 10 gens)
        if (gen % 10 == 9) {
            for (int i = 0; i < std::min(5, config_.elite_size) && i < static_cast<int>(population_.size()); ++i) {
                refine_inner_params(population_[i]);
            }
        }

        trace_event("generation.post_reproduce", gen);
    }

    // -- P7: Dimensional Analysis Penalty ----------------------------------
    double dimensional_penalty(const IndividualGraph& graph) {
        if (config_.input_units.empty()) return 0.0;

        int n_dims = static_cast<int>(config_.input_units[0].size());
        int n_nodes = static_cast<int>(graph.nodes.size());
        // P-44: one flat contiguous buffer instead of n_nodes separate
        // vector<double>s. The old form paid n_nodes heap allocations (plus a
        // temporary per unary/binary node) on every fitness evaluation, which
        // is pure allocator traffic for a value that is immediately discarded.
        std::vector<double> units_flat(
            static_cast<std::size_t>(n_nodes) * static_cast<std::size_t>(n_dims), 0.0);
        auto U = [&](int node_i, int d) -> double& {
            return units_flat[static_cast<std::size_t>(node_i) * static_cast<std::size_t>(n_dims)
                              + static_cast<std::size_t>(d)];
        };

        // Propagate units bottom-up
        for (int i = 0; i < n_nodes; ++i) {
            const auto& node = graph.nodes[i];
            switch (node.type) {
                case NodeType::Input:
                    if (node.feature_idx < static_cast<int>(config_.input_units.size())) {
                        const auto& src = config_.input_units[node.feature_idx];
                        for (int d = 0; d < n_dims; ++d) U(i, d) = src[d];
                    }
                    break;
                case NodeType::Constant:
                    // Constants are dimensionless
                    break;
                case NodeType::Unary: {
                    const bool child_ok = node.left_child >= 0 && node.left_child < n_nodes;
                    const int child_u = child_ok ? node.left_child : -1;

                    if (node.unary_op == UnaryOp::Power || node.unary_op == UnaryOp::IntPow) {
                        // x^p: multiply units by p.
                        // M-146: a variable exponent never reaches this branch —
                        // the seed builder desugars x^y into sign/exp/log/div
                        // nodes, each handled generically below (a dimensioned
                        // base is penalized via the log-child rule; exp forces
                        // a dimensionless argument). Incidental, not explicit:
                        // a dedicated var-power unit rule is deferred.
                        double exp_val = node.p;
                        if (node.unary_op == UnaryOp::IntPow) {
                            exp_val = static_cast<double>(std::clamp(static_cast<int>(std::round(node.p)), 2, 6));
                        }
                        for (int d = 0; d < n_dims; ++d)
                            U(i, d) = (child_u >= 0 ? U(child_u, d) : 0.0) * exp_val;
                    } else if (node.unary_op == UnaryOp::Abs) {
                        // abs(x) preserves units of x
                        if (child_u >= 0) {
                            for (int d = 0; d < n_dims; ++d) U(i, d) = U(child_u, d);
                        }
                    } else {
                        // sin, exp, log: argument must be dimensionless
                        // Result is dimensionless too
                        // Penalty for non-zero child units
                        // (units stay as zero - result is dimensionless)
                    }
                    break;
                }
                case NodeType::Binary: {
                    const int left_u = (node.left_child >= 0 && node.left_child < n_nodes)
                        ? node.left_child : -1;
                    const int right_u = (node.right_child >= 0 && node.right_child < n_nodes)
                        ? node.right_child : -1;

                    if (node.binary_op == BinaryOp::Arithmetic) {
                        // §3.105: soft Arithmetic blends +,-,*,soft-div; the old
                        // beta<1.5 test lumped every non-add blend into
                        // multiplication and left divide unrepresentable.
                        // Propagate units of the NEAREST discrete mode under
                        // the same distance metric as arithmetic_soft_weights.
                        // 0=add 1=mul 2=div 3=sub.
                        // §3.201: display text is always discrete, and seeded
                        // graphs use discrete forms (additive terms are
                        // weight-combined with no soft gate, mul seeds at
                        // exact mode (2,1), division seeds hard Division) —
                        // identical to the Python text-side propagation in
                        // _infer_formula_units. Near-soft gates have no text
                        // form, so no observable divergence remains.
                        const double d_add = (node.beta - 1.0) * (node.beta - 1.0) + (node.gamma - 1.0) * (node.gamma - 1.0);
                        const double d_mul = (node.beta - 2.0) * (node.beta - 2.0) + (node.gamma - 1.0) * (node.gamma - 1.0);
                        const double d_div = (node.beta - 2.0) * (node.beta - 2.0) + (node.gamma + 1.0) * (node.gamma + 1.0);
                        const double d_sub = (node.beta - 1.0) * (node.beta - 1.0) + (node.gamma + 1.0) * (node.gamma + 1.0);
                        int mode = 0;
                        double best = d_add;
                        if (d_mul < best) { best = d_mul; mode = 1; }
                        if (d_div < best) { best = d_div; mode = 2; }
                        if (d_sub < best) { best = d_sub; mode = 3; }
                        if (mode == 0 || mode == 3) {
                            // Addition/subtraction: units must match, result = same
                            if (left_u >= 0) {
                                for (int d = 0; d < n_dims; ++d) U(i, d) = U(left_u, d);
                            }
                        } else if (mode == 1) {
                            // Multiplication: add exponents
                            for (int d = 0; d < n_dims; ++d) {
                                U(i, d) = (left_u >= 0 ? U(left_u, d) : 0.0)
                                    + (right_u >= 0 ? U(right_u, d) : 0.0);
                            }
                        } else {
                            // Soft-division x/sqrt(1+y^2): units of x minus
                            // units of a dimensionless-bounded scale; to first
                            // order this is division-like. Represent as
                            // left - right (exact for the hard-div limit).
                            for (int d = 0; d < n_dims; ++d) {
                                U(i, d) = (left_u >= 0 ? U(left_u, d) : 0.0)
                                    - (right_u >= 0 ? U(right_u, d) : 0.0);
                            }
                        }
                    } else if (node.binary_op == BinaryOp::Division) {
                        // Division: subtract exponents
                        for (int d = 0; d < n_dims; ++d) {
                            U(i, d) = (left_u >= 0 ? U(left_u, d) : 0.0)
                                - (right_u >= 0 ? U(right_u, d) : 0.0);
                        }
                    } else {
                        // Aggregation keeps units
                        if (left_u >= 0) {
                            for (int d = 0; d < n_dims; ++d) U(i, d) = U(left_u, d);
                        }
                    }
                    break;
                }
            }
        }

        // Compute penalty as sum of squared unit mismatches
        double penalty = 0.0;
        for (int i = 0; i < n_nodes; ++i) {
            const auto& node = graph.nodes[i];
            if (node.type == NodeType::Unary && node.unary_op != UnaryOp::Power && node.unary_op != UnaryOp::IntPow && node.unary_op != UnaryOp::Abs) {
                // sin/exp/log argument must be dimensionless.
                // §3.106 note: omega/phi carry no unit metadata in this
                // representation (treated as dimensionless tuning constants),
                // so enforcement is via the child's units: any dimensioned
                // argument is penalized regardless of omega/phi values.
                if (node.left_child >= 0 && node.left_child < n_nodes) {
                    for (int d = 0; d < n_dims; ++d) {
                        const double cu = U(node.left_child, d);
                        penalty += cu * cu;
                    }
                }
            }
            if (node.type == NodeType::Binary && node.binary_op == BinaryOp::Arithmetic) {
                // Addition/subtraction: left and right units must match.
                // §3.105: cover the sub-like blend corner too, matching the
                // nearest-mode propagation above (old code checked add only).
                const double d_add = (node.beta - 1.0) * (node.beta - 1.0) + (node.gamma - 1.0) * (node.gamma - 1.0);
                const double d_sub = (node.beta - 1.0) * (node.beta - 1.0) + (node.gamma + 1.0) * (node.gamma + 1.0);
                const double d_mul = (node.beta - 2.0) * (node.beta - 2.0) + (node.gamma - 1.0) * (node.gamma - 1.0);
                const double d_div = (node.beta - 2.0) * (node.beta - 2.0) + (node.gamma + 1.0) * (node.gamma + 1.0);
                const double m = std::min(std::min(d_add, d_sub), std::min(d_mul, d_div));
                const bool is_add_sub = (m == d_add) || (m == d_sub);
                if (is_add_sub) {
                    if (node.left_child >= 0 && node.right_child >= 0 &&
                        node.left_child < n_nodes && node.right_child < n_nodes) {
                        for (int d = 0; d < n_dims; ++d) {
                            const double diff = U(node.left_child, d) - U(node.right_child, d);
                            penalty += diff * diff;
                        }
                    }
                }
            }
        }

        // Output unit check: every term contributing to the weighted sum must
        // carry the target units. §3.107: use the same kOutputWeightActive
        // threshold as evaluation (the old 1e-4 let sub-threshold-but-live
        // terms escape), and check the bias too (dimensionless constant —
        // penalized whenever the target has units).
        if (!config_.output_units.empty()) {
            // Check each active node's units against output units
            for (int i = 0; i < n_nodes && i < static_cast<int>(graph.output_weights.size()); ++i) {
                if (std::abs(graph.output_weights[i]) > kOutputWeightActive) {
                    for (int d = 0; d < n_dims && d < static_cast<int>(config_.output_units.size()); ++d) {
                        const double diff = U(i, d) - config_.output_units[d];
                        penalty += diff * diff;
                    }
                }
            }
            if (std::abs(graph.output_bias) > kOutputWeightActive) {
                for (int d = 0; d < n_dims && d < static_cast<int>(config_.output_units.size()); ++d) {
                    double diff = config_.output_units[d];
                    penalty += diff * diff;
                }
            }
        }

        return penalty;
    }
};

} // namespace sr
