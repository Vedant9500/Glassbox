// Glassbox SR pybind11 module (_core).
#include "ast.h"
#include "eval.h"
#include "evolution.h"
#include "formula_parser.h"
#include "refine.h"
#include "simplify.h"
#include "simplify_advanced.h"

#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <omp.h>

#include <Eigen/Dense>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;


namespace {

struct ExactEvalFrame {
    const sr::ParseNode* node;
    bool expanded;
};

}  // namespace

// P-90 / §3.406: exact evaluator workspace. The old recursive form allocated a
// fresh Eigen array for every parse node on every call (and re-evaluated shared
// DAG nodes once per parent). This iterative post-order walk keeps one array
// per unique node in a thread-local arena, so repeated scoring reuses buffers
// instead of paying O(nodes x samples) allocation traffic per formula.
static Eigen::ArrayXd evaluate_parse_node_exact(
    const std::shared_ptr<sr::ParseNode>& root,
    const std::vector<Eigen::ArrayXd>& X,
    int num_samples
) {
    if (!root) return Eigen::ArrayXd::Zero(num_samples);

    thread_local std::vector<Eigen::ArrayXd> arena;
    thread_local std::vector<const sr::ParseNode*> postorder;
    thread_local std::vector<ExactEvalFrame> stack;
    thread_local std::unordered_set<const sr::ParseNode*> scheduled;
    thread_local std::unordered_map<const sr::ParseNode*, int> slot_of;

    postorder.clear();
    stack.clear();
    scheduled.clear();
    slot_of.clear();

    // Build a post-order list of unique nodes (children always precede their
    // parent). Right is pushed first so the left subtree is emitted first,
    // matching the previous recursion order for path-dependent side effects
    // (there are none today, but the order is part of the observable parse).
    stack.push_back({root.get(), false});
    while (!stack.empty()) {
        ExactEvalFrame frame = stack.back();
        if (frame.node == nullptr) {
            stack.pop_back();
            continue;
        }
        if (!frame.expanded) {
            if (!scheduled.insert(frame.node).second) {
                stack.pop_back();  // shared subexpression already scheduled
                continue;
            }
            stack.back().expanded = true;
            if (frame.node->right) stack.push_back({frame.node->right.get(), false});
            if (frame.node->left) stack.push_back({frame.node->left.get(), false});
        } else {
            postorder.push_back(frame.node);
            stack.pop_back();
        }
    }

    int slot = 0;
    for (const sr::ParseNode* p : postorder) {
        const sr::ParseNode& node = *p;
        if (slot >= static_cast<int>(arena.size())) arena.emplace_back();
        Eigen::ArrayXd& out = arena[static_cast<size_t>(slot)];

        auto child_ptr = [&](const std::shared_ptr<sr::ParseNode>& c) -> const Eigen::ArrayXd* {
            if (!c) return nullptr;
            auto it = slot_of.find(c.get());
            return (it == slot_of.end()) ? nullptr : &arena[static_cast<size_t>(it->second)];
        };
        const Eigen::ArrayXd* left_ptr = child_ptr(node.left);
        const Eigen::ArrayXd* right_ptr = child_ptr(node.right);
        Eigen::ArrayXd zero_child;
        auto child = [&](const Eigen::ArrayXd* c) -> const Eigen::ArrayXd& {
            if (c) return *c;
            if (zero_child.size() != num_samples) {
                zero_child = Eigen::ArrayXd::Zero(num_samples);
            }
            return zero_child;
        };

        switch (node.type) {
            case sr::ParseNodeType::Input:
                if (node.feature_idx >= 0 && node.feature_idx < static_cast<int>(X.size())) {
                    out = X[node.feature_idx];
                } else {
                    throw std::runtime_error("feature_index_out_of_range");
                }
                break;
            case sr::ParseNodeType::Constant:
                out = Eigen::ArrayXd::Constant(num_samples, node.value);
                break;
            case sr::ParseNodeType::Add:
                out = child(left_ptr) + child(right_ptr);
                break;
            case sr::ParseNodeType::Sub:
                out = child(left_ptr) - child(right_ptr);
                break;
            case sr::ParseNodeType::Mul:
                out = child(left_ptr) * child(right_ptr);
                break;
            case sr::ParseNodeType::Div: {
                // S5-10: protected division (match graph Division spirit).
                // Bare left/right produced Inf/NaN near zeros and desynced
                // ranking from soft search eval. Keep a small eps so normal
                // denominators stay exact.
                const Eigen::ArrayXd& l = child(left_ptr);
                const Eigen::ArrayXd& r = child(right_ptr);
                constexpr double kDivEps = 1e-12;
                out = l * r.sign() / (r.abs() + kDivEps);
                break;
            }
            case sr::ParseNodeType::Pow: {
                // §3.1/§3.8: exact eval now uses the same canonical power
                // contract as the graph path (parity tol 1e-9, eps 1e-10), so
                // one formula cannot score differently per path. Variable
                // exponents apply the same per-element parity blend.
                const Eigen::ArrayXd& base = child(left_ptr);
                const Eigen::ArrayXd& exp_arr = child(right_ptr);
                bool constant_exp = num_samples > 0 && exp_arr.size() == num_samples
                    && (exp_arr - exp_arr(0)).abs().maxCoeff() < 1e-12;
                if (constant_exp) {
                    out = sr::canonical_signed_power(base, exp_arr(0));
                } else {
                    out.resize(num_samples);
                    for (int i = 0; i < num_samples; ++i) {
                        double b = base(i);
                        double p = exp_arr(i);
                        if (!std::isfinite(b) || !std::isfinite(p)) {
                            out(i) = std::numeric_limits<double>::quiet_NaN();
                            continue;
                        }
                        double abs_pow = std::pow(std::abs(b) + sr::kPowerEps, p);
                        // §3.331: branch (not blend) to avoid 0*inf = NaN on
                        // overflow for even exponents.
                        out(i) = (sr::power_sign_blend(p) >= 0.5)
                            ? abs_pow
                            : std::copysign(abs_pow, b);
                    }
                }
                // §3.331: same output cap as unary Power so the two paths
                // cannot diverge on overflow.
                out = out.max(-1e8).min(1e8);
                break;
            }
            case sr::ParseNodeType::Sin:
                out = child(left_ptr).sin();
                break;
            case sr::ParseNodeType::Cos:
                out = child(left_ptr).cos();
                break;
            case sr::ParseNodeType::Exp:
                // S5-10 dual-domain note: exact path clamps the *argument* to
                // +/-500; graph eval clamps the *output* of exp to +/-1e6.
                // Prefer graph scorer for ranking (S5-2); this path remains
                // for display/exact diagnostics.
                out = child(left_ptr).min(500.0).max(-500.0).exp();
                break;
            case sr::ParseNodeType::Log:
                out = (child(left_ptr).abs() + 1e-300).log();
                break;
            case sr::ParseNodeType::Abs:
                out = child(left_ptr).abs();
                break;
            case sr::ParseNodeType::Sqrt:
                out = child(left_ptr).max(0.0).sqrt();
                break;
            case sr::ParseNodeType::Sign:
                // §3.367: exact sign of the evaluated argument.
                out = child(left_ptr).sign();
                break;
            default:
                // §3.429: an unhandled node type must not silently reuse the
                // stale arena buffer from a previous formula. Fail loudly as
                // NaN (the caller treats it as an invalid score) if the enum
                // grows without this switch being updated.
                out = Eigen::ArrayXd::Constant(
                    num_samples, std::numeric_limits<double>::quiet_NaN());
                break;
        }

        slot_of.emplace(p, slot);
        ++slot;
    }

    Eigen::ArrayXd result = arena[static_cast<size_t>(slot_of.at(root.get()))];
    // Bound workspace retention: keep buffers around the last formula's size,
    // release slots a single large formula left behind.
    if (static_cast<int>(arena.size()) > 128 && static_cast<int>(arena.size()) > 2 * slot) {
        arena.resize(static_cast<size_t>(slot));
    }
    return result;
}

static std::shared_ptr<sr::ParseNode> parse_formula_exact(const std::string& formula) {
    std::string norm = sr::normalize_formula_string(formula);
    auto tokens = sr::tokenize(norm);
    sr::Parser parser(tokens);
    return parser.parse();
}


// Shared optional 1D weight loader (S5-9). Empty => unweighted / uniform.
// length_msg distinguishes "match y" vs "match y split" error text.
static Eigen::ArrayXd load_optional_weights(
    const py::object& weights_obj,
    int n,
    const char* name,
    const char* length_msg = " must be 1D with length matching y"
) {
    if (weights_obj.is_none()) {
        return Eigen::ArrayXd();
    }
    auto arr = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(weights_obj);
    if (!arr) {
        throw std::runtime_error(std::string(name) + " must be convertible to float64 array");
    }
    auto buf = arr.request();
    if (buf.ndim != 1 || static_cast<int>(buf.size) != n) {
        throw std::runtime_error(std::string(name) + length_msg);
    }
    Eigen::Map<Eigen::ArrayXd> mapped(static_cast<double*>(buf.ptr), n);
    Eigen::ArrayXd w = mapped;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(w(i)) || w(i) < 0.0) {
            throw std::runtime_error(std::string(name) + " must be finite and non-negative");
        }
    }
    double total = w.sum();
    if (!(total > 0.0) || !std::isfinite(total)) {
        throw std::runtime_error(std::string(name) + " must have positive total weight");
    }
    return w;
}

static Eigen::VectorXd load_optional_vector_weights(
    const py::object& weights_obj, int n, const char* name) {
    Eigen::ArrayXd a = load_optional_weights(weights_obj, n, name);
    if (a.size() == 0) return Eigen::VectorXd();
    return a.matrix();
}

// Ensure float64 C-contiguous array (consistent NumPy intake).
static py::array_t<double> ensure_f64_c(const py::object& obj) {
    auto arr = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(obj);
    if (!arr) {
        throw std::runtime_error("array must be convertible to float64");
    }
    return arr;
}

static double weighted_mean(const Eigen::ArrayXd& v, const Eigen::ArrayXd& w, double w_sum) {
    return (w * v).sum() / w_sum;
}

static double weighted_mse(const Eigen::ArrayXd& err, const Eigen::ArrayXd& w, double w_sum) {
    return (w * err.square()).sum() / w_sum;
}

static double unweighted_mse(const Eigen::ArrayXd& err) {
    return err.square().mean();
}

static py::list score_formula_candidates_cpp(
    py::list formulas_py,
    py::array_t<double> X_fit_array,
    py::array_t<double> y_fit_array,
    py::array_t<double> X_val_array,
    py::array_t<double> y_val_array,
    int num_threads = -1,
    py::object fit_weights_obj = py::none(),
    py::object val_weights_obj = py::none()
) {
    auto X_fit_contig = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(X_fit_array);
    auto y_fit_contig = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(y_fit_array);
    auto X_val_contig = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(X_val_array);
    auto y_val_contig = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(y_val_array);
    if (!X_fit_contig || !y_fit_contig || !X_val_contig || !y_val_contig) {
        throw std::runtime_error("score_formula_candidates expects contiguous float64 arrays");
    }

    auto X_fit_buf = X_fit_contig.request();
    auto y_fit_buf = y_fit_contig.request();
    auto X_val_buf = X_val_contig.request();
    auto y_val_buf = y_val_contig.request();
    if (X_fit_buf.ndim != 2 || X_val_buf.ndim != 2) {
        throw std::runtime_error("X_fit and X_val must be 2D arrays");
    }
    int n_fit = static_cast<int>(X_fit_buf.shape[0]);
    int n_val = static_cast<int>(X_val_buf.shape[0]);
    int p_fit = static_cast<int>(X_fit_buf.shape[1]);
    int p_val = static_cast<int>(X_val_buf.shape[1]);
    if (p_fit != p_val || y_fit_buf.size != n_fit || y_val_buf.size != n_val) {
        throw std::runtime_error("Input shapes are inconsistent");
    }

    // Optional per-point weights (Phase 2). Empty arrays => uniform / legacy path.
    Eigen::ArrayXd w_fit = load_optional_weights(fit_weights_obj, n_fit, "fit_weights",
        " must be 1D with length matching the corresponding y split");
    Eigen::ArrayXd w_val = load_optional_weights(val_weights_obj, n_val, "val_weights",
        " must be 1D with length matching the corresponding y split");
    const bool use_fit_w = w_fit.size() == n_fit;
    const bool use_val_w = w_val.size() == n_val;
    const double w_fit_sum = use_fit_w ? w_fit.sum() : static_cast<double>(n_fit);
    const double w_val_sum = use_val_w ? w_val.sum() : static_cast<double>(n_val);

    const double* X_fit_ptr = static_cast<double*>(X_fit_buf.ptr);
    const double* X_val_ptr = static_cast<double*>(X_val_buf.ptr);
    Eigen::Map<Eigen::ArrayXd> y_fit(static_cast<double*>(y_fit_buf.ptr), n_fit);
    Eigen::Map<Eigen::ArrayXd> y_val(static_cast<double*>(y_val_buf.ptr), n_val);

    std::vector<Eigen::ArrayXd> X_fit_cols;
    std::vector<Eigen::ArrayXd> X_val_cols;
    X_fit_cols.reserve(p_fit);
    X_val_cols.reserve(p_fit);
    for (int j = 0; j < p_fit; ++j) {
        Eigen::ArrayXd col_fit(n_fit);
        Eigen::ArrayXd col_val(n_val);
        for (int i = 0; i < n_fit; ++i) col_fit(i) = X_fit_ptr[i * p_fit + j];
        for (int i = 0; i < n_val; ++i) col_val(i) = X_val_ptr[i * p_fit + j];
        X_fit_cols.push_back(std::move(col_fit));
        X_val_cols.push_back(std::move(col_val));
    }

    struct CandidateScore {
        bool ok = false;
        bool weighted = false;
        std::string formula;
        std::string error;
        // Primary selection metrics (weighted when weights provided, else unweighted).
        double fit_mse = std::numeric_limits<double>::infinity();
        double val_mse = std::numeric_limits<double>::infinity();
        double r2 = -std::numeric_limits<double>::infinity();
        // Always populate unweighted diagnostics.
        double unweighted_fit_mse = std::numeric_limits<double>::infinity();
        double unweighted_val_mse = std::numeric_limits<double>::infinity();
        double unweighted_r2 = -std::numeric_limits<double>::infinity();
        // Weighted diagnostics (NaN when no weights).
        double weighted_fit_mse = std::numeric_limits<double>::quiet_NaN();
        double weighted_val_mse = std::numeric_limits<double>::quiet_NaN();
        double weighted_r2 = std::numeric_limits<double>::quiet_NaN();
        double scale = 0.0;
        double bias = 0.0;
    };

    std::vector<std::string> formulas;
    formulas.reserve(py::len(formulas_py));
    for (auto item : formulas_py) {
        formulas.push_back(item.cast<std::string>());
    }
    std::vector<CandidateScore> scores(formulas.size());

    // FC-1: per-call thread budget only; never mutate process-global
    // omp_set_num_threads from a GIL-released path.
    const int score_threads = (num_threads > 0) ? num_threads : omp_get_max_threads();

    {
        py::gil_scoped_release release;
        // Near-discrete soft arithmetic for ranking (set once outside OMP; E10).
        sr::ScopedArithmeticTemperature scoped_temp(100.0);
        #pragma omp parallel for schedule(dynamic) num_threads(score_threads)
        for (int idx = 0; idx < static_cast<int>(formulas.size()); ++idx) {
            // H-06: reused OMP pool threads keep TLS from earlier engine runs;
            // re-apply the scoring temperature in every worker body so results
            // do not depend on which tests/engines ran before on this thread.
            sr::set_arithmetic_temperature(100.0);
            CandidateScore score;
            score.formula = formulas[idx];
            score.weighted = use_fit_w || use_val_w;
            try {
                // Graph path matches evolution/search representation (S5-2).
                sr::IndividualGraph graph = sr::formula_to_graph(score.formula);
                for (const auto& node : graph.nodes) {
                    if (node.type == sr::NodeType::Input) {
                        if (node.feature_idx < 0 || node.feature_idx >= p_fit) {
                            throw std::runtime_error("feature_index_out_of_range");
                        }
                    }
                }
                Eigen::ArrayXd pred_fit = sr::evaluate_graph(graph, X_fit_cols, n_fit);
                Eigen::ArrayXd pred_val = sr::evaluate_graph(graph, X_val_cols, n_val);
                if (pred_fit.size() != n_fit || pred_val.size() != n_val) {
                    score.error = "shape_mismatch";
                    scores[idx] = score;
                    continue;
                }
                bool finite = true;
                for (int i = 0; i < n_fit; ++i) {
                    if (!std::isfinite(pred_fit(i)) || !std::isfinite(y_fit(i))) {
                        finite = false;
                        break;
                    }
                }
                if (finite) {
                    for (int i = 0; i < n_val; ++i) {
                        if (!std::isfinite(pred_val(i)) || !std::isfinite(y_val(i))) {
                            finite = false;
                            break;
                        }
                    }
                }
                if (!finite || n_fit < 2 || n_val < 1) {
                    score.error = "nonfinite";
                    scores[idx] = score;
                    continue;
                }

                // Affine scale/bias on fit split (weighted least squares when weights given).
                double mean_x, mean_y, var_x, cov_xy;
                if (use_fit_w) {
                    mean_x = weighted_mean(pred_fit, w_fit, w_fit_sum);
                    mean_y = weighted_mean(y_fit, w_fit, w_fit_sum);
                    Eigen::ArrayXd dx = pred_fit - mean_x;
                    Eigen::ArrayXd dy = y_fit - mean_y;
                    var_x = (w_fit * dx.square()).sum();
                    cov_xy = (w_fit * dx * dy).sum();
                } else {
                    mean_x = pred_fit.mean();
                    mean_y = y_fit.mean();
                    var_x = (pred_fit - mean_x).square().sum();
                    cov_xy = ((pred_fit - mean_x) * (y_fit - mean_y)).sum();
                }
                if (var_x > 1e-15) {
                    score.scale = cov_xy / var_x;
                    score.bias = mean_y - score.scale * mean_x;
                } else {
                    score.scale = 0.0;
                    score.bias = mean_y;
                }

                Eigen::ArrayXd fit_err = score.scale * pred_fit + score.bias - y_fit;
                Eigen::ArrayXd val_err = score.scale * pred_val + score.bias - y_val;

                score.unweighted_fit_mse = unweighted_mse(fit_err);
                score.unweighted_val_mse = unweighted_mse(val_err);
                {
                    double mean_y_val_u = y_val.mean();
                    double var_y_val_u = (y_val - mean_y_val_u).square().mean();
                    if (var_y_val_u < 1e-15) {
                        score.unweighted_r2 = score.unweighted_val_mse < 1e-15 ? 1.0 : 0.0;
                    } else {
                        score.unweighted_r2 = 1.0 - score.unweighted_val_mse / var_y_val_u;
                    }
                }

                if (use_fit_w) {
                    score.weighted_fit_mse = weighted_mse(fit_err, w_fit, w_fit_sum);
                }
                if (use_val_w) {
                    score.weighted_val_mse = weighted_mse(val_err, w_val, w_val_sum);
                    double mean_y_val_w = weighted_mean(y_val, w_val, w_val_sum);
                    double var_y_val_w = (w_val * (y_val - mean_y_val_w).square()).sum() / w_val_sum;
                    if (var_y_val_w < 1e-15) {
                        score.weighted_r2 = score.weighted_val_mse < 1e-15 ? 1.0 : 0.0;
                    } else {
                        score.weighted_r2 = 1.0 - score.weighted_val_mse / var_y_val_w;
                    }
                } else if (use_fit_w) {
                    // Fit weighted but val unweighted: still expose weighted_fit only.
                    score.weighted_val_mse = score.unweighted_val_mse;
                    score.weighted_r2 = score.unweighted_r2;
                }

                // Primary selection metrics: prefer weighted when available.
                score.fit_mse = use_fit_w ? score.weighted_fit_mse : score.unweighted_fit_mse;
                score.val_mse = use_val_w ? score.weighted_val_mse : score.unweighted_val_mse;
                score.r2 = use_val_w ? score.weighted_r2 : score.unweighted_r2;

                score.ok = std::isfinite(score.fit_mse) && std::isfinite(score.val_mse) && std::isfinite(score.r2);
                if (!score.ok) score.error = "invalid_score";
            } catch (const std::exception& e) {
                score.error = e.what();
            } catch (...) {
                score.error = "unknown_error";
            }
            scores[idx] = score;
        }
    }

    // FC-1: no global thread-count to restore (per-call num_threads clause only).

    py::list out;
    for (const auto& score : scores) {
        py::dict item;
        item["formula"] = score.formula;
        item["ok"] = score.ok;
        // Primary (selection) metrics: weighted when weights provided.
        item["fit_mse"] = score.fit_mse;
        item["mse"] = score.val_mse;
        item["validation_mse"] = score.val_mse;
        item["r2"] = score.r2;
        item["validation_r2"] = score.r2;
        // Explicit dual metrics (Phase 2 contract).
        item["unweighted_fit_mse"] = score.unweighted_fit_mse;
        item["unweighted_validation_mse"] = score.unweighted_val_mse;
        item["unweighted_r2"] = score.unweighted_r2;
        item["weighted_fit_mse"] = score.weighted_fit_mse;
        item["weighted_validation_mse"] = score.weighted_val_mse;
        item["weighted_r2"] = score.weighted_r2;
        item["weighted"] = score.weighted;
        item["scale"] = score.scale;
        item["bias"] = score.bias;
        item["error"] = score.error;
        out.append(item);
    }
    return out;
}

// Pybind wrapper for the evolution engine
static py::dict run_evolution_cpp(
    py::list X_list, // List of numpy arrays (features)
    py::array_t<double> y_array,
    int pop_size,
    int generations,
    double early_stop_mse,
    py::list seed_omegas = py::list(),
    int timeout_seconds = 120,
    py::list op_priors = py::list(),
    py::list allowed_unary_ops = py::list(),
    py::list binary_op_priors = py::list(),
    py::list allowed_binary_ops = py::list(),
    // Power exponent bounds
    double p_min = -2.0,
    double p_max = 3.0,
    // P5: NSGA-II
    bool use_nsga2 = false,
    // P6: Island Model (S6-1: default 8 islands matches sklearn GlassboxRegressor)
    int num_islands = 8,
    int migration_interval = 25,
    int migration_size = 2,
    // P7: Dimensional Analysis (Phase 5 public API)
    py::list input_units = py::list(),
    py::list output_units = py::list(),
    double dim_penalty_weight = 0.1,
    double arithmetic_temperature = 5.0,
    std::string trace_path = "",
    bool trace_include_formulas = false,
    bool use_staged_schedule = true,
    int topology_phase_generations = 40,
    double topology_phase_mutation_boost = 1.5,
    int topology_refine_interval = 20,
    bool use_adaptive_restart = true,
    int stagnation_window = 40,
    double stagnation_min_improvement = 1e-5,
    double diversity_floor = 0.25,
    double restart_fraction = 0.25,
    double post_restart_mutation_boost = 1.5,
    int random_seed = -1,
    double acceptable_mse = 1e-8,
    int acceptable_complexity = 15,
    int early_stop_max_nodes = 50,
    int num_threads = -1,
    // Diverse Islands Support
    py::list multi_op_priors = py::list(),
    py::list multi_allowed_unary_ops = py::list(),
    py::list multi_binary_op_priors = py::list(),
    py::list multi_allowed_binary_ops = py::list(),
    py::list multi_seed_omegas = py::list(),
    py::list seed_graphs_py = py::list(),
    py::object y_weights_obj = py::none(),
    std::string loss_mode = "mse",
    double huber_delta = -1.0,
    double trim_fraction = 0.1,
    // S6-2: expose EvolutionConfig elite/seed knobs (engine defaults otherwise).
    int elite_size = 10,
    double seed_fraction = 0.5,
    // Macro mutation rate + mode weights [wrap, multiply, divide, nest].
    double macro_mutation_rate = 0.15,
    // C-6: operator-mix sweep hooks (engine defaults preserved).
    double mutation_rate_structural = 0.3,
    double mutation_rate_parametric = 0.5,
    double crossover_rate = 0.3,
    double explorer_fraction = 0.2,
    // P-04 test hook: force the FD-Adam inner optimizer (default LM).
    bool use_lm_inner_optimizer = true,
    // §3.364 test hook: disable the Adam rescue so LM-only refinement
    // behavior (weighted/frozen objective consistency) is observable.
    bool lm_fallback_to_adam = true,
    py::list macro_mode_weights = py::list(),
    // §3.298-§3.300: gate-mode priors [add, mul, soft_div, sub] and per-island
    // variants (product/rational islands). Separate from binary_op_priors.
    py::list gate_mode_priors = py::list(),
    py::list multi_gate_mode_priors = py::list(),
    // §3.257 test hook: force the run deadline into the past so budget paths
    // (init refinement, generation reproduction) are exercised deterministically.
    bool debug_force_deadline = false
) {
    // 1. Convert Python/Numpy inputs to C++/Eigen
    // §3.319: require at least one feature
    if (py::len(X_list) == 0) {
        throw py::value_error("X_list must contain at least one feature");
    }
    
    auto y_contig = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(y_array);
    if (!y_contig) {
        throw std::runtime_error("y must be convertible to a contiguous float64 array");
    }
    auto y_buf = y_contig.request();
    // §3.319: require at least one sample
    if (y_buf.size == 0) {
        throw py::value_error("y must contain at least one sample");
    }
    if (y_buf.ndim > 1) {
        throw py::value_error("y must be a 1D array");
    }
    double* y_ptr = static_cast<double*>(y_buf.ptr);
    // §3.318: validate y finiteness
    for (ssize_t i = 0; i < y_buf.size; ++i) {
        if (!std::isfinite(y_ptr[i])) {
            throw py::value_error("y array contains non-finite values (NaN or Inf)");
        }
    }
    Eigen::Map<Eigen::ArrayXd> y(y_ptr, y_buf.size);

    std::vector<Eigen::ArrayXd> X;
    for (auto item : X_list) {
        auto arr = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(item);
        if (!arr) {
            throw std::runtime_error("X_list entries must be convertible to contiguous float64 arrays");
        }
        auto buf = arr.request();
        // §3.316: require each X entry to be 1D
        if (buf.ndim != 1) {
            throw py::value_error("X_list entries must be 1D arrays");
        }
        // §3.317: validate X feature length matches y
        if (buf.size != y_buf.size) {
            throw py::value_error("X feature length must match y length");
        }
        double* ptr = static_cast<double*>(buf.ptr);
        // §3.318: validate X finiteness
        for (ssize_t i = 0; i < buf.size; ++i) {
            if (!std::isfinite(ptr[i])) {
                throw py::value_error("X_list feature contains non-finite values (NaN or Inf)");
            }
        }
        X.emplace_back(Eigen::Map<Eigen::ArrayXd>(ptr, buf.size));
    }

    // Optional per-point weights (Phase 3). Empty => uniform / legacy path.
    Eigen::ArrayXd y_weights = load_optional_weights(
        y_weights_obj, static_cast<int>(y_buf.size), "y_weights"
    );
    
    // Parse seed omegas
    std::vector<double> cpp_seed_omegas;
    for (auto item : seed_omegas) {
        cpp_seed_omegas.push_back(item.cast<double>());
    }

    // Parse op priors
    std::vector<double> cpp_op_priors;
    for (auto item : op_priors) {
        cpp_op_priors.push_back(item.cast<double>());
    }

    std::vector<double> cpp_binary_op_priors;
    for (auto item : binary_op_priors) {
        cpp_binary_op_priors.push_back(item.cast<double>());
    }

    std::vector<int> cpp_allowed_unary_ops;
    for (auto item : allowed_unary_ops) {
        cpp_allowed_unary_ops.push_back(item.cast<int>());
    }
    // §3.284: all-invalid mask sanitizes to empty which meant allow-all
    // (opposite intent). Fail-closed when raw nonempty but nothing valid.
    if (!cpp_allowed_unary_ops.empty()) {
        bool any_valid = false;
        for (int v : cpp_allowed_unary_ops) {
            if (v >= 0 && v <= 5) { any_valid = true; break; }
        }
        if (!any_valid)
            throw py::value_error("allowed_unary_ops contains no valid op ids 0..5");
    }

    std::vector<int> cpp_allowed_binary_ops;
    for (auto item : allowed_binary_ops) {
        cpp_allowed_binary_ops.push_back(item.cast<int>());
    }
    if (!cpp_allowed_binary_ops.empty()) {
        bool any_valid = false;
        for (int v : cpp_allowed_binary_ops) {
            if (v >= 0 && v <= 2) { any_valid = true; break; }
        }
        if (!any_valid)
            throw py::value_error("allowed_binary_ops contains no valid op ids 0..2");
    }

    // Parse multi_op_priors
    std::vector<std::vector<double>> cpp_multi_op_priors;
    for (auto item : multi_op_priors) {
        std::vector<double> prior_vec;
        for (auto val : item.cast<py::list>()) {
            prior_vec.push_back(val.cast<double>());
        }
        cpp_multi_op_priors.push_back(prior_vec);
    }

    std::vector<std::vector<double>> cpp_multi_binary_op_priors;
    for (auto item : multi_binary_op_priors) {
        std::vector<double> prior_vec;
        for (auto val : item.cast<py::list>()) {
            prior_vec.push_back(val.cast<double>());
        }
        cpp_multi_binary_op_priors.push_back(prior_vec);
    }

    std::vector<std::vector<double>> cpp_multi_gate_mode_priors;
    for (auto item : multi_gate_mode_priors) {
        std::vector<double> prior_vec;
        for (auto val : item.cast<py::list>()) {
            prior_vec.push_back(val.cast<double>());
        }
        cpp_multi_gate_mode_priors.push_back(prior_vec);
    }

    std::vector<std::vector<int>> cpp_multi_allowed_unary_ops;
    for (auto item : multi_allowed_unary_ops) {
        std::vector<int> allowed_vec;
        for (auto val : item.cast<py::list>()) {
            allowed_vec.push_back(val.cast<int>());
        }
        cpp_multi_allowed_unary_ops.push_back(allowed_vec);
    }

    std::vector<std::vector<int>> cpp_multi_allowed_binary_ops;
    for (auto item : multi_allowed_binary_ops) {
        std::vector<int> allowed_vec;
        for (auto val : item.cast<py::list>()) {
            allowed_vec.push_back(val.cast<int>());
        }
        cpp_multi_allowed_binary_ops.push_back(allowed_vec);
    }

    // Parse multi_seed_omegas
    std::vector<std::vector<double>> cpp_multi_seed_omegas;
    for (auto item : multi_seed_omegas) {
        std::vector<double> seed_vec;
        for (auto val : item.cast<py::list>()) {
            seed_vec.push_back(val.cast<double>());
        }
        cpp_multi_seed_omegas.push_back(seed_vec);
    }
    // §3.253: island config vectors must be empty (inherit) or exactly
    // num_islands. Ragged/extra entries were silently ignored or inherited
    // per-island, producing inconsistent priors across islands.
    {
        auto require_island_len = [&](const char* name, size_t got) {
            if (got != 0 && got != static_cast<size_t>(num_islands))
                throw py::value_error(std::string(name) + " must be empty or have exactly num_islands entries");
        };
        require_island_len("multi_op_priors", cpp_multi_op_priors.size());
        require_island_len("multi_binary_op_priors", cpp_multi_binary_op_priors.size());
        require_island_len("multi_gate_mode_priors", cpp_multi_gate_mode_priors.size());
        require_island_len("multi_allowed_unary_ops", cpp_multi_allowed_unary_ops.size());
        require_island_len("multi_allowed_binary_ops", cpp_multi_allowed_binary_ops.size());
        require_island_len("multi_seed_omegas", cpp_multi_seed_omegas.size());
    }

    // Parse seed_graphs
    std::vector<sr::IndividualGraph> cpp_seed_graphs;
    int seed_graphs_skipped_oversized = 0;
    int seed_graphs_skipped_invalid = 0;  // H-07: topology / feature_idx
    // §3.323/§3.325/§3.322: bounded reject/adjustment diagnostics (additive).
    std::vector<std::string> seed_rejected_reasons;
    int seed_weights_trimmed_total = 0;
    int seed_weights_activated_last = 0;
    // §3.330: seed Power exponents clamped into [p_min, p_max].
    int seed_power_clamped_total = 0;
    // §3.297: near-collinear seed output roots merged into a representative.
    int seed_collinear_weights_merged = 0;
    // M-312: unknown seed keys were ignored silently (typos vanished).
    // Counted (bounded reasons like §3.323) — still accepted for
    // forward-compat with newer producers, but now visible.
    int seed_unknown_keys_total = 0;
    auto note_seed_reject = [&](int idx, const char* reason) {
        if (seed_rejected_reasons.size() < 8)
            seed_rejected_reasons.push_back("seed " + std::to_string(idx) + ": " + reason);
    };
    int seed_graph_node_limit = std::max(24, std::min(64, early_stop_max_nodes));
    // §3.324: the seed-admission limit intentionally derives from the
    // early-stop complexity gate (a seed larger than the acceptable final
    // model is rejected up front). Set early_stop_max_nodes to admit
    // larger seeds; the effective limit is exposed as seed_graph_node_limit.
    const int n_features = static_cast<int>(X.size());
    int seed_graph_index = 0;
    for (auto item : seed_graphs_py) {
        const int seed_idx = seed_graph_index++;
        try {
        auto gdict = item.cast<py::dict>();
        sr::IndividualGraph g;

        // M-312: unknown top-level keys counted, not silently dropped.
        for (auto kv : gdict) {
            std::string k;
            try {
                k = kv.first.cast<std::string>();
            } catch (...) {
                ++seed_unknown_keys_total;
                continue;
            }
            if (k != "nodes" && k != "output_weights" && k != "output_bias") {
                // Accepted for forward-compat; counted so typos surface.
                // (Not a reject reason — the seed still loads.)
                ++seed_unknown_keys_total;
            }
        }
        
        if (gdict.contains("nodes")) {
            auto nodes_list = gdict["nodes"].cast<py::list>();
            auto require_finite = [&](double v, const char* field) {
                if (!std::isfinite(v)) {
                    throw std::runtime_error(
                        std::string("seed graph field ") + field + " must be finite");
                }
            };
            for (auto n_item : nodes_list) {
                auto ndict = n_item.cast<py::dict>();
                sr::OpNode node;
                // §3.320: validate enum ranges before static_cast
                int raw_type = ndict["type"].cast<int>();
                if (raw_type < 0 || raw_type > static_cast<int>(sr::NodeType::Binary)) {
                    throw std::runtime_error("invalid node type enum in seed graph");
                }
                node.type = static_cast<sr::NodeType>(raw_type);
                if (ndict.contains("feature_idx")) node.feature_idx = ndict["feature_idx"].cast<int>();
                if (ndict.contains("value")) { node.value = ndict["value"].cast<double>(); require_finite(node.value, "value"); }
                if (ndict.contains("unary_op")) {
                    int raw_uop = ndict["unary_op"].cast<int>();
                    if (raw_uop < 0 || raw_uop > static_cast<int>(sr::UnaryOp::Abs)) {
                        throw std::runtime_error("invalid unary_op enum in seed graph");
                    }
                    node.unary_op = static_cast<sr::UnaryOp>(raw_uop);
                }
                if (ndict.contains("binary_op")) {
                    int raw_bop = ndict["binary_op"].cast<int>();
                    if (raw_bop < 0 || raw_bop > static_cast<int>(sr::BinaryOp::Aggregation)) {
                        throw std::runtime_error("invalid binary_op enum in seed graph");
                    }
                    node.binary_op = static_cast<sr::BinaryOp>(raw_bop);
                }
                if (ndict.contains("p")) { node.p = ndict["p"].cast<double>(); require_finite(node.p, "p"); }
                if (ndict.contains("omega")) { node.omega = ndict["omega"].cast<double>(); require_finite(node.omega, "omega"); }
                if (ndict.contains("phi")) { node.phi = ndict["phi"].cast<double>(); require_finite(node.phi, "phi"); }
                if (ndict.contains("amplitude")) { node.amplitude = ndict["amplitude"].cast<double>(); require_finite(node.amplitude, "amplitude"); }
                if (ndict.contains("beta")) { node.beta = ndict["beta"].cast<double>(); require_finite(node.beta, "beta"); }
                if (ndict.contains("gamma")) { node.gamma = ndict["gamma"].cast<double>(); require_finite(node.gamma, "gamma"); }
                if (ndict.contains("tau")) { node.tau = ndict["tau"].cast<double>(); require_finite(node.tau, "tau"); }
                if (ndict.contains("left_child")) node.left_child = ndict["left_child"].cast<int>();
                if (ndict.contains("right_child")) node.right_child = ndict["right_child"].cast<int>();
                // M-312: unknown per-node keys counted (same forward-compat
                // policy as top-level keys above).
                for (auto kv : ndict) {
                    std::string k;
                    try {
                        k = kv.first.cast<std::string>();
                    } catch (...) {
                        ++seed_unknown_keys_total;
                        continue;
                    }
                    if (k != "type" && k != "feature_idx" && k != "value" &&
                        k != "unary_op" && k != "binary_op" && k != "p" &&
                        k != "omega" && k != "phi" && k != "amplitude" &&
                        k != "beta" && k != "gamma" && k != "tau" &&
                        k != "left_child" && k != "right_child") {
                        ++seed_unknown_keys_total;
                    }
                }
                g.nodes.push_back(node);
            }
        }

        // §3.330: a parser-admitted constant power outside [p_min, p_max]
        // would start the search off-domain. Clamp it (counted, not silent).
        for (auto& node : g.nodes) {
            if (node.type == sr::NodeType::Unary &&
                node.unary_op == sr::UnaryOp::Power) {
                const double lo = std::min(p_min, p_max);
                const double hi = std::max(p_min, p_max);
                const double clamped = std::clamp(node.p, lo, hi);
                if (clamped != node.p) {
                    node.p = clamped;
                    ++seed_power_clamped_total;
                }
            }
        }
        
        if (gdict.contains("output_weights")) {
            auto weights_list = gdict["output_weights"].cast<py::list>();
            for (auto w : weights_list) {
                double wv = w.cast<double>();
                // §3.9: non-finite seed weights must not enter hashing/scoring.
                if (!std::isfinite(wv)) {
                    throw std::runtime_error("seed graph field output_weights must be finite");
                }
                g.output_weights.push_back(wv);
            }
        }
        
        if (gdict.contains("output_bias")) {
            g.output_bias = gdict["output_bias"].cast<double>();
            if (!std::isfinite(g.output_bias)) {
                throw std::runtime_error("seed graph field output_bias must be finite");
            }
        }

        // S6: normalize weight vector length to node count (short -> pad 0; long -> trim).
        // Mismatched lengths otherwise silently drop active terms or leave junk tails.
        // §3.325: count trimmed tail weights instead of dropping them silently.
        if (!g.nodes.empty()) {
            if (g.output_weights.size() < g.nodes.size()) {
                g.output_weights.resize(g.nodes.size(), 0.0);
            } else if (g.output_weights.size() > g.nodes.size()) {
                seed_weights_trimmed_total += static_cast<int>(
                    g.output_weights.size() - g.nodes.size());
                g.output_weights.resize(g.nodes.size());
            }
            // §3.322: all-zero weights activate the last node so the seed is
            // not dead. Record the rewrite instead of resemanticing silently
            // (an arbitrary internal node may become the output).
            bool any_active = false;
            for (double w : g.output_weights) {
                if (std::abs(w) > 1e-12) { any_active = true; break; }
            }
            if (!any_active) {
                ++seed_weights_activated_last;
                g.output_weights.assign(g.nodes.size(), 0.0);
                g.output_weights.back() = 1.0;
            }
        }

        if (g.nodes.empty()) {
            ++seed_graphs_skipped_invalid;
            note_seed_reject(seed_idx, "empty_nodes");
            continue;
        }
        // M-160: oversized verdict uses the RAW payload size (parity: junk
        // payloads must not pass the limit by hiding behind pruning).
        if (static_cast<int>(g.nodes.size()) > seed_graph_node_limit) {
            ++seed_graphs_skipped_oversized;
            note_seed_reject(seed_idx, "oversized");
            continue;
        }
        // M-160: prune unreachable nodes so junk neither reaches insertion
        // nor poisons the topology/feature checks below. Reachability roots
        // are the active output weights (bias needs no nodes).
        if (!g.nodes.empty()) {
            const int nn = static_cast<int>(g.nodes.size());
            std::vector<char> reach(static_cast<size_t>(nn), 0);
            std::vector<int> stack;
            for (int i = 0; i < nn; ++i) {
                if (std::abs(g.output_weights[static_cast<size_t>(i)]) > 1e-12) {
                    reach[static_cast<size_t>(i)] = 1;
                    stack.push_back(i);
                }
            }
            while (!stack.empty()) {
                int u = stack.back(); stack.pop_back();
                const sr::OpNode& nd = g.nodes[static_cast<size_t>(u)];
                auto visit = [&](int c) {
                    if (c >= 0 && c < nn && !reach[static_cast<size_t>(c)]) {
                        reach[static_cast<size_t>(c)] = 1;
                        stack.push_back(c);
                    }
                };
                if (nd.type == sr::NodeType::Unary) {
                    visit(nd.left_child);
                } else if (nd.type == sr::NodeType::Binary) {
                    visit(nd.left_child);
                    visit(nd.right_child);
                }
            }
            bool has_junk = false;
            for (char r : reach) if (!r) { has_junk = true; break; }
            if (has_junk) {
                std::vector<int> new_idx(static_cast<size_t>(nn), -1);
                std::vector<sr::OpNode> kept;
                std::vector<double> kept_w;
                kept.reserve(static_cast<size_t>(nn));
                for (int i = 0; i < nn; ++i) {
                    if (!reach[static_cast<size_t>(i)]) continue;
                    new_idx[static_cast<size_t>(i)] = static_cast<int>(kept.size());
                    kept.push_back(g.nodes[static_cast<size_t>(i)]);
                    kept_w.push_back(g.output_weights[static_cast<size_t>(i)]);
                }
                for (auto& nd : kept) {
                    if (nd.left_child >= 0 && nd.left_child < nn)
                        nd.left_child = new_idx[static_cast<size_t>(nd.left_child)];
                    else nd.left_child = -1;
                    if (nd.right_child >= 0 && nd.right_child < nn)
                        nd.right_child = new_idx[static_cast<size_t>(nd.right_child)];
                    else nd.right_child = -1;
                }
                g.nodes = std::move(kept);
                g.output_weights = std::move(kept_w);
            }
        }
        
        if (g.nodes.empty()) {
            ++seed_graphs_skipped_invalid;
            note_seed_reject(seed_idx, "empty_after_prune");
            continue;
        }
        // H-07: refuse seeds with bad topology or out-of-range feature indices.
        // Eval would otherwise silently treat them as zero and poison search.
        if (!sr::is_valid_graph_topology(g)) {
            ++seed_graphs_skipped_invalid;
            note_seed_reject(seed_idx, "bad_topology");
            continue;
        }
        bool features_ok = true;
        for (const auto& node : g.nodes) {
            if (node.type == sr::NodeType::Input) {
                if (node.feature_idx < 0 || node.feature_idx >= n_features) {
                    features_ok = false;
                    break;
                }
            }
        }
        if (!features_ok) {
            ++seed_graphs_skipped_invalid;
            note_seed_reject(seed_idx, "bad_feature_idx");
            continue;
        }
        // §3.297: merge near-collinear active output roots before insertion.
        // §3.354: this evaluates the graph, so bind the run's configured
        // temperature instead of the process default left by another engine.
        {
            sr::ScopedArithmeticTemperature scoped_seed_temp(arithmetic_temperature);
            seed_collinear_weights_merged += sr::dedupe_collinear_output_columns(
                g, X, static_cast<int>(y_buf.size));
        }
        cpp_seed_graphs.push_back(std::move(g));
        } catch (const std::exception&) {
            // §3.9: non-finite seed params / malformed seed dicts count as
            // invalid (hash/score must never see NaN payloads).
            // §3.320/§3.321: enum-range and finiteness throws land here.
            ++seed_graphs_skipped_invalid;
            note_seed_reject(seed_idx, "parse_error");
            continue;
        }
    }

    // Parse input_units (list of lists)
    std::vector<std::vector<double>> cpp_input_units;
    for (auto item : input_units) {
        std::vector<double> unit_vec;
        for (auto val : item.cast<py::list>()) {
            unit_vec.push_back(val.cast<double>());
        }
        cpp_input_units.push_back(unit_vec);
    }

    // Parse output_units
    std::vector<double> cpp_output_units;
    for (auto item : output_units) {
        cpp_output_units.push_back(item.cast<double>());
    }
    // §3.254/M-145/M-148: direct native callers bypass the wrapper's
    // _validate_physics_units. Ragged rows silently truncate in
    // dimensional_penalty (n_dims trusts row 0; short rows read OOB) and
    // the clamped output loop hides length mismatches; NaN poisons fitness.
    // Mirror the wrapper contract here (batch-7 FFI fail-loud precedent).
    if (!cpp_input_units.empty()) {
        const size_t n_dims = cpp_input_units[0].size();
        if (n_dims == 0)
            throw py::value_error("input_units vectors must be non-empty");
        // Reanalysis: mirror the full wrapper contract — one row per feature
        // (extra rows ignored / missing rows zero-filled silently otherwise).
        if (cpp_input_units.size() != X.size())
            throw py::value_error("input_units must have one row per feature");
        for (size_t i = 0; i < cpp_input_units.size(); ++i) {
            if (cpp_input_units[i].size() != n_dims)
                throw py::value_error("input_units rows must share one dimension length");
            for (double v : cpp_input_units[i])
                if (!std::isfinite(v))
                    throw py::value_error("input_units must be finite");
        }
        if (!cpp_output_units.empty()) {
            if (cpp_output_units.size() != n_dims)
                throw py::value_error("output_units length must match input_units dimension");
            for (double v : cpp_output_units)
                if (!std::isfinite(v))
                    throw py::value_error("output_units must be finite");
        }
    } else if (!cpp_output_units.empty()) {
        // Reanalysis: output-only units are ignored when input is empty
        // (penalty early-returns) — reject the meaningless combination.
        throw py::value_error("output_units requires input_units");
    }

    // 2. Configure engine
    sr::EvolutionConfig config;
    // §3.248: reject nonpositive budgets that previously caused immediate
    // stop / uninitialized-champion cleanup. Zero stays legal (existing
    // semantics); negatives are caller errors.
    if (timeout_seconds < 0)
        throw py::value_error("timeout_seconds must be >= 0");
    if (generations < 0)
        throw py::value_error("generations must be >= 0");
    // §3.247: NaN/inf or inverted power bounds make std::clamp UB and
    // poison power sampling/seed filtering. Validate before engine build.
    if (!std::isfinite(p_min) || !std::isfinite(p_max))
        throw py::value_error("p_min and p_max must be finite");
    if (!(p_min < p_max))
        throw py::value_error("p_min must be < p_max");
    config.timeout_seconds = timeout_seconds;
    config.pop_size = pop_size;
    config.generations = generations;
    config.early_stop_mse = early_stop_mse;
    config.op_priors = cpp_op_priors;
    config.allowed_unary_ops = cpp_allowed_unary_ops;
    config.binary_op_priors = cpp_binary_op_priors;
    config.allowed_binary_ops = cpp_allowed_binary_ops;
    config.multi_op_priors = cpp_multi_op_priors;
    config.multi_allowed_unary_ops = cpp_multi_allowed_unary_ops;
    config.multi_binary_op_priors = cpp_multi_binary_op_priors;
    config.multi_gate_mode_priors = cpp_multi_gate_mode_priors;
    config.multi_allowed_binary_ops = cpp_multi_allowed_binary_ops;
    config.multi_seed_omegas = cpp_multi_seed_omegas;
    config.p_min = p_min;
    config.p_max = p_max;
    config.use_nsga2 = use_nsga2;
    config.num_islands = num_islands;
    // M-262: interval 0 is a SIGFPE at `gen % interval`; negatives never
    // fire migration. Fail loud (batch-7 FFI precedent).
    if (migration_interval < 1)
        throw py::value_error("migration_interval must be >= 1");
    config.migration_interval = migration_interval;
    config.migration_size = migration_size;
    config.input_units = cpp_input_units;
    config.output_units = cpp_output_units;
    // M-263: keep the negative clamp (documented engine behavior) but reject
    // non-finite — std::max with NaN silently propagates garbage.
    if (!std::isfinite(dim_penalty_weight))
        throw py::value_error("dim_penalty_weight must be finite");
    config.dim_penalty_weight = std::max(0.0, dim_penalty_weight);
    config.enable_trace = !trace_path.empty();
    config.trace_path = trace_path;
    config.trace_include_formulas = trace_include_formulas;
    config.use_staged_schedule = use_staged_schedule;
    config.topology_phase_generations = topology_phase_generations;
    config.topology_phase_mutation_boost = topology_phase_mutation_boost;
    config.topology_refine_interval = topology_refine_interval;
    config.use_adaptive_restart = use_adaptive_restart;
    config.stagnation_window = stagnation_window;
    config.stagnation_min_improvement = stagnation_min_improvement;
    config.diversity_floor = diversity_floor;
    config.restart_fraction = restart_fraction;
    config.post_restart_mutation_boost = post_restart_mutation_boost;
    config.random_seed = random_seed;
    config.acceptable_mse = acceptable_mse;
    // M-261: negative caps make every candidate unacceptable (acceptable) or
    // break early-stop width checks — fail loud instead of silent dead config.
    if (acceptable_complexity < 0)
        throw py::value_error("acceptable_complexity must be >= 0");
    if (early_stop_max_nodes < 0)
        throw py::value_error("early_stop_max_nodes must be >= 0");
    config.acceptable_complexity = acceptable_complexity;
    config.early_stop_max_nodes = early_stop_max_nodes;
    config.arithmetic_temperature = arithmetic_temperature;
    // S6-2 / E3: allow Python to override elite count and seed injection capacity.
    // §3.251: negatives are rejected explicitly. Zero maps to 1: native elitism
    // is structural (champion tracking assumes >=1 elite), so zero-elite is not
    // a legal native configuration — documented here rather than silently raised.
    if (elite_size < 0)
        throw py::value_error("elite_size must be >= 0");
    config.elite_size = std::max(1, elite_size);
    // §3.250/§3.288: single shared bound [0.1, 0.9] with
    // EvolutionEngine::effective_seed_fraction(). The old upper bound of 1.0
    // stored requests the engine then executed at 0.9, so provenance and
    // effective capacity disagreed.
    if (!std::isfinite(seed_fraction))
        throw py::value_error("seed_fraction must be finite");
    config.seed_fraction = std::clamp(seed_fraction, 0.1, 0.9);
    config.macro_mutation_rate = std::clamp(macro_mutation_rate, 0.0, 0.9);
    config.mutation_rate_structural = std::clamp(mutation_rate_structural, 0.0, 1.0);
    config.mutation_rate_parametric = std::clamp(mutation_rate_parametric, 0.0, 1.0);
    config.crossover_rate = std::clamp(crossover_rate, 0.0, 1.0);
    config.explorer_fraction = std::clamp(explorer_fraction, 0.0, 0.9);
    // P-04: optional override for tests / experiments (engine default true).
    config.use_lm_inner_optimizer = use_lm_inner_optimizer;
    // §3.364: optional override for tests / experiments (engine default true).
    config.lm_fallback_to_adam = lm_fallback_to_adam;
    // M-248: macro weight entries the engine clamp zeroes (see below).
    int macro_weights_clamped = 0;
    {
        std::vector<double> mmw;
        // M-248: count entries the engine's max(0,·) clamp will zero so
        // negative weights are visible instead of silently discarded.
        // (Negatives keep the clamp by §3.252 precedent — no behavior change.)
        for (auto item : macro_mode_weights) {
            double v = item.cast<double>();
            // §3.252: non-finite entries previously vanished into the engine.
            if (!std::isfinite(v))
                throw py::value_error("macro_mode_weights entries must be finite");
            if (v < 0) ++macro_weights_clamped;
            mmw.push_back(v);
        }
        // §3.252: empty = engine defaults; exactly 4 = explicit modes.
        // Other lengths were silently ignored — now an explicit error.
        // Negatives keep the engine's max(0,·) clamp (no behavior change).
        if (!mmw.empty() && mmw.size() != 4)
            throw py::value_error("macro_mode_weights must be empty or have exactly 4 entries [wrap, multiply, divide, nest]");
        if (mmw.size() >= 4) {
            config.macro_mode_weights = std::move(mmw);
        }
    }
    // §3.298: gate-mode priors [add, mul, soft_div, sub]; empty = uniform.
    {
        std::vector<double> gmp;
        for (auto item : gate_mode_priors) {
            double v = item.cast<double>();
            if (!std::isfinite(v))
                throw py::value_error("gate_mode_priors entries must be finite");
            gmp.push_back(v);
        }
        if (gmp.size() > 4)
            throw py::value_error("gate_mode_priors must be empty or have at most 4 entries [add, mul, soft_div, sub]");
        if (!gmp.empty()) {
            config.gate_mode_priors = std::move(gmp);
        }
    }
    // leave eval_num_threads=0 for auto.

    // Phase 4: robust search loss (default mse preserves legacy behaviour).
    // §3.246: unknown strings previously became MSE silently (typos like
    // "trimmed-mse" disabled the robust objective). Reject at the boundary;
    // accepted set mirrors Python _VALID_LOSS_MODES plus legacy aliases.
    {
        std::string mode = loss_mode;
        for (char& c : mode) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (mode == "mse") config.loss_mode = sr::LossMode::Mse;
        else if (mode == "huber") config.loss_mode = sr::LossMode::Huber;
        else if (mode == "trimmed_mse" || mode == "trimmed") config.loss_mode = sr::LossMode::TrimmedMse;
        else if (mode == "student_t" || mode == "student-t" || mode == "studentt") {
            config.loss_mode = sr::LossMode::StudentT;
        } else {
            throw py::value_error("loss_mode must be one of mse, huber, trimmed_mse, student_t (aliases: trimmed, student-t, studentt)");
        }
        // M-264: engine treats non-positive/non-finite huber_delta as
        // unset (MAD fallback) and clamps trim_fraction to [0, 0.45] —
        // document the contract and reject only meaningless inputs:
        // non-finite delta, or trim outside [0, 1] (silently re-clamped
        // 0.9 → 0.45 before). In-range behavior is untouched.
        if (!std::isfinite(huber_delta))
            throw py::value_error("huber_delta must be finite (<= 0 selects MAD scale)");
        if (!std::isfinite(trim_fraction) || trim_fraction < 0.0 || trim_fraction > 1.0)
            throw py::value_error("trim_fraction must be finite and in [0, 1]");
        config.huber_delta = huber_delta;
        config.trim_fraction = trim_fraction;
    }

    // Sync evaluator temperature so arithmetic blend sharpness is tunable from Python.
    // RAII restores prior process temperature after this call (E10).
    sr::ScopedArithmeticTemperature scoped_run_temp(arithmetic_temperature);

    // FC-1: per-call thread budget only. Never mutate process-global ICVs:
    // pybind11 releases the GIL, so concurrent Python threads would otherwise
    // race on omp_set_num_threads / restore each other's settings.
    // run_islands() derives outer/inner teams from eval_num_threads.
    config.eval_num_threads = std::max(0, num_threads);
    
    // Avoid always-on library stdout; only banner when tracing is enabled.
    if (config.enable_trace) {
        const int banner_threads = (config.eval_num_threads > 0)
            ? config.eval_num_threads : omp_get_max_threads();
        std::cout << "[v6-nsga2] Starting C++ Evolution with "
                  << banner_threads << " OpenMP Threads!";
        if (use_nsga2) std::cout << " (NSGA-II mode)";
        if (num_islands > 1) {
            std::cout << " (Island Model: " << num_islands << " islands)";
        }
        std::cout << std::endl;
    }
    
    sr::EvolutionEngine engine(
        config, X, y, cpp_seed_omegas, cpp_seed_graphs, y_weights
    );
    // Per-engine budget is already in config; mirror to engine explicitly
    // so single-population runs also honor the caller's request.
    engine.set_eval_num_threads(config.eval_num_threads);
    if (debug_force_deadline) {
        engine.set_debug_deadline_offset(
            static_cast<double>(std::max(0, config.timeout_seconds)) + 5.0);
    }
    
    // 3. Run evolution loop natively in C++
    {
        py::gil_scoped_release release;
        if (num_islands > 1) {
            engine.run_islands();
        } else {
            engine.run();
        }
    }

    // FC-1: no global thread-count restore (no global mutation above;
    // also exception-safe: an escaping exception cannot leak thread state).
    
    // 4. Return results as Python dict
    auto best = engine.get_best();
    
    py::dict result;
    // best_mse remains unweighted for back-compat / benchmarks.
    result["best_mse"] = best.raw_mse;
    result["best_weighted_mse"] = best.weighted_mse;
    result["weighted"] = (y_weights.size() == static_cast<int>(y_buf.size));
    result["loss_mode"] = loss_mode;
    // M-318: requested string (aliases/case preserved above) vs the
    // effective engine mode (aliases resolved, typos rejected at §3.246).
    {
        std::string effective = "mse";
        if (config.loss_mode == sr::LossMode::Huber) effective = "huber";
        else if (config.loss_mode == sr::LossMode::TrimmedMse) effective = "trimmed_mse";
        else if (config.loss_mode == sr::LossMode::StudentT) effective = "student_t";
        result["effective_loss_mode"] = effective;
    }
    result["search_loss"] = best.weighted_mse;
    result["penalized_fitness"] = best.fitness;
    result["time_to_first_exact_sec"] = engine.get_first_exact_time_sec();
    result["generation_to_first_exact"] = engine.get_first_exact_generation();
    result["time_to_first_acceptable_sec"] = engine.get_first_acceptable_time_sec();
    result["generation_to_first_acceptable"] = engine.get_first_acceptable_generation();
    // M-270: fractions of the requested budget for cross-budget comparison
    // (benchmarks report seconds only). -1 when no timeout budget or no
    // discovery — never divide by zero, never a silent raw second.
    {
        const double t_exact = engine.get_first_exact_time_sec();
        const double t_acc = engine.get_first_acceptable_time_sec();
        const double budget = static_cast<double>(timeout_seconds);
        result["time_to_first_exact_frac"] =
            (timeout_seconds > 0 && t_exact >= 0.0) ? t_exact / budget : -1.0;
        result["time_to_first_acceptable_frac"] =
            (timeout_seconds > 0 && t_acc >= 0.0) ? t_acc / budget : -1.0;
    }
    result["evolution_wall_time_sec"] = engine.get_run_wall_time_sec();
    // M-280: how the run loop exited (timeout/early_stop/
    // generations_exhausted) — was invisible downstream.
    result["termination_reason"] = engine.get_termination_reason();
    result["random_seed"] = engine.get_random_seed();
    // S3.274: the seed actually drawn (== requested when >= 0). Single-pop
    // runs replay from this; island runs derive per-island streams from the
    // parent seed when >= 0 (deterministic) or draw per island otherwise.
    result["actual_random_seed"] = engine.get_actual_random_seed();
    // §3.249: set_arithmetic_temperature silently clamps requests outside
    // [0.1, 100] (eval.h). Record the effective value so callers can see
    // the clamp instead of assuming the requested temperature applied.
    result["effective_arithmetic_temperature"] = std::clamp(arithmetic_temperature, 0.1, 100.0);
    result["openmp_threads"] = omp_get_max_threads();
    result["island_outer_threads"] = engine.get_last_island_outer_threads();
    result["island_inner_threads"] = engine.get_last_island_inner_threads();
    // M-274: requested islands with pop/islands < 4 run single-pop instead.
    result["island_fallback_to_single"] = engine.get_island_fallback_to_single();
    // M-283: prior entries zeroed by sanitize (NaN/negative → 0).
    result["prior_entries_sanitized"] = engine.get_prior_entries_sanitized();
    result["priors_masked_by_allowed"] = engine.get_priors_masked_by_allowed();
    // §3.426: effective explorer/main split (requested fraction clamps to
    // elites when small; elites_only flags zero non-elite main offspring).
    result["num_explorers"] = engine.get_last_num_explorers();
    result["main_pop_target"] = engine.get_last_main_pop_target();
    result["main_population_elites_only"] = engine.get_last_main_population_elites_only();
    result["seed_graphs_used"] = static_cast<int>(cpp_seed_graphs.size());
    result["seed_graphs_skipped_oversized"] = seed_graphs_skipped_oversized;
    result["seed_graphs_skipped_invalid"] = seed_graphs_skipped_invalid;  // H-07
    // §3.323: bounded reject reasons (was counters only, undiagnosable).
    py::list seed_reject_list;
    for (const auto& s : seed_rejected_reasons) seed_reject_list.append(s);
    result["seed_rejected_reasons"] = seed_reject_list;
    // §3.325: trimmed tail weights (was silent truncation).
    result["seed_weights_trimmed"] = seed_weights_trimmed_total;
    // §3.330: off-domain seed powers clamped into the configured range.
    result["seed_power_clamped"] = seed_power_clamped_total;
    // §3.322: last-node activations of all-zero weight vectors (was silent).
    result["seed_weights_activated_last"] = seed_weights_activated_last;
    // §3.297: collinear seed output roots merged (was silent coefficient blow-up).
    result["seed_collinear_weights_merged"] = seed_collinear_weights_merged;
    // §3.257: reproduction work skipped because the run budget was spent.
    result["deadline_truncated_children"] =
        engine.get_deadline_truncated_children();
    // §3.262: migration exchanges performed (0 when the run stopped first).
    result["migrations_performed"] = engine.get_migrations_performed();
    // M-248: macro weights the engine max(0,·) clamp zeroed (was silent).
    result["macro_weights_clamped"] = macro_weights_clamped;
    // M-312: unknown seed keys counted at load (accepted, forward-compat).
    result["seed_unknown_keys"] = seed_unknown_keys_total;
    result["seed_graph_node_limit"] = seed_graph_node_limit;
    // §3.288/§3.289: requested vs effective seed budget plus actual capacity,
    // so clamping and the small-pop floor are visible in the result.
    result["seed_fraction_requested"] = seed_fraction;
    result["seed_fraction_effective"] = engine.effective_seed_fraction_public();
    result["seed_capacity"] = engine.max_seed_capacity_public();
    // §3.291: seeds assigned to each island (empty outside island mode).
    py::list island_seed_counts_py;
    for (int n : engine.get_island_seed_counts()) island_seed_counts_py.append(n);
    result["island_seed_counts"] = island_seed_counts_py;
    result["last_crossover_valid"] = engine.get_last_crossover_valid();
    result["crossover_attempts"] = engine.get_crossover_attempts();
    result["crossover_successes"] = engine.get_crossover_successes();
    result["crossover_fallback_mutations"] = engine.get_crossover_fallback_mutations();
    result["trimmed_irls_hard_drops"] = engine.get_trimmed_hard_drops();
    result["trimmed_irls_soft_fallbacks"] = engine.get_trimmed_soft_fallbacks();
    result["crossover_valid_rate"] = engine.get_crossover_valid_rate();
    // M-251: failure-reason breakdown (was attempts-only).
    result["crossover_failures_size"] = engine.get_crossover_failures_size();
    result["crossover_failures_topology"] = engine.get_crossover_failures_topology();
    // P-04 diagnostics: FD probe volume + inert-parameter probes avoided.
    result["fd_probes_total"] = engine.get_fd_probes_total();
    result["fd_probes_skipped_inert"] = engine.get_fd_probes_skipped_inert();
    result["subtree_cache_entries"] = static_cast<int>(engine.get_subtree_cache_entries());
    result["subtree_cache_bytes"] = static_cast<long long>(engine.get_subtree_cache_bytes());
    result["subtree_cache_evictions"] = static_cast<long long>(engine.get_subtree_cache_evictions());
    result["subtree_cache_max_entries"] = static_cast<int>(engine.get_subtree_cache_max_entries());
    result["subtree_cache_max_bytes"] = static_cast<long long>(engine.get_subtree_cache_max_bytes());
    
    // §3.271: simplify BEFORE serializing the graph. The old order wrote
    // pre-simplification nodes/weights but a post-simplification formula,
    // so rebuilding from nodes gave different semantics than `formula`.
    // best_mse keys above already captured pre-simplify engine values.
    // Simplify best graph before string export.
    // Note: this is structural/constant-fold simplification (not SymPy-level algebra).
    sr::simplify_ast(best);

    // Serialize graph structure
    py::list nodes_list;
    for (const auto& node : best.nodes) {
        py::dict ndict;
        ndict["type"] = static_cast<int>(node.type);
        ndict["feature_idx"] = node.feature_idx;
        ndict["value"] = node.value;
        ndict["unary_op"] = static_cast<int>(node.unary_op);
        ndict["binary_op"] = static_cast<int>(node.binary_op);
        ndict["p"] = node.p;
        ndict["omega"] = node.omega;
        ndict["phi"] = node.phi;
        ndict["amplitude"] = node.amplitude;
        ndict["beta"] = node.beta;
        ndict["gamma"] = node.gamma;
        ndict["tau"] = node.tau;
        ndict["left_child"] = node.left_child;
        ndict["right_child"] = node.right_child;
        nodes_list.append(ndict);
    }
    result["nodes"] = nodes_list;
    
    py::list weights_list;
    for (double w : best.output_weights) {
        weights_list.append(w);
    }
    result["output_weights"] = weights_list;
    result["output_bias"] = best.output_bias;
    
    // Add the parsed formula string for Python compatibility
    result["formula"] = sr::get_formula_string(best, static_cast<int>(X.size()));

    // M-282: top-level best_mse/best_weighted_mse are pre-simplification
    // engine values while `formula`/nodes are post-simplification (§3.271).
    // Report the simplified graph's errors alongside (pareto rows carry the
    // same pair since §3.343/§3.272); legacy keys untouched.
    {
        double best_mse_simplified = std::numeric_limits<double>::infinity();
        double best_weighted_mse_simplified = std::numeric_limits<double>::infinity();
        try {
            Eigen::ArrayXd bpred = sr::evaluate_graph(
                best, X, static_cast<int>(y.size()));
            if (bpred.size() == y.size() && bpred.isFinite().all()) {
                best_mse_simplified = ((bpred - y).square().mean());
                if (y_weights.size() == static_cast<int>(y.size())) {
                    const double wsum = y_weights.sum();
                    if (std::isfinite(wsum) && wsum > 0) {
                        best_weighted_mse_simplified =
                            ((y_weights * (bpred - y).square()).sum() / wsum);
                    }
                } else {
                    best_weighted_mse_simplified = best_mse_simplified;
                }
            }
        } catch (...) {
        }
        result["best_mse_simplified"] = best_mse_simplified;
        result["best_weighted_mse_simplified"] = best_weighted_mse_simplified;
    }

    // P5: Pareto front (if NSGA-II enabled)
    if (use_nsga2) {
        auto pareto = engine.get_pareto_front();
        py::list pareto_list;
        for (auto ind : pareto) {
            sr::simplify_ast(ind);
            py::dict pdict;
            pdict["mse"] = ind.raw_mse;
            // §3.343: "mse" is the pre-simplification engine value while
            // complexity/formula below are post-simplification. Recompute the
            // simplified graph's MSE alongside (legacy key untouched) so the
            // row no longer mixes two different graphs.
            double mse_simplified = std::numeric_limits<double>::infinity();
            // §3.272: legacy `mse`/`weighted_mse` stay pre-simplification
            // engine values (back-compat); report the simplified graph's
            // errors alongside so rows describe the returned formula.
            double weighted_mse_simplified = std::numeric_limits<double>::infinity();
            try {
                Eigen::ArrayXd spred = sr::evaluate_graph(
                    ind, X, static_cast<int>(y.size()));
                if (spred.size() == y.size() && spred.isFinite().all()) {
                    mse_simplified = ((spred - y).square().mean());
                    if (y_weights.size() == static_cast<int>(y.size())) {
                        const double wsum = y_weights.sum();
                        if (std::isfinite(wsum) && wsum > 0) {
                            weighted_mse_simplified =
                                ((y_weights * (spred - y).square()).sum() / wsum);
                        }
                    } else {
                        weighted_mse_simplified = mse_simplified;
                    }
                }
            } catch (...) {
            }
            pdict["mse_simplified"] = mse_simplified;
            pdict["weighted_mse_simplified"] = weighted_mse_simplified;
            pdict["weighted_mse"] = ind.weighted_mse;
            pdict["complexity"] = ind.active_complexity();
            pdict["raw_nodes"] = ind.complexity();
            pdict["formula"] = sr::get_formula_string(ind, static_cast<int>(X.size()));
            pdict["pareto_rank"] = ind.pareto_rank;
            pareto_list.append(pdict);
        }
        result["pareto_front"] = pareto_list;
    }
    
    return result;
}

// Wrapper for refine_frequencies_cpp (optional sample_weight - S5-9)
static py::tuple refine_frequencies_wrapper(
    py::array_t<double> x_arr,
    py::array_t<double> y_arr,
    py::list initial_omegas,
    int steps = 100,
    double lr = 0.1,
    py::object sample_weight = py::none()
) {
    auto x_arr_c = ensure_f64_c(x_arr);
    auto y_arr_c = ensure_f64_c(y_arr);
    auto x_buf = x_arr_c.request();
    auto y_buf = y_arr_c.request();
    // §3.429: validate rank/shape before Eigen mapping. refine_*_cpp builds an
    // n=x.size() design matrix and solves it against y, so a length mismatch
    // (previously unvalidated) drove the QR solve out of bounds and aborted
    // the interpreter. 2D inputs were silently flattened.
    if (x_buf.ndim != 1 || y_buf.ndim != 1) {
        throw std::invalid_argument("x and y must be 1D arrays");
    }
    if (x_buf.size != y_buf.size) {
        throw std::invalid_argument("x and y lengths must match");
    }
    if (x_buf.size == 0) {
        throw std::invalid_argument("x and y must be non-empty");
    }
    // P-89: own the refinement inputs before dropping the GIL. Mapping the
    // NumPy buffers directly (the previous form) is only safe while the GIL is
    // held — another Python thread could resize or free the arrays mid-solve.
    const Eigen::VectorXd x = Eigen::Map<const Eigen::VectorXd>(
        static_cast<const double*>(x_buf.ptr), x_buf.size).eval();
    const Eigen::VectorXd y = Eigen::Map<const Eigen::VectorXd>(
        static_cast<const double*>(y_buf.ptr), y_buf.size).eval();
    Eigen::VectorXd sw = load_optional_vector_weights(
        sample_weight, static_cast<int>(y_buf.size), "sample_weight"
    );

    std::vector<double> omegas;
    for (auto item : initial_omegas) omegas.push_back(item.cast<double>());

    sr::FreqResult res;
    {
        py::gil_scoped_release release;
        res = sr::refine_frequencies_cpp(x, y, omegas, steps, lr, sw);
    }
    
    py::list omegas_out;
    for (double w : res.omegas) omegas_out.append(w);
    
    return py::make_tuple(omegas_out, res.mse);
}

// Wrapper for refine_powers_model_cpp (optional sample_weight - S5-9)
static py::tuple refine_powers_model_wrapper(
    py::array_t<double> x_arr,
    py::array_t<double> y_arr,
    py::list initial_powers,
    py::list initial_omegas,
    int steps = 200,
    double lr = 0.05,
    py::object sample_weight = py::none(),
    double p_min = -2.0,
    double p_max = 5.0
) {
    auto x_arr_c = ensure_f64_c(x_arr);
    auto y_arr_c = ensure_f64_c(y_arr);
    auto x_buf = x_arr_c.request();
    auto y_buf = y_arr_c.request();
    // §3.429: rank/shape validation (see refine_frequencies_wrapper).
    if (x_buf.ndim != 1 || y_buf.ndim != 1) {
        throw std::invalid_argument("x and y must be 1D arrays");
    }
    if (x_buf.size != y_buf.size) {
        throw std::invalid_argument("x and y lengths must match");
    }
    if (x_buf.size == 0) {
        throw std::invalid_argument("x and y must be non-empty");
    }
    // P-89: owned inputs — the GIL is released around the solver below.
    const Eigen::VectorXd x = Eigen::Map<const Eigen::VectorXd>(
        static_cast<const double*>(x_buf.ptr), x_buf.size).eval();
    const Eigen::VectorXd y = Eigen::Map<const Eigen::VectorXd>(
        static_cast<const double*>(y_buf.ptr), y_buf.size).eval();
    Eigen::VectorXd sw = load_optional_vector_weights(
        sample_weight, static_cast<int>(y_buf.size), "sample_weight"
    );

    std::vector<double> powers, omegas;
    for (auto item : initial_powers) powers.push_back(item.cast<double>());
    for (auto item : initial_omegas) omegas.push_back(item.cast<double>());

    // §3.332: domain bounds validated here (refine.h falls back to [-2, 5]).
    if (!std::isfinite(p_min) || !std::isfinite(p_max) || !(p_min < p_max))
        throw py::value_error("refine_powers p_min/p_max must be finite with p_min < p_max");
    sr::PowerResult res;
    {
        py::gil_scoped_release release;
        res = sr::refine_powers_model_cpp(x, y, powers, omegas, steps, lr, sw, p_min, p_max);
    }
    
    py::dict out;
    out["mse"] = res.mse;
    out["constant"] = res.constant;
    out["linear"] = res.linear;
    
    py::list p_out, c_out, w_out;
    for (double p : res.powers) p_out.append(p);
    for (double c : res.coeffs) c_out.append(c);
    for (double pc : res.periodic_coeffs) w_out.append(pc);
    
    out["powers"] = p_out;
    out["coeffs"] = c_out;
    out["periodic_coeffs"] = w_out;
    
    return py::make_tuple(out, res.mse);
}

// Wrapper for refine_periodic_rational_cpp (optional sample_weight - S5-9)
static py::dict refine_periodic_rational_wrapper(
    py::array_t<double> x_arr,
    py::array_t<double> y_arr,
    double omega0,
    double c0,
    int steps = 200,
    double lr = 0.05,
    py::object sample_weight = py::none()
) {
    auto x_arr_c = ensure_f64_c(x_arr);
    auto y_arr_c = ensure_f64_c(y_arr);
    auto x_buf = x_arr_c.request();
    auto y_buf = y_arr_c.request();
    // §3.429: rank/shape validation (see refine_frequencies_wrapper).
    if (x_buf.ndim != 1 || y_buf.ndim != 1) {
        throw std::invalid_argument("x and y must be 1D arrays");
    }
    if (x_buf.size != y_buf.size) {
        throw std::invalid_argument("x and y lengths must match");
    }
    if (x_buf.size == 0) {
        throw std::invalid_argument("x and y must be non-empty");
    }
    // P-89: owned inputs — the GIL is released around the solver below.
    const Eigen::VectorXd x = Eigen::Map<const Eigen::VectorXd>(
        static_cast<const double*>(x_buf.ptr), x_buf.size).eval();
    const Eigen::VectorXd y = Eigen::Map<const Eigen::VectorXd>(
        static_cast<const double*>(y_buf.ptr), y_buf.size).eval();
    Eigen::VectorXd sw = load_optional_vector_weights(
        sample_weight, static_cast<int>(y_buf.size), "sample_weight"
    );

    sr::PeriodicRationalResult res;
    {
        py::gil_scoped_release release;
        res = sr::refine_periodic_rational_cpp(x, y, omega0, c0, steps, lr, sw);
    }
    
    py::dict out;
    out["omega"] = res.omega;
    out["c"] = res.c;
    out["a"] = res.a;
    out["b"] = res.b;
    out["d"] = res.d;
    out["e"] = res.e;
    out["mse"] = res.mse;
    out["success"] = res.success;
    
    return out;
}

// Wrapper for iterative_elastic_net (optional sample_weight / y_weights for S5-9)
static py::object iterative_elastic_net_wrapper(py::array_t<double> X_arr, py::array_t<double> y_arr, 
                                        double l1_weight, double l2_weight, 
                                        int n_starts = 3, int n_iterations = 3,
                                        double prune_threshold = 0.05, int max_iter = 1000,
                                        py::object sample_weight = py::none(),
                                        unsigned int seed = 42,
                                        bool return_diagnostics = false) {
    auto X_arr_c = ensure_f64_c(X_arr);
    auto y_arr_c = ensure_f64_c(y_arr);
    auto X_buf = X_arr_c.request();
    auto y_buf = y_arr_c.request();
    // §3.99: reject rank/shape reinterpretation before Eigen mapping.
    if (X_buf.ndim != 2 || y_buf.ndim > 1) {
        throw std::invalid_argument("X must be 2D and y must be 1D");
    }
    if (y_buf.size != X_buf.shape[0]) {
        throw std::invalid_argument("X and y row counts must match");
    }
    if (!std::isfinite(l1_weight) || !std::isfinite(l2_weight) || l1_weight < 0 || l2_weight < 0) {
        throw std::invalid_argument("l1_weight/l2_weight must be finite and non-negative");
    }
    if (max_iter <= 0 || n_starts <= 0 || n_iterations <= 0) {
        throw std::invalid_argument("iteration/start counts must be positive");
    }
    // M-303: prune_threshold had no validation (NaN/negative silently
    // changed pruning). Finite non-negative required; l1/l2/alpha already
    // guarded above and at §3.400.
    if (!std::isfinite(prune_threshold) || prune_threshold < 0) {
        throw std::invalid_argument("prune_threshold must be finite and non-negative");
    }
    // §3.315: reject non-finite X/y at the FFI boundary (was silent NaN
    // propagation; lasso fail-louds via §3.400, elastic net had no backstop).
    // Matches the run_evolution §3.318 contract.
    {
        const double* xp = static_cast<const double*>(X_buf.ptr);
        for (ssize_t i = 0, n = X_buf.size; i < n; ++i) {
            if (!std::isfinite(xp[i])) {
                throw std::invalid_argument("X must contain only finite values");
            }
        }
        const double* yp = static_cast<const double*>(y_buf.ptr);
        for (ssize_t i = 0, n = y_buf.size; i < n; ++i) {
            if (!std::isfinite(yp[i])) {
                throw std::invalid_argument("y must contain only finite values");
            }
        }
    }
    
    int n = X_buf.shape[0];
    int p = X_buf.shape[1];
    
    // P-89: own X/y before releasing the GIL. The mapped views above alias
    // caller memory; the solve below can run for many milliseconds.
    const Eigen::MatrixXd X_owned = Eigen::Map<
        const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
            static_cast<const double*>(X_buf.ptr), n, p);
    const Eigen::VectorXd y_owned = Eigen::Map<const Eigen::VectorXd>(
        static_cast<const double*>(y_buf.ptr), y_buf.size).eval();

    Eigen::VectorXd sw;
    if (!sample_weight.is_none()) {
        // §3.100: forcecast/contiguous + finite/nonnegative/positive-total.
        auto w_arr = ensure_f64_c(sample_weight);
        auto w_buf = w_arr.request();
        if (w_buf.ndim != 1 || static_cast<int>(w_buf.size) != static_cast<int>(y_buf.size)) {
            throw std::invalid_argument("sample_weight length must match y");
        }
        sw = Eigen::Map<Eigen::VectorXd>(static_cast<double*>(w_buf.ptr), w_buf.size);
        for (int i = 0; i < sw.size(); ++i) {
            if (!std::isfinite(sw(i)) || sw(i) < 0) {
                throw std::invalid_argument("sample_weight must be finite and non-negative");
            }
        }
        if (sw.sum() <= 0 || !std::isfinite(sw.sum())) {
            throw std::invalid_argument("sample_weight must have positive total");
        }
    }

    sr::ElasticNetResult res;
    {
        py::gil_scoped_release release;
        res = sr::iterative_elastic_net(
            X_owned, y_owned, l1_weight, l2_weight, n_starts, n_iterations,
            prune_threshold, max_iter, sw, seed);
    }
    
    py::list w_out;
    for (int i = 0; i < res.weights.size(); ++i) {
        w_out.append(res.weights(i));
    }

    // M-338: optional convergence diagnostics (default off ⇒ legacy 2-tuple).
    if (return_diagnostics) {
        py::dict out;
        out["weights"] = w_out;
        out["mse"] = res.mse;
        out["iters_done"] = res.iters_done;
        out["converged"] = res.converged;
        out["penalized_objective"] = res.penalized_objective;
        return out;
    }
    return py::make_tuple(w_out, res.mse);
}

// Wrapper for lasso_coordinate_descent (optional sample_weight via sqrt scaling)
static py::list lasso_coordinate_descent_wrapper(py::array_t<double> X_arr, py::array_t<double> y_arr,
                                          double alpha, int max_iter = 1000, double tol = 1e-4,
                                          py::object sample_weight = py::none()) {
    auto X_arr_c = ensure_f64_c(X_arr);
    auto y_arr_c = ensure_f64_c(y_arr);
    auto X_buf = X_arr_c.request();
    auto y_buf = y_arr_c.request();
    // §3.99: reject rank/shape reinterpretation before Eigen mapping.
    if (X_buf.ndim != 2 || y_buf.ndim > 1) {
        throw std::invalid_argument("X must be 2D and y must be 1D");
    }
    if (y_buf.size != X_buf.shape[0]) {
        throw std::invalid_argument("X and y row counts must match");
    }
    if (!std::isfinite(alpha) || alpha < 0 || !std::isfinite(tol) || tol <= 0 || max_iter <= 0) {
        throw std::invalid_argument("alpha/tol/max_iter must be finite and positive (alpha>=0)");
    }
    // §3.315: reject non-finite X/y at the FFI boundary (previously only the
    // §3.400 result check caught these, after wasted compute). Same contract
    // as iterative_elastic_net above and run_evolution §3.318.
    {
        const double* xp = static_cast<const double*>(X_buf.ptr);
        for (ssize_t i = 0, n = X_buf.size; i < n; ++i) {
            if (!std::isfinite(xp[i])) {
                throw std::invalid_argument("X must contain only finite values");
            }
        }
        const double* yp = static_cast<const double*>(y_buf.ptr);
        for (ssize_t i = 0, n = y_buf.size; i < n; ++i) {
            if (!std::isfinite(yp[i])) {
                throw std::invalid_argument("y must contain only finite values");
            }
        }
    }
    
    int n = X_buf.shape[0];
    int p = X_buf.shape[1];
    
    // §3.309 + P-89: own X (the map aliased caller memory, and the weight
    // scaling below mutates it in place), so the GIL can be released around
    // the solve and the caller's array is never modified.
    Eigen::MatrixXd X = Eigen::Map<
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
            static_cast<double*>(X_buf.ptr), n, p);
    // §3.309: copy y to owned VectorXd before applying sample weights so caller's y is never mutated in place
    Eigen::VectorXd y = Eigen::Map<Eigen::VectorXd>(static_cast<double*>(y_buf.ptr), y_buf.size);
    Eigen::VectorXd sw;
    bool have_sw = false;
    if (!sample_weight.is_none()) {
        // §3.100: forcecast/contiguous + finite/nonnegative/positive-total.
        auto w_arr = ensure_f64_c(sample_weight);
        auto w_buf = w_arr.request();
        if (w_buf.ndim != 1 || static_cast<int>(w_buf.size) != n) {
            throw std::invalid_argument("sample_weight length must match y");
        }
        Eigen::VectorXd sw_tmp = Eigen::Map<Eigen::VectorXd>(static_cast<double*>(w_buf.ptr), w_buf.size);
        for (int i = 0; i < sw_tmp.size(); ++i) {
            if (!std::isfinite(sw_tmp(i)) || sw_tmp(i) < 0) {
                throw std::invalid_argument("sample_weight must be finite and non-negative");
            }
        }
        if (sw_tmp.sum() <= 0 || !std::isfinite(sw_tmp.sum())) {
            throw std::invalid_argument("sample_weight must have positive total");
        }
        sw = sw_tmp;
        have_sw = true;
        sr::apply_sqrt_sample_weights(X, y, sw);
    }

    // §3.96: alpha=0/l2=0 is plain OLS — direct QR solve, not slow CD.
    // Nonzero l2 means "iterative LASSO" is actually elastic net (shrinkage
    // documented at the Python API); result stays shrinkage-biased by design.
    if (alpha == 0.0) {
        Eigen::VectorXd w;
        {
            py::gil_scoped_release release;
            w = sr::solve_linear(X, y);
        }
        py::list w_out;
        for (int i = 0; i < w.size(); ++i) {
            w_out.append(w(i));
        }
        return w_out;
    }
    sr::ElasticNetResult res;
    {
        py::gil_scoped_release release;
        res = sr::elastic_net_cd_cpp(X, y, alpha, 0.0, max_iter, tol,
                                     Eigen::VectorXd(), have_sw ? sw : Eigen::VectorXd());
    }
    // §3.400: fail loud on non-finite results (was silent zero weights).
    // Covers non-finite X/y as well as finite-but-unsolvable scale
    // (e.g. 1e200 magnitudes overflowing the residual norm).
    if (!std::isfinite(res.mse)) {
        throw std::invalid_argument(
            "lasso_coordinate_descent: X/y must be finite with solvable scale");
    }
    
    py::list w_out;
    for (int i = 0; i < res.weights.size(); ++i) {
        w_out.append(res.weights(i));
    }
    
    return w_out;
}

// M-300: gate-mode diagnostics — soft weights, dominant op, and the effective
// temperature that produced them, reported together.
static py::dict arithmetic_gate_info_wrapper(double beta, double gamma) {
    auto info = sr::arithmetic_gate_info(beta, gamma);
    py::dict out;
    py::list w;
    for (int k = 0; k < 4; ++k) w.append(info.w[k]);
    out["weights"] = w;
    out["dominant"] = info.dominant;
    out["temperature"] = info.temperature;
    return out;
}

// Wrapper for simplify_formula_cpp.
// Extra kwargs (use_nsimplify, use_identities, approximate_trig, ratios) are
// accepted for Python API compatibility with the sympy path but ignored in C++
// (graph identities always run via simplify_ast_advanced).
static std::string simplify_formula_wrapper(
    std::string formula_str,
    double int_tol = 1e-5,
    double zero_tol = 1e-8,
    int max_passes = 6,
    bool /*use_nsimplify*/ = true,
    bool /*use_identities*/ = true,
    bool /*approximate_trig*/ = false,
    double /*dominant_trig_ratio*/ = 0.9,
    double /*small_term_ratio*/ = 0.08,
    int n_features = 1
) {
    // §3.335: standalone helpers run at the scoring/display policy temperature
    // (100.0), never at whatever TLS a prior engine run left behind — soft-gate
    // fold/print decisions would otherwise flip with caller history.
    sr::ScopedArithmeticTemperature scoped_simplify_temp(100.0);
    return sr::simplify_formula_cpp(
        formula_str, int_tol, zero_tol, max_passes, n_features
    );
}

static std::string simplify_formula_cpp_wrapper(std::string formula_str) {
    // §3.335: same policy-temperature isolation as above.
    sr::ScopedArithmeticTemperature scoped_simplify_temp(100.0);
    return sr::simplify_formula_cpp(formula_str);
}

// Wrapper for formula_to_seed_graph_cpp
static py::dict formula_to_seed_graph_wrapper(std::string formula_str) {
    sr::IndividualGraph graph = sr::formula_to_graph(formula_str);

    py::dict result;
    py::list nodes_list;
    for (const auto& node : graph.nodes) {
        py::dict ndict;
        ndict["type"] = static_cast<int>(node.type);
        ndict["feature_idx"] = node.feature_idx;
        ndict["value"] = node.value;
        ndict["unary_op"] = static_cast<int>(node.unary_op);
        ndict["binary_op"] = static_cast<int>(node.binary_op);
        ndict["p"] = node.p;
        ndict["omega"] = node.omega;
        ndict["phi"] = node.phi;
        ndict["amplitude"] = node.amplitude;
        ndict["beta"] = node.beta;
        ndict["gamma"] = node.gamma;
        ndict["tau"] = node.tau;
        ndict["left_child"] = node.left_child;
        ndict["right_child"] = node.right_child;
        nodes_list.append(ndict);
    }

    py::list weights_list;
    for (double w : graph.output_weights) {
        weights_list.append(w);
    }

    result["nodes"] = nodes_list;
    result["output_weights"] = weights_list;
    result["output_bias"] = graph.output_bias;
    return result;
}

// Wrapper for snap_formula_floats_cpp
static std::string snap_formula_floats_wrapper(std::string formula_str, int n_features = 1) {
    // §3.335: same policy-temperature isolation (simplify + display path).
    sr::ScopedArithmeticTemperature scoped_snap_temp(100.0);
    sr::IndividualGraph graph = sr::formula_to_graph(formula_str);
    sr::simplify_ast(graph);
    return sr::get_formula_string(graph, n_features);
}

// Wrapper for reduce_formula_noise_cpp (Phase 6: optional y_weights + holdout fidelity).
static std::string reduce_formula_noise_wrapper(
    std::string formula_str,
    py::list X_list,
    py::array_t<double> y_array,
    py::object y_weights = py::none(),
    double holdout_fraction = 0.0,
    double relative_slack = 0.10
) {
    auto y_contig = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(y_array);
    if (!y_contig) {
        throw std::runtime_error("y must be convertible to a contiguous float64 array");
    }
    auto y_buf = y_contig.request();
    // §3.429: require 1D y and 1D X entries with matching lengths. Previously
    // X entries were mapped purely by size, so a short/long feature silently
    // produced a degenerate reduction ("0") instead of an error — inconsistent
    // with eval_formula_exact's §3.313/§3.314 contract.
    if (y_buf.ndim != 1) {
        throw std::invalid_argument("y must be a 1D array for reduce_formula_noise");
    }
    double* y_ptr = static_cast<double*>(y_buf.ptr);
    Eigen::Map<Eigen::ArrayXd> y(y_ptr, y_buf.size);

    std::vector<Eigen::ArrayXd> X;
    for (auto item : X_list) {
        auto arr = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(item);
        if (!arr) {
            throw std::runtime_error("X_list entries must be convertible to contiguous float64 arrays");
        }
        auto buf = arr.request();
        if (buf.ndim != 1) {
            throw std::invalid_argument("X_list entries must be 1D arrays");
        }
        if (buf.size != y_buf.size) {
            throw std::invalid_argument("X_list entry length must match y");
        }
        double* ptr = static_cast<double*>(buf.ptr);
        X.emplace_back(Eigen::Map<Eigen::ArrayXd>(ptr, buf.size));
    }
    
    const Eigen::ArrayXd* w_ptr = nullptr;
    Eigen::ArrayXd w_owned;
    if (!y_weights.is_none()) {
        auto w_arr = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(y_weights);
        if (!w_arr) {
            throw std::runtime_error("y_weights must be convertible to a contiguous float64 array");
        }
        auto w_buf = w_arr.request();
        if (w_buf.size != y_buf.size) {
            throw std::runtime_error(
                "y_weights length does not match y length for reduce_formula_noise"
            );
        }
        w_owned = Eigen::Map<Eigen::ArrayXd>(static_cast<double*>(w_buf.ptr), w_buf.size);
        w_ptr = &w_owned;
    }
    
    // §3.335: policy-temperature isolation (see simplify wrappers above).
    sr::ScopedArithmeticTemperature scoped_reduce_temp(100.0);
    return sr::reduce_formula_noise_cpp(
        formula_str, X, y, w_ptr, holdout_fraction, relative_slack
    );
}


// S5-10 diagnostics: exact parse-tree evaluation (protected div/pow). Ranking uses graph path (S5-2).
static py::array_t<double> eval_formula_exact_wrapper(const std::string& formula, py::list X_list) {
    std::vector<Eigen::ArrayXd> X;
    int n = -1;
    for (auto item : X_list) {
        auto arr = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(item);
        if (!arr) throw std::runtime_error("X_list entries must be float64 arrays");
        auto buf = arr.request();
        // §3.313 / §3.314: require X entries to be 1D vectors
        if (buf.ndim != 1) throw std::invalid_argument("X_list entries must be 1D arrays");
        if (n < 0) n = static_cast<int>(buf.size);
        if (static_cast<int>(buf.size) != n) throw std::runtime_error("X feature lengths mismatch");
        X.emplace_back(Eigen::Map<Eigen::ArrayXd>(static_cast<double*>(buf.ptr), buf.size));
    }
    if (n <= 0) throw std::runtime_error("empty X");
    // §3.310: X is owned above and the parser/evaluator touch no Python state,
    // so the walk can run with the GIL released. The thread-local arena in
    // evaluate_parse_node_exact keeps this allocation-free per thread.
    Eigen::ArrayXd out;
    {
        py::gil_scoped_release release;
        auto root = parse_formula_exact(formula);
        out = evaluate_parse_node_exact(root, X, n);
    }
    py::array_t<double> result(n);
    auto rbuf = result.request();
    Eigen::Map<Eigen::ArrayXd>(static_cast<double*>(rbuf.ptr), n) = out;
    return result;
}

PYBIND11_MODULE(_core, m) {
    m.doc() = "Fast C++ core for Glassbox Symbolic Regression";
    m.def("score_formula_candidates", &score_formula_candidates_cpp,
          "Parse and score formulas with affine scaling using OpenMP. "
          "Optional fit_weights/val_weights enable Phase 2 weighted affine fit "
          "and weighted validation metrics (primary mse/r2 become weighted).",
          py::arg("formulas"), py::arg("X_fit"), py::arg("y_fit"),
          py::arg("X_val"), py::arg("y_val"), py::arg("num_threads")=-1,
          py::arg("fit_weights")=py::none(), py::arg("val_weights")=py::none());
    // S6-1: align raw _core defaults with sklearn GlassboxRegressor (pop=100, islands=8).
    // E9/S6-2: elite_size and seed_fraction are exposed (defaults match EvolutionConfig).
    m.def("run_evolution", &run_evolution_cpp, "Runs the evolutionary algorithm natively in C++",
          py::arg("X_list"), py::arg("y"), py::arg("pop_size")=100, py::arg("generations")=1000, 
          py::arg("early_stop_mse")=1e-6, py::arg("seed_omegas")=py::list(),
          py::arg("timeout_seconds")=120,
          py::arg("op_priors")=py::list(),
          py::arg("allowed_unary_ops")=py::list(),
          py::arg("binary_op_priors")=py::list(),
          py::arg("allowed_binary_ops")=py::list(),
          py::arg("p_min")=-2.0,
          py::arg("p_max")=3.0,
          py::arg("use_nsga2")=false,
          py::arg("num_islands")=8,
          py::arg("migration_interval")=25,
          py::arg("migration_size")=2,
          py::arg("input_units")=py::list(),
          py::arg("output_units")=py::list(),
          py::arg("dim_penalty_weight")=0.1,
          py::arg("arithmetic_temperature")=5.0,
          py::arg("trace_path")="",
          py::arg("trace_include_formulas")=false,
          py::arg("use_staged_schedule")=true,
          py::arg("topology_phase_generations")=40,
          py::arg("topology_phase_mutation_boost")=1.5,
          py::arg("topology_refine_interval")=20,
          py::arg("use_adaptive_restart")=true,
          py::arg("stagnation_window")=40,
          py::arg("stagnation_min_improvement")=1e-5,
          py::arg("diversity_floor")=0.25,
          py::arg("restart_fraction")=0.25,
          py::arg("post_restart_mutation_boost")=1.5,
          py::arg("random_seed")=-1,
          py::arg("acceptable_mse")=1e-8,
          py::arg("acceptable_complexity")=15,
          py::arg("early_stop_max_nodes")=50,
          py::arg("num_threads")=-1,
          py::arg("multi_op_priors")=py::list(),
          py::arg("multi_allowed_unary_ops")=py::list(),
          py::arg("multi_binary_op_priors")=py::list(),
          py::arg("multi_allowed_binary_ops")=py::list(),
          py::arg("multi_seed_omegas")=py::list(),
          py::arg("seed_graphs_py")=py::list(),
          py::arg("y_weights")=py::none(),
          py::arg("loss_mode")="mse",
          py::arg("huber_delta")=-1.0,
          py::arg("trim_fraction")=0.1,
          py::arg("elite_size")=10,
          py::arg("seed_fraction")=0.5,
          py::arg("macro_mutation_rate")=0.15,
          py::arg("mutation_rate_structural")=0.3,
          py::arg("mutation_rate_parametric")=0.5,
          py::arg("crossover_rate")=0.3,
          py::arg("explorer_fraction")=0.2,
          py::arg("use_lm_inner_optimizer")=true,
          py::arg("lm_fallback_to_adam")=true,
          py::arg("macro_mode_weights")=py::list(),
          py::arg("gate_mode_priors")=py::list(),
          py::arg("multi_gate_mode_priors")=py::list(),
          py::arg("debug_force_deadline")=false);

    m.def("refine_frequencies", &refine_frequencies_wrapper,
          "Refines frequencies via Eigen varpro (optional sample_weight for WLS / S5-9)",
          py::arg("x"), py::arg("y"), py::arg("initial_omegas"),
          py::arg("steps")=100, py::arg("lr")=0.1, py::arg("sample_weight")=py::none());
    m.def("refine_powers", &refine_powers_model_wrapper,
          "Refines powers via Eigen varpro (optional sample_weight for WLS / S5-9)",
          py::arg("x"), py::arg("y"), py::arg("initial_powers"), py::arg("initial_omegas"),
          py::arg("steps")=200, py::arg("lr")=0.05, py::arg("sample_weight")=py::none(),
          py::arg("p_min")=-2.0, py::arg("p_max")=5.0);
    m.def("refine_periodic_rational", &refine_periodic_rational_wrapper,
          "Refines periodic rational params via Eigen varpro (optional sample_weight / S5-9)",
          py::arg("x"), py::arg("y"), py::arg("omega0"), py::arg("c0"),
          py::arg("steps")=200, py::arg("lr")=0.05, py::arg("sample_weight")=py::none());
    m.def("eval_formula_exact", &eval_formula_exact_wrapper,
          "Exact parse-tree formula eval with protected division (S5-10 diagnostics)",
          py::arg("formula"), py::arg("X_list"));
    m.def("iterative_elastic_net", &iterative_elastic_net_wrapper,
          "Iterative Elastic Net for regularized pruning",
          py::arg("X"), py::arg("y"), py::arg("l1_weight"), py::arg("l2_weight"),
          py::arg("n_starts") = 3, py::arg("n_iterations") = 3,
          py::arg("prune_threshold") = 0.05, py::arg("max_iter") = 1000,
          py::arg("sample_weight") = py::none(), py::arg("seed") = 42,
          py::arg("return_diagnostics") = false);
    m.def("lasso_coordinate_descent", &lasso_coordinate_descent_wrapper,
          "LASSO regression using coordinate descent",
          py::arg("X"), py::arg("y"), py::arg("alpha"),
          py::arg("max_iter") = 1000, py::arg("tol") = 1e-4,
          py::arg("sample_weight") = py::none());
    m.def("arithmetic_gate_info", &arithmetic_gate_info_wrapper,
          "Soft-arithmetic gate diagnostics: blend weights, dominant op index "
          "(0=add,1=mul,2=div,3=sub) and the effective temperature",
          py::arg("beta"), py::arg("gamma"));
    m.def("simplify_formula", &simplify_formula_wrapper, "Simplifies a math formula string natively in C++",
          py::arg("formula_str"), py::arg("int_tol")=1e-5, py::arg("zero_tol")=1e-8, py::arg("max_passes")=6,
          py::arg("use_nsimplify")=true, py::arg("use_identities")=true, py::arg("approximate_trig")=false,
          py::arg("dominant_trig_ratio")=0.9, py::arg("small_term_ratio")=0.08, py::arg("n_features")=1);
    m.def("simplify_formula_cpp", &simplify_formula_cpp_wrapper, "Simplifies a math formula string natively in C++",
          py::arg("formula_str"));
    m.def("formula_to_seed_graph", &formula_to_seed_graph_wrapper, "Parse a formula into a seed graph dict",
          py::arg("formula_str"));
    m.def("formula_to_seed_graph_cpp", &formula_to_seed_graph_wrapper, "Alias for formula_to_seed_graph",
          py::arg("formula_str"));
    m.def("snap_formula_floats", &snap_formula_floats_wrapper, "Snaps display floats in a formula string",
          py::arg("formula_str"), py::arg("n_features")=1);
    m.def("snap_formula_floats_cpp", &snap_formula_floats_wrapper, "Alias for snap_formula_floats");
    m.def("reduce_formula_noise", &reduce_formula_noise_wrapper,
          "Greedy backward elimination of terms to reduce noise. "
          "Optional y_weights enable weighted BIC; holdout_fraction>0 adds "
          "unweighted holdout fidelity guard against over-pruning.",
          py::arg("formula_str"), py::arg("X_list"), py::arg("y"),
          py::arg("y_weights") = py::none(),
          py::arg("holdout_fraction") = 0.0,
          py::arg("relative_slack") = 0.10);
    m.def("reduce_formula_noise_cpp", &reduce_formula_noise_wrapper, "Alias for reduce_formula_noise",
          py::arg("formula_str"), py::arg("X_list"), py::arg("y"),
          py::arg("y_weights") = py::none(),
          py::arg("holdout_fraction") = 0.0,
          py::arg("relative_slack") = 0.10);
    // §3.230: expose the macro descendant-weight cleanup so regression tests
    // can verify the same helper the evolution loop uses.
    m.def("macro_zero_descendant_weights",
          [](py::dict graph, int left, int right) {
              std::vector<sr::OpNode> nodes;
              std::vector<double> weights;
              if (graph.contains("nodes")) {
                  for (auto item : graph["nodes"].cast<py::list>()) {
                      auto nd = item.cast<py::dict>();
                      sr::OpNode node;
                      if (nd.contains("type")) {
                          node.type = static_cast<sr::NodeType>(nd["type"].cast<int>());
                      }
                      if (nd.contains("left_child")) {
                          node.left_child = nd["left_child"].cast<int>();
                      }
                      if (nd.contains("right_child")) {
                          node.right_child = nd["right_child"].cast<int>();
                      }
                      nodes.push_back(node);
                  }
              }
              if (graph.contains("output_weights")) {
                  for (auto w : graph["output_weights"].cast<py::list>()) {
                      weights.push_back(w.cast<double>());
                  }
              }
              const int zeroed = sr::zero_composed_descendant_weights(
                  nodes, weights, left, right,
                  static_cast<int>(nodes.size()));
              py::dict out;
              py::list wlist;
              for (double w : weights) wlist.append(w);
              out["output_weights"] = wlist;
              out["zeroed"] = zeroed;
              return out;
          },
          py::arg("graph"), py::arg("left"), py::arg("right"));
    // §3.287: wrap-safe unary-op search hook. Returns the chosen op id or -1
    // when the allowed mask and the wrap constraints do not overlap.
    m.def("find_wrap_safe_unary_op",
          [](py::list node_types, py::list node_unary_ops, int child_idx,
             py::list allowed_ops, int seed) {
              sr::IndividualGraph g;
              const size_t n = std::min(node_types.size(), node_unary_ops.size());
              g.nodes.resize(n);
              for (size_t i = 0; i < n; ++i) {
                  g.nodes[i].type = static_cast<sr::NodeType>(
                      node_types[static_cast<py::ssize_t>(i)].cast<int>());
                  g.nodes[i].unary_op = static_cast<sr::UnaryOp>(
                      node_unary_ops[static_cast<py::ssize_t>(i)].cast<int>());
              }
              std::vector<char> allowed(6, 0);
              if (allowed_ops.empty()) {
                  std::fill(allowed.begin(), allowed.end(), 1);
              } else {
                  for (auto v : allowed_ops) {
                      int op = v.cast<int>();
                      if (op >= 0 && op < 6) allowed[static_cast<size_t>(op)] = 1;
                  }
              }
              std::vector<int> pool;
              for (int op = 0; op < 6; ++op) {
                  if (allowed[static_cast<size_t>(op)]) pool.push_back(op);
              }
              if (pool.empty()) return -1;
              std::mt19937 rng(static_cast<uint32_t>(seed));
              std::uniform_int_distribution<int> pick(
                  0, static_cast<int>(pool.size()) - 1);
              sr::UnaryOp out = sr::UnaryOp::Periodic;
              const bool ok = sr::find_wrap_safe_unary_op(
                  g, child_idx,
                  [&](sr::UnaryOp op) {
                      return allowed[static_cast<size_t>(op)] != 0;
                  },
                  [&]() {
                      return static_cast<sr::UnaryOp>(
                          pool[static_cast<size_t>(pick(rng))]);
                  },
                  out);
              return ok ? static_cast<int>(out) : -1;
          },
          py::arg("node_types"), py::arg("node_unary_ops"), py::arg("child_idx"),
          py::arg("allowed_ops"), py::arg("seed") = 0);
    // §3.298: gate-mode sampling hook for regression tests.
    m.def("sample_gate_modes",
          [](py::list priors, int n, int seed) {
              std::vector<double> p;
              for (auto v : priors) p.push_back(v.cast<double>());
              const auto cdf = sr::build_prior_cdf(p);
              std::mt19937 rng(static_cast<uint32_t>(seed));
              py::list out;
              for (int i = 0; i < n; ++i) {
                  out.append(sr::sample_gate_mode_from_cdf(cdf, rng));
              }
              return out;
          },
          py::arg("priors"), py::arg("n") = 100, py::arg("seed") = 0);
    // §3.297: expose collinear seed-weight merging for regression tests.
    m.def("dedupe_collinear_seed_weights",
          [](py::dict graph, py::list X_list) {
              std::vector<sr::OpNode> nodes;
              std::vector<double> weights;
              if (graph.contains("nodes")) {
                  for (auto item : graph["nodes"].cast<py::list>()) {
                      auto nd = item.cast<py::dict>();
                      sr::OpNode node;
                      if (nd.contains("type")) {
                          node.type = static_cast<sr::NodeType>(nd["type"].cast<int>());
                      }
                      if (nd.contains("feature_idx")) {
                          node.feature_idx = nd["feature_idx"].cast<int>();
                      }
                      if (nd.contains("value")) {
                          node.value = nd["value"].cast<double>();
                      }
                      if (nd.contains("unary_op")) {
                          node.unary_op = static_cast<sr::UnaryOp>(nd["unary_op"].cast<int>());
                      }
                      if (nd.contains("binary_op")) {
                          node.binary_op = static_cast<sr::BinaryOp>(nd["binary_op"].cast<int>());
                      }
                      if (nd.contains("p")) node.p = nd["p"].cast<double>();
                      if (nd.contains("omega")) node.omega = nd["omega"].cast<double>();
                      if (nd.contains("phi")) node.phi = nd["phi"].cast<double>();
                      if (nd.contains("amplitude")) node.amplitude = nd["amplitude"].cast<double>();
                      if (nd.contains("beta")) node.beta = nd["beta"].cast<double>();
                      if (nd.contains("gamma")) node.gamma = nd["gamma"].cast<double>();
                      if (nd.contains("tau")) node.tau = nd["tau"].cast<double>();
                      if (nd.contains("left_child")) {
                          node.left_child = nd["left_child"].cast<int>();
                      }
                      if (nd.contains("right_child")) {
                          node.right_child = nd["right_child"].cast<int>();
                      }
                      nodes.push_back(node);
                  }
              }
              if (graph.contains("output_weights")) {
                  for (auto w : graph["output_weights"].cast<py::list>()) {
                      weights.push_back(w.cast<double>());
                  }
              }
              sr::IndividualGraph ig;
              ig.nodes = std::move(nodes);
              ig.output_weights = std::move(weights);
              if (graph.contains("output_bias")) {
                  ig.output_bias = graph["output_bias"].cast<double>();
              }
              std::vector<Eigen::ArrayXd> X;
              int num_samples = 0;
              for (auto item : X_list) {
                  auto arr = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(item);
                  if (!arr) throw std::runtime_error("X entries must be float64 arrays");
                  auto buf = arr.request();
                  double* ptr = static_cast<double*>(buf.ptr);
                  X.emplace_back(Eigen::Map<Eigen::ArrayXd>(ptr, buf.size));
                  num_samples = static_cast<int>(buf.size);
              }
              // §3.354: seed preprocessing must not depend on the last engine's
              // published temperature. Evaluate at the canonical default so the
              // standalone helper is order-independent (the engine path binds
              // its own configured temperature around the same call).
              sr::ScopedArithmeticTemperature scoped_seed_temp(5.0);
              const int merged = sr::dedupe_collinear_output_columns(ig, X, num_samples);
              py::dict out;
              py::list wlist;
              for (double w : ig.output_weights) wlist.append(w);
              out["output_weights"] = wlist;
              out["output_bias"] = ig.output_bias;
              out["merged"] = merged;
              return out;
          },
          py::arg("graph"), py::arg("X_list"));
    // §3.103: robust crowding normalization is exposed for regression tests
    // and diagnostics; the evolution loop uses the same free function.
    m.def("robust_crowding_distances", &sr::robust_crowding_distances,
          py::arg("objective_0"), py::arg("objective_1"), py::arg("objective_2"),
          "Robust NSGA-II crowding distances for three objectives");
    // §3.391: build manifest — lets Python verify the loaded binary matches
    // current source (git commit), toolchain (C++ standard, OpenMP), and age.
#ifndef GB_BUILD_COMMIT
#define GB_BUILD_COMMIT unknown
#endif
#define GB_STR_(x) #x
#define GB_STR(x) GB_STR_(x)
    m.def("build_manifest", []() {
        py::dict manifest;
        manifest["git_commit"] = GB_STR(GB_BUILD_COMMIT);
        manifest["build_date"] = __DATE__;
        manifest["build_time"] = __TIME__;
        manifest["cxx_standard"] = __cplusplus;
#ifdef _OPENMP
        manifest["openmp"] = true;
        manifest["openmp_version"] = _OPENMP;
#else
        manifest["openmp"] = false;
        manifest["openmp_version"] = 0;
#endif
        return manifest;
    }, "Build manifest: source revision, build time, C++ standard, OpenMP flags of this binary");
}

