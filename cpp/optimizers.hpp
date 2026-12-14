#pragma once

#include "benchmarks.hpp"
#include "packing.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace opt {

using Clock = std::chrono::steady_clock;

struct Budget {
    long long max_evals = 20000;
    double max_time_ms = 0.0; // 0 = no time limit
};

struct HistoryPoint {
    long long evals = 0;
    double time_ms = 0.0;
    double best_val = 0.0;
};

struct OptParams {
    // Simulated Annealing
    double t0 = -1.0;          // < 0 => auto-calibrate
    double t_end = 1e-4;
    std::string schedule = "exp"; // "exp", "linear", "cauchy"
    double step_scale = 0.15;

    // Genetic Algorithm
    int pop_size = 40;
    double cx_rate = 0.85;
    double mut_rate = 0.15;
    double mut_scale = 0.10;
    int tour_k = 3;
    double blx_alpha = 0.3;

    // Differential Evolution
    double de_F = 0.55;
    double de_CR = 0.7;

    // Particle Swarm Optimization
    double pso_w_start = 0.9;
    double pso_w_end = 0.4;
    double pso_c1 = 1.5;
    double pso_c2 = 1.5;

    // Santa 2025 specific
    double penalty = 50.0;
    bool soft_penalty = false;
    double sa_t0 = 0.06;
    double sa_t_end = 1e-5;
    double safety_margin = 1e-6;
    double flip_prob = 0.0; // probability of 180-deg flip around tree center (0, 0.3)
    double live_ms = 0.0;   // > 0 => stream live frames to stdout every live_ms ms
};

struct RunResult {
    double best_val = std::numeric_limits<double>::infinity();
    std::vector<double> best_x;
    long long evals = 0;
    double time_ms = 0.0;
    std::vector<HistoryPoint> history;
};

struct SantaFrame {
    long long eval = 0;
    double score = 0.0;
    std::vector<santa::Pose> poses;
};

struct SantaResult {
    double best_valid_score = std::numeric_limits<double>::infinity();
    double best_penalized = std::numeric_limits<double>::infinity();
    double raw_overlap = 0.0;
    bool valid = false;
    santa::PackingState best_state;
    long long evals = 0;
    double time_ms = 0.0;
    std::vector<HistoryPoint> history;
    std::vector<SantaFrame> frames;
};

struct Tracker {
    Budget budget;
    Clock::time_point start = Clock::now();
    long long evals = 0;
    double best_val = std::numeric_limits<double>::infinity();
    std::vector<HistoryPoint> history;
    long long next_log_eval = 1;
    double next_log_ms = 0.0;

    explicit Tracker(Budget b) : budget(b) {
        if (budget.max_time_ms > 0.0) next_log_ms = budget.max_time_ms / 60.0;
    }

    double elapsed_ms() const {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }

    double progress() const {
        double p = 0.0;
        if (budget.max_evals > 0)
            p = std::max(p, static_cast<double>(evals) / static_cast<double>(budget.max_evals));
        if (budget.max_time_ms > 0.0)
            p = std::max(p, elapsed_ms() / budget.max_time_ms);
        return std::clamp(p, 0.0, 1.0);
    }

    bool expired() const {
        if (budget.max_evals > 0 && evals >= budget.max_evals) return true;
        if (budget.max_time_ms > 0.0 && (evals & 63) == 0 && elapsed_ms() >= budget.max_time_ms)
            return true;
        return false;
    }

    void step(double candidate_val) {
        ++evals;
        if (candidate_val < best_val) best_val = candidate_val;

        bool should_log = false;
        if (budget.max_time_ms > 0.0 && budget.max_evals <= 0) {
            if ((evals & 63) == 0 || evals == 1) {
                double t = elapsed_ms();
                if (evals == 1 || t >= next_log_ms) {
                    should_log = true;
                    next_log_ms = t + budget.max_time_ms / 60.0;
                }
            }
        } else if (evals >= next_log_eval) {
            should_log = true;
            long long step_sz = std::max(1LL, static_cast<long long>(evals * 0.25));
            if (budget.max_evals > 0) step_sz = std::min(step_sz, std::max(1LL, budget.max_evals / 50));
            next_log_eval = evals + step_sz;
        }

        if (should_log) history.push_back({evals, elapsed_ms(), best_val});
    }

    void finish() {
        double t = elapsed_ms();
        if (history.empty() || history.back().evals != evals)
            history.push_back({evals, t, best_val});
    }
};

inline double cooling_temp(double t0, double t_end, double p, const std::string& schedule) {
    p = std::clamp(p, 0.0, 1.0);
    if (schedule == "linear") return t0 * (1.0 - p) + t_end * p;
    if (schedule == "cauchy") {
        double alpha = (t0 / std::max(t_end, 1e-12)) - 1.0;
        return t0 / (1.0 + alpha * p);
    }
    // default: exponential (geometric) cooling
    return t0 * std::pow(t_end / std::max(t0, 1e-12), p);
}

inline std::vector<double> random_vec(int dim, double lo, double hi, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> dist(lo, hi);
    std::vector<double> x(dim);
    for (double& v : x) v = dist(rng);
    return x;
}

// ---------- 1. Random Search (baseline) ----------
inline RunResult run_random(const Problem& prob, Budget budget, uint64_t seed) {
    std::mt19937_64 rng(seed);
    Tracker tr(budget);
    RunResult res;

    while (!tr.expired()) {
        auto x = random_vec(prob.dim, prob.lo, prob.hi, rng);
        double f = prob.eval(x);
        if (f < res.best_val) { res.best_val = f; res.best_x = x; }
        tr.step(f);
    }
    tr.finish();
    res.evals = tr.evals;
    res.time_ms = tr.elapsed_ms();
    res.history = std::move(tr.history);
    return res;
}

// ---------- 2. Simulated Annealing (continuous benchmarks) ----------
inline RunResult run_sa(const Problem& prob, Budget budget, uint64_t seed, const OptParams& par) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::normal_distribution<double> norm(0.0, 1.0);
    Tracker tr(budget);
    RunResult res;

    // Auto-calibrate initial temperature from a tiny random probe if t0 < 0
    double t0 = par.t0;
    auto cur_x = random_vec(prob.dim, prob.lo, prob.hi, rng);
    double cur_f = prob.eval(cur_x);
    res.best_val = cur_f;
    res.best_x = cur_x;
    tr.step(cur_f);

    if (t0 <= 0.0) {
        double fmin = cur_f, fmax = cur_f;
        for (int k = 0; k < 15 && !tr.expired(); ++k) {
            auto x = random_vec(prob.dim, prob.lo, prob.hi, rng);
            double f = prob.eval(x);
            if (f < res.best_val) { res.best_val = f; res.best_x = x; cur_x = x; cur_f = f; }
            fmin = std::min(fmin, f);
            fmax = std::max(fmax, f);
            tr.step(f);
        }
        t0 = std::clamp(0.25 * (fmax - fmin), 0.1, 5000.0);
    }

    double range = prob.hi - prob.lo;
    double mut_prob = std::min(1.0, 3.0 / static_cast<double>(prob.dim));
    std::vector<double> cand(prob.dim);

    while (!tr.expired()) {
        double p = tr.progress();
        double T = cooling_temp(t0, par.t_end, p, par.schedule);
        double sigma = par.step_scale * range * (0.005 + 0.995 * std::sqrt(T / t0));

        cand = cur_x;
        bool changed = false;
        for (int d = 0; d < prob.dim; ++d) {
            if (u01(rng) < mut_prob) {
                cand[d] = std::clamp(cand[d] + sigma * norm(rng), prob.lo, prob.hi);
                changed = true;
            }
        }
        if (!changed) {
            int d = static_cast<int>(rng() % prob.dim);
            cand[d] = std::clamp(cand[d] + sigma * norm(rng), prob.lo, prob.hi);
        }

        double f = prob.eval(cand);
        double delta = f - cur_f;
        if (delta <= 0.0 || u01(rng) < std::exp(-delta / std::max(T, 1e-12))) {
            cur_x = cand;
            cur_f = f;
        }
        if (f < res.best_val) { res.best_val = f; res.best_x = cand; }
        tr.step(f);
    }

    tr.finish();
    res.evals = tr.evals;
    res.time_ms = tr.elapsed_ms();
    res.history = std::move(tr.history);
    return res;
}

// ---------- 3. Real-coded Genetic Algorithm ----------
inline RunResult run_ga(const Problem& prob, Budget budget, uint64_t seed, const OptParams& par) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::normal_distribution<double> norm(0.0, 1.0);
    Tracker tr(budget);
    RunResult res;

    int P = std::max(4, par.pop_size);
    double range = prob.hi - prob.lo;

    std::vector<std::vector<double>> pop(P);
    std::vector<double> fit(P, std::numeric_limits<double>::infinity());

    for (int i = 0; i < P && !tr.expired(); ++i) {
        pop[i] = random_vec(prob.dim, prob.lo, prob.hi, rng);
        fit[i] = prob.eval(pop[i]);
        if (fit[i] < res.best_val) { res.best_val = fit[i]; res.best_x = pop[i]; }
        tr.step(fit[i]);
    }

    auto tournament = [&]() -> int {
        int best = static_cast<int>(rng() % P);
        for (int k = 1; k < par.tour_k; ++k) {
            int cand = static_cast<int>(rng() % P);
            if (fit[cand] < fit[best]) best = cand;
        }
        return best;
    };

    std::vector<std::vector<double>> next_pop(P);
    std::vector<double> next_fit(P);

    while (!tr.expired()) {
        // Elitism: keep top-1 individuals
        int e1 = static_cast<int>(std::min_element(fit.begin(), fit.end()) - fit.begin());
        next_pop[0] = pop[e1];
        next_fit[0] = fit[e1];

        double sigma = par.mut_scale * range * (1.0 - 0.85 * tr.progress());

        for (int i = 1; i < P && !tr.expired(); ++i) {
            int p1 = tournament();
            int p2 = tournament();
            std::vector<double> child(prob.dim);

            if (u01(rng) < par.cx_rate) {
                // BLX-alpha crossover
                for (int d = 0; d < prob.dim; ++d) {
                    double a = std::min(pop[p1][d], pop[p2][d]);
                    double b = std::max(pop[p1][d], pop[p2][d]);
                    double span = b - a;
                    double lo_c = a - par.blx_alpha * span;
                    double hi_c = b + par.blx_alpha * span;
                    child[d] = std::clamp(lo_c + u01(rng) * (hi_c - lo_c), prob.lo, prob.hi);
                }
            } else {
                child = pop[p1];
            }

            // Gaussian mutation
            for (int d = 0; d < prob.dim; ++d) {
                if (u01(rng) < par.mut_rate) {
                    child[d] = std::clamp(child[d] + sigma * norm(rng), prob.lo, prob.hi);
                }
            }

            double f = prob.eval(child);
            next_pop[i] = std::move(child);
            next_fit[i] = f;
            if (f < res.best_val) { res.best_val = f; res.best_x = next_pop[i]; }
            tr.step(f);
        }
        if (tr.expired()) break;
        pop.swap(next_pop);
        fit.swap(next_fit);
    }

    tr.finish();
    res.evals = tr.evals;
    res.time_ms = tr.elapsed_ms();
    res.history = std::move(tr.history);
    return res;
}

// ---------- 4. Differential Evolution (DE/rand/1/bin) ----------
inline RunResult run_de(const Problem& prob, Budget budget, uint64_t seed, const OptParams& par) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    Tracker tr(budget);
    RunResult res;

    int P = std::max(4, par.pop_size);
    std::vector<std::vector<double>> pop(P);
    std::vector<double> fit(P, std::numeric_limits<double>::infinity());

    for (int i = 0; i < P && !tr.expired(); ++i) {
        pop[i] = random_vec(prob.dim, prob.lo, prob.hi, rng);
        fit[i] = prob.eval(pop[i]);
        if (fit[i] < res.best_val) { res.best_val = fit[i]; res.best_x = pop[i]; }
        tr.step(fit[i]);
    }

    std::vector<double> trial(prob.dim);
    while (!tr.expired()) {
        for (int i = 0; i < P && !tr.expired(); ++i) {
            int a, b, c;
            do { a = static_cast<int>(rng() % P); } while (a == i);
            do { b = static_cast<int>(rng() % P); } while (b == i || b == a);
            do { c = static_cast<int>(rng() % P); } while (c == i || c == a || c == b);

            int j_rand = static_cast<int>(rng() % prob.dim);
            for (int d = 0; d < prob.dim; ++d) {
                if (u01(rng) < par.de_CR || d == j_rand) {
                    double v = pop[a][d] + par.de_F * (pop[b][d] - pop[c][d]);
                    trial[d] = std::clamp(v, prob.lo, prob.hi);
                } else {
                    trial[d] = pop[i][d];
                }
            }

            double f = prob.eval(trial);
            if (f <= fit[i]) {
                pop[i] = trial;
                fit[i] = f;
            }
            if (f < res.best_val) { res.best_val = f; res.best_x = trial; }
            tr.step(f);
        }
    }

    tr.finish();
    res.evals = tr.evals;
    res.time_ms = tr.elapsed_ms();
    res.history = std::move(tr.history);
    return res;
}

// ---------- 5. Particle Swarm Optimization ----------
inline RunResult run_pso(const Problem& prob, Budget budget, uint64_t seed, const OptParams& par) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    Tracker tr(budget);
    RunResult res;

    int P = std::max(4, par.pop_size);
    double vmax = 0.25 * (prob.hi - prob.lo);

    std::vector<std::vector<double>> x(P), v(P), pbest(P);
    std::vector<double> pfit(P, std::numeric_limits<double>::infinity());

    for (int i = 0; i < P && !tr.expired(); ++i) {
        x[i] = random_vec(prob.dim, prob.lo, prob.hi, rng);
        v[i] = random_vec(prob.dim, -0.5 * vmax, 0.5 * vmax, rng);
        double f = prob.eval(x[i]);
        pbest[i] = x[i];
        pfit[i] = f;
        if (f < res.best_val) { res.best_val = f; res.best_x = x[i]; }
        tr.step(f);
    }

    while (!tr.expired()) {
        double w = par.pso_w_start + (par.pso_w_end - par.pso_w_start) * tr.progress();
        for (int i = 0; i < P && !tr.expired(); ++i) {
            for (int d = 0; d < prob.dim; ++d) {
                double r1 = u01(rng), r2 = u01(rng);
                v[i][d] = w * v[i][d]
                        + par.pso_c1 * r1 * (pbest[i][d] - x[i][d])
                        + par.pso_c2 * r2 * (res.best_x[d] - x[i][d]);
                v[i][d] = std::clamp(v[i][d], -vmax, vmax);
                x[i][d] += v[i][d];
                if (x[i][d] < prob.lo) { x[i][d] = prob.lo; v[i][d] *= -0.5; }
                if (x[i][d] > prob.hi) { x[i][d] = prob.hi; v[i][d] *= -0.5; }
            }
            double f = prob.eval(x[i]);
            if (f < pfit[i]) { pfit[i] = f; pbest[i] = x[i]; }
            if (f < res.best_val) { res.best_val = f; res.best_x = x[i]; }
            tr.step(f);
        }
    }

    tr.finish();
    res.evals = tr.evals;
    res.time_ms = tr.elapsed_ms();
    res.history = std::move(tr.history);
    return res;
}

// ---------- Specialized Incremental SA for Santa 2025 ----------
inline SantaResult run_santa_sa(
    int n, Budget budget, uint64_t seed, const OptParams& par,
    const santa::PackingState* init_state = nullptr, bool record_frames = false
) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::normal_distribution<double> norm(0.0, 1.0);
    Tracker tr(budget);
    SantaResult res;

    // Initialize from provided state or best of 5 random greedy radial packings
    santa::PackingState st(n, par.safety_margin);
    if (init_state) {
        st = *init_state;
        st.margin = par.safety_margin;
        st.update_all();
    } else {
        double best_init = std::numeric_limits<double>::infinity();
        for (int k = 0; k < 5; ++k) {
            auto g = random_vec(2 * n, 0.0, 2.0 * PI, rng);
            auto cand = santa::decode_radial(n, g, par.safety_margin);
            if (cand.score() < best_init) { best_init = cand.score(); st = std::move(cand); }
        }
    }

    auto mean_r2 = [&]() {
        double min_x = st.trees[0].box.min_x, max_x = st.trees[0].box.max_x;
        double min_y = st.trees[0].box.min_y, max_y = st.trees[0].box.max_y;
        for (int i = 1; i < n; ++i) {
            min_x = std::min(min_x, st.trees[i].box.min_x);
            max_x = std::max(max_x, st.trees[i].box.max_x);
            min_y = std::min(min_y, st.trees[i].box.min_y);
            max_y = std::max(max_y, st.trees[i].box.max_y);
        }
        double cx = 0.5 * (min_x + max_x), cy = 0.5 * (min_y + max_y);
        double s = 0.0;
        for (int i = 0; i < n; ++i) {
            double dx = st.poses[i].x - cx, dy = st.poses[i].y - cy;
            s += dx * dx + dy * dy;
        }
        return s / static_cast<double>(n);
    };

    double cur_score = st.score();
    double cur_ov = st.total_overlap();
    double cur_r2 = mean_r2();

    if (cur_ov == 0.0) {
        res.best_valid_score = cur_score;
        res.best_state = st;
        res.valid = true;
    }
    res.best_penalized = cur_score;
    tr.step(res.best_valid_score);

    double next_frame_p = 0.0;
    if (record_frames && res.valid) {
        res.frames.push_back({tr.evals, res.best_valid_score, res.best_state.poses});
        next_frame_p = 0.03;
    }

    bool switched_to_polish = false;
    double next_live_ms = 0.0;
    double last_emitted_best = std::numeric_limits<double>::infinity();

    auto emit_live = [&](const char* tag, santa::PackingState snap, double temp_val) {
        snap.center();
        std::cout << std::setprecision(15) << tag << " " << tr.evals << " " << tr.elapsed_ms()
                  << " " << cur_score << " " << res.best_valid_score << " " << temp_val;
        for (int k = 0; k < n; ++k) {
            std::cout << " " << snap.poses[k].x << " " << snap.poses[k].y
                      << " " << (snap.poses[k].theta * (180.0 / PI));
        }
        std::cout << "\n" << std::flush;
    };

    if (par.live_ms > 0.0 && res.valid) {
        emit_live("LIVE", st, par.sa_t0);
        emit_live("BEST", res.best_state, par.sa_t0);
        last_emitted_best = res.best_valid_score;
        next_live_ms = par.live_ms;
    }

    while (!tr.expired()) {
        double p = tr.progress();
        bool soft_now = par.soft_penalty && (p < 0.88);

        // Switch from soft exploration to strict valid polish in final 12% of budget
        if (par.soft_penalty && !soft_now && !switched_to_polish && res.valid) {
            st = res.best_state;
            cur_score = st.score();
            cur_ov = 0.0;
            cur_r2 = mean_r2();
            switched_to_polish = true;
        }

        double T = cooling_temp(par.sa_t0, par.sa_t_end, p, par.schedule);
        double scale = 0.02 + 0.98 * std::sqrt(T / std::max(par.sa_t0, 1e-12));

        // Pick a tree: either 180-deg flip move, or 1 of the 4 standard local moves
        int idx = static_cast<int>(rng() % n);
        bool do_flip = (par.flip_prob > 0.0 && u01(rng) < par.flip_prob);
        double box_cx = 0.0, box_cy = 0.0;
        double move_u = do_flip ? 1.0 : u01(rng);
        if (!do_flip && move_u < 0.20) {
            int b_min_x = 0, b_max_x = 0, b_min_y = 0, b_max_y = 0;
            for (int i = 1; i < n; ++i) {
                if (st.trees[i].box.min_x < st.trees[b_min_x].box.min_x) b_min_x = i;
                if (st.trees[i].box.max_x > st.trees[b_max_x].box.max_x) b_max_x = i;
                if (st.trees[i].box.min_y < st.trees[b_min_y].box.min_y) b_min_y = i;
                if (st.trees[i].box.max_y > st.trees[b_max_y].box.max_y) b_max_y = i;
            }
            box_cx = 0.5 * (st.trees[b_min_x].box.min_x + st.trees[b_max_x].box.max_x);
            box_cy = 0.5 * (st.trees[b_min_y].box.min_y + st.trees[b_max_y].box.max_y);
            int choices[4] = {b_min_x, b_max_x, b_min_y, b_max_y};
            idx = choices[rng() % 4];
        }

        santa::Pose old_pose = st.poses[idx];
        santa::TreePoly old_tree = st.trees[idx];
        double old_ov_i = soft_now ? st.overlap_for(idx) : 0.0;

        santa::Pose np = old_pose;
        double pos_step = 0.25 * scale;
        double ang_step = 0.70 * PI * scale;

        if (do_flip) {
            // 180-degree flip around local geometric center (0, +0.3) + small jitter
            np.x += -0.6 * std::sin(old_pose.theta) + 0.35 * pos_step * norm(rng);
            np.y +=  0.6 * std::cos(old_pose.theta) + 0.35 * pos_step * norm(rng);
            np.theta += PI + 0.15 * ang_step * norm(rng);
        } else if (move_u < 0.20) {
            // Pull boundary tree slightly toward box center + small jitter
            double dx = box_cx - np.x, dy = box_cy - np.y;
            double pull = 0.08 * scale * u01(rng);
            np.x += dx * pull + 0.5 * pos_step * norm(rng);
            np.y += dy * pull + 0.5 * pos_step * norm(rng);
            np.theta += 0.5 * ang_step * norm(rng);
        } else if (move_u < 0.55) {
            np.x += pos_step * norm(rng);
            np.y += pos_step * norm(rng);
        } else if (move_u < 0.75) {
            np.theta += ang_step * norm(rng);
        } else {
            np.x += 0.7 * pos_step * norm(rng);
            np.y += 0.7 * pos_step * norm(rng);
            np.theta += 0.7 * ang_step * norm(rng);
        }

        st.set_pose(idx, np);

        bool accepted = false;
        if (!soft_now) {
            if (!st.collides_any(idx)) {
                double new_score = st.score();
                double new_r2 = mean_r2();
                double old_e = cur_score + 0.002 * cur_r2;
                double new_e = new_score + 0.002 * new_r2;
                double delta = new_e - old_e;
                if (delta <= 0.0 || u01(rng) < std::exp(-delta / std::max(T, 1e-12))) {
                    accepted = true;
                    cur_score = new_score;
                    cur_r2 = new_r2;
                    if (new_score < res.best_valid_score) {
                        res.best_valid_score = new_score;
                        res.best_penalized = new_score;
                        res.best_state = st;
                        res.valid = true;
                    }
                }
            }
        } else {
            double new_ov_i = st.overlap_for(idx);
            double new_ov = std::max(0.0, cur_ov - old_ov_i + new_ov_i);
            double new_score = st.score();
            double new_r2 = mean_r2();
            double lam = par.penalty * (0.1 + 4.0 * p * p);
            double old_e = cur_score + 0.002 * cur_r2 + lam * (cur_ov + 2.0 * cur_ov * cur_ov);
            double new_e = new_score + 0.002 * new_r2 + lam * (new_ov + 2.0 * new_ov * new_ov);
            double delta = new_e - old_e;
            if (delta <= 0.0 || u01(rng) < std::exp(-delta / std::max(T, 1e-12))) {
                accepted = true;
                cur_score = new_score;
                cur_ov = new_ov;
                cur_r2 = new_r2;
                if (new_ov == 0.0 && new_score < res.best_valid_score) {
                    res.best_valid_score = new_score;
                    res.best_penalized = new_score;
                    res.best_state = st;
                    res.valid = true;
                }
            }
        }

        if (!accepted) {
            st.poses[idx] = old_pose;
            st.trees[idx] = old_tree;
        }

        tr.step(res.best_valid_score);
        if (par.live_ms > 0.0 && (tr.evals & 1023) == 0) {
            double t_now = tr.elapsed_ms();
            if (t_now >= next_live_ms) {
                next_live_ms = t_now + par.live_ms;
                emit_live("LIVE", st, T);
                if (res.valid && res.best_valid_score < last_emitted_best) {
                    emit_live("BEST", res.best_state, T);
                    last_emitted_best = res.best_valid_score;
                }
            }
        }
        if (record_frames && res.valid && p >= next_frame_p) {
            auto snap = res.best_state;
            snap.center();
            res.frames.push_back({tr.evals, res.best_valid_score, snap.poses});
            next_frame_p += 0.03;
        }
    }

    if (res.valid) {
        res.best_state.center();
        res.raw_overlap = res.best_state.total_overlap();
        res.best_valid_score = res.best_state.score();
        if (par.live_ms > 0.0) {
            emit_live("LIVE", res.best_state, par.sa_t_end);
            emit_live("BEST", res.best_state, par.sa_t_end);
        }
    } else {
        res.best_state = st;
        res.best_state.center();
        res.raw_overlap = res.best_state.total_overlap();
    }
    if (record_frames && res.valid) {
        res.frames.push_back({tr.evals, res.best_valid_score, res.best_state.poses});
    }

    tr.finish();
    res.evals = tr.evals;
    res.time_ms = tr.elapsed_ms();
    res.history = std::move(tr.history);
    return res;
}

} // namespace opt
