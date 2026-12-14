#include "benchmarks.hpp"
#include "optimizers.hpp"
#include "packing.hpp"

#include <atomic>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

static std::unordered_map<std::string, std::string> parse_args(int argc, char** argv) {
    std::unordered_map<std::string, std::string> m;
    for (int i = 2; i < argc; ++i) {
        std::string k = argv[i];
        if (k.rfind("--", 0) == 0 && i + 1 < argc) {
            m[k.substr(2)] = argv[++i];
        }
    }
    return m;
}

static std::string get_str(const std::unordered_map<std::string, std::string>& m, const std::string& k, const std::string& def) {
    auto it = m.find(k);
    return (it == m.end()) ? def : it->second;
}
static int get_int(const std::unordered_map<std::string, std::string>& m, const std::string& k, int def) {
    auto it = m.find(k);
    return (it == m.end()) ? def : std::stoi(it->second);
}
static long long get_ll(const std::unordered_map<std::string, std::string>& m, const std::string& k, long long def) {
    auto it = m.find(k);
    return (it == m.end()) ? def : std::stoll(it->second);
}
static double get_dbl(const std::unordered_map<std::string, std::string>& m, const std::string& k, double def) {
    auto it = m.find(k);
    return (it == m.end()) ? def : std::stod(it->second);
}

static opt::OptParams parse_params(const std::unordered_map<std::string, std::string>& args) {
    opt::OptParams p;
    p.t0           = get_dbl(args, "t0", p.t0);
    p.t_end        = get_dbl(args, "t_end", p.t_end);
    p.schedule     = get_str(args, "schedule", p.schedule);
    p.step_scale   = get_dbl(args, "step_scale", p.step_scale);
    p.pop_size     = get_int(args, "pop_size", p.pop_size);
    p.cx_rate      = get_dbl(args, "cx_rate", p.cx_rate);
    p.mut_rate     = get_dbl(args, "mut_rate", p.mut_rate);
    p.mut_scale    = get_dbl(args, "mut_scale", p.mut_scale);
    p.de_F         = get_dbl(args, "de_F", p.de_F);
    p.de_CR        = get_dbl(args, "de_CR", p.de_CR);
    p.penalty      = get_dbl(args, "penalty", p.penalty);
    p.sa_t0         = get_dbl(args, "sa_t0", p.sa_t0);
    p.sa_t_end      = get_dbl(args, "sa_t_end", p.sa_t_end);
    p.safety_margin = get_dbl(args, "margin", p.safety_margin);
    p.flip_prob     = get_dbl(args, "flip_prob", p.flip_prob);
    p.live_ms       = get_dbl(args, "live_ms", p.live_ms);
    return p;
}

static opt::RunResult dispatch_continuous(
    const std::string& algo, const opt::Problem& prob,
    opt::Budget budget, uint64_t seed, const opt::OptParams& par
) {
    if (algo == "random") return opt::run_random(prob, budget, seed);
    if (algo == "sa")     return opt::run_sa(prob, budget, seed, par);
    if (algo == "ga")     return opt::run_ga(prob, budget, seed, par);
    if (algo == "de")     return opt::run_de(prob, budget, seed, par);
    if (algo == "pso")    return opt::run_pso(prob, budget, seed, par);
    throw std::invalid_argument("Unknown continuous algo: " + algo);
}

static opt::SantaResult dispatch_santa(
    const std::string& algo, int n, opt::Budget budget,
    uint64_t seed, opt::OptParams par, bool record_frames
) {
    if (algo == "sa" || algo == "sa_soft") {
        par.soft_penalty = (algo == "sa_soft");
        return opt::run_santa_sa(n, budget, seed, par, nullptr, record_frames);
    }

    if (algo == "ga_sa") {
        // Memetic hybrid: 40% budget on GA-decoder, 60% budget on incremental SA polish
        opt::Budget b1{static_cast<long long>(budget.max_evals * 0.4), budget.max_time_ms * 0.4};
        opt::Budget b2{budget.max_evals - b1.max_evals, budget.max_time_ms - b1.max_time_ms};
        auto dec_prob = santa::make_santa_decoder_problem(n, par.safety_margin);
        auto r1 = opt::run_ga(dec_prob, b1, seed, par);
        auto init_st = santa::decode_radial(n, r1.best_x, par.safety_margin);

        par.soft_penalty = false;
        par.sa_t0 = std::min(par.sa_t0, 0.02); // lower initial temp since GA already found good layout
        auto r2 = opt::run_santa_sa(n, b2, seed + 1000003ULL, par, &init_st, record_frames);

        // Merge histories seamlessly
        std::vector<opt::HistoryPoint> merged = r1.history;
        for (const auto& pt : r2.history) {
            merged.push_back({r1.evals + pt.evals, r1.time_ms + pt.time_ms,
                              std::min(r1.best_val, pt.best_val)});
        }
        r2.history = std::move(merged);
        r2.evals += r1.evals;
        r2.time_ms += r1.time_ms;
        return r2;
    }

    // Population / random methods via either direct (3N + penalty) or radial decoder (2N always valid)
    bool use_decoder = (algo == "random" || algo == "ga_decoder" || algo == "de_decoder" || algo == "pso_decoder");
    std::string base_algo = algo;
    if (algo == "ga_direct" || algo == "ga_decoder") base_algo = "ga";
    else if (algo == "de_decoder") base_algo = "de";
    else if (algo == "pso_decoder") base_algo = "pso";

    auto prob = use_decoder
        ? santa::make_santa_decoder_problem(n, par.safety_margin)
        : santa::make_santa_direct_problem(n, par.penalty, par.safety_margin);

    auto r = dispatch_continuous(base_algo, prob, budget, seed, par);

    opt::SantaResult sr;
    sr.evals = r.evals;
    sr.time_ms = r.time_ms;
    sr.best_penalized = r.best_val;
    sr.history = std::move(r.history);
    sr.best_state = use_decoder
        ? santa::decode_radial(n, r.best_x, par.safety_margin)
        : santa::state_from_direct_vec(n, r.best_x, par.safety_margin);
    sr.raw_overlap = sr.best_state.total_overlap();
    sr.valid = (sr.raw_overlap == 0.0);
    if (sr.valid) sr.best_valid_score = sr.best_state.score();
    return sr;
}

template <typename Fn>
static void parallel_for(int count, int threads, Fn&& fn) {
    threads = std::max(1, std::min(threads, count));
    if (threads == 1) {
        for (int i = 0; i < count; ++i) fn(i);
        return;
    }
    std::atomic<int> next_idx{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) {
        pool.emplace_back([&]() {
            while (true) {
                int i = next_idx.fetch_add(1);
                if (i >= count) break;
                fn(i);
            }
        });
    }
    for (auto& th : pool) th.join();
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage:\n"
                  << "  opt_bench bench --problem sphere|rosenbrock|rastrigin|ackley|schwefel "
                  << "--dim 10 --algo sa|ga|de|pso|random --runs 20 --max_evals 20000 --out prefix\n"
                  << "  opt_bench santa --n 10 --algo sa|sa_soft|ga_direct|ga_decoder|ga_sa|de|de_decoder|pso|pso_decoder|random "
                  << "--runs 20 --max_time_ms 500 --out prefix\n";
        return 1;
    }

    std::string mode = argv[1];
    auto args = parse_args(argc, argv);
    auto par = parse_params(args);

    int runs = get_int(args, "runs", 20);
    int seed0 = get_int(args, "seed", 42);
    int threads = get_int(args, "threads", static_cast<int>(std::thread::hardware_concurrency()));
    opt::Budget budget{get_ll(args, "max_evals", 0), get_dbl(args, "max_time_ms", 0.0)};
    std::string out_prefix = get_str(args, "out", "results/run");
    std::string algo = get_str(args, "algo", "sa");

    fs::path out_path(out_prefix);
    if (out_path.has_parent_path()) fs::create_directories(out_path.parent_path());

    if (mode == "bench") {
        if (budget.max_evals == 0 && budget.max_time_ms == 0.0) budget.max_evals = 20000;
        std::string prob_name = get_str(args, "problem", "rastrigin");
        int dim = get_int(args, "dim", 10);
        auto prob = opt::make_benchmark(prob_name, dim);

        std::vector<opt::RunResult> results(runs);
        parallel_for(runs, threads, [&](int i) {
            results[i] = dispatch_continuous(algo, prob, budget, static_cast<uint64_t>(seed0 + i), par);
        });

        std::ofstream fsum(out_prefix + "_summary.csv");
        std::ofstream fhis(out_prefix + "_history.csv");
        fsum << std::setprecision(12) << "problem,dim,algo,seed,best_val,evals,time_ms\n";
        fhis << std::setprecision(12) << "problem,dim,algo,seed,eval,time_ms,best_val\n";
        for (int i = 0; i < runs; ++i) {
            int s = seed0 + i;
            fsum << prob_name << "," << dim << "," << algo << "," << s << ","
                 << results[i].best_val << "," << results[i].evals << "," << results[i].time_ms << "\n";
            for (const auto& pt : results[i].history) {
                fhis << prob_name << "," << dim << "," << algo << "," << s << ","
                     << pt.evals << "," << pt.time_ms << "," << pt.best_val << "\n";
            }
        }
        return 0;
    }

    if (mode == "santa") {
        if (budget.max_evals == 0 && budget.max_time_ms == 0.0) budget.max_time_ms = 500.0;
        int n = get_int(args, "n", 10);
        std::string frames_out = get_str(args, "frames_out", "");

        std::vector<opt::SantaResult> results(runs);
        parallel_for(runs, threads, [&](int i) {
            bool rec = (!frames_out.empty() && i == 0);
            results[i] = dispatch_santa(algo, n, budget, static_cast<uint64_t>(seed0 + i), par, rec);
        });

        std::ofstream fsum(out_prefix + "_summary.csv");
        std::ofstream fhis(out_prefix + "_history.csv");
        fsum << std::setprecision(12)
             << "n,algo,seed,best_valid_score,density,best_penalized,raw_overlap,valid,evals,time_ms\n";
        fhis << std::setprecision(12)
             << "n,algo,seed,eval,time_ms,best_val\n";

        int best_idx = -1;
        double best_sc = std::numeric_limits<double>::infinity();

        for (int i = 0; i < runs; ++i) {
            int s = seed0 + i;
            const auto& r = results[i];
            double dens = r.valid ? r.best_state.density() : 0.0;
            fsum << n << "," << algo << "," << s << ","
                 << (r.valid ? r.best_valid_score : -1.0) << "," << dens << ","
                 << r.best_penalized << "," << r.raw_overlap << ","
                 << (r.valid ? 1 : 0) << "," << r.evals << "," << r.time_ms << "\n";
            for (const auto& pt : r.history) {
                double v = std::isfinite(pt.best_val) ? pt.best_val : -1.0;
                fhis << n << "," << algo << "," << s << ","
                     << pt.evals << "," << pt.time_ms << "," << v << "\n";
            }
            if (r.valid && r.best_valid_score < best_sc) {
                best_sc = r.best_valid_score;
                best_idx = i;
            }
        }

        // Save the best valid packing (or run 0 if none valid)
        int pick = (best_idx >= 0) ? best_idx : 0;
        std::ofstream fpack(out_prefix + "_best_packing.csv");
        fpack << std::setprecision(15) << "tree_id,x,y,deg\n";
        const auto& st = results[pick].best_state;
        for (int k = 0; k < st.n; ++k) {
            double deg = st.poses[k].theta * (180.0 / opt::PI);
            fpack << k << "," << st.poses[k].x << "," << st.poses[k].y << "," << deg << "\n";
        }

        if (!frames_out.empty() && !results[0].frames.empty()) {
            fs::path fp(frames_out);
            if (fp.has_parent_path()) fs::create_directories(fp.parent_path());
            std::ofstream ff(frames_out);
            ff << std::setprecision(10) << "frame,eval,score,tree_id,x,y,deg\n";
            for (size_t fi = 0; fi < results[0].frames.size(); ++fi) {
                const auto& fr = results[0].frames[fi];
                for (size_t k = 0; k < fr.poses.size(); ++k) {
                    ff << fi << "," << fr.eval << "," << fr.score << "," << k << ","
                       << fr.poses[k].x << "," << fr.poses[k].y << ","
                       << fr.poses[k].theta * (180.0 / opt::PI) << "\n";
                }
            }
        }
        return 0;
    }

    std::cerr << "Unknown mode: " << mode << "\n";
    return 1;
}
