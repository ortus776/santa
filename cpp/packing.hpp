#pragma once

#include "benchmarks.hpp"
#include "tree_geometry.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace santa {

struct PackingState {
    int n = 0;
    double margin = 1e-6;
    std::vector<Pose> poses;
    std::vector<TreePoly> trees;

    PackingState() = default;
    explicit PackingState(int count, double safety_margin = 1e-6)
        : n(count), margin(safety_margin), poses(count), trees(count) {}

    void set_pose(int i, const Pose& p) {
        poses[i] = p;
        trees[i].update(p);
    }

    void update_all() {
        for (int i = 0; i < n; ++i) trees[i].update(poses[i]);
    }

    double side() const {
        if (n == 0) return 0.0;
        double min_x = trees[0].box.min_x, max_x = trees[0].box.max_x;
        double min_y = trees[0].box.min_y, max_y = trees[0].box.max_y;
        for (int i = 1; i < n; ++i) {
            min_x = std::min(min_x, trees[i].box.min_x);
            max_x = std::max(max_x, trees[i].box.max_x);
            min_y = std::min(min_y, trees[i].box.min_y);
            max_y = std::max(max_y, trees[i].box.max_y);
        }
        return std::max(max_x - min_x, max_y - min_y);
    }

    // Official Kaggle Santa 2025 per-N metric: s_N^2 / N
    double score() const {
        double s = side();
        return (s * s) / static_cast<double>(n);
    }

    // Packing efficiency: total tree area / bounding square area in (0, 1]
    double density() const {
        double s = side();
        return (s > 0.0) ? (n * TREE_AREA) / (s * s) : 0.0;
    }

    bool collides_any(int i, int count = -1) const {
        int m = (count < 0) ? n : count;
        for (int j = 0; j < m; ++j) {
            if (j != i && trees_overlap(trees[i], trees[j], margin)) return true;
        }
        return false;
    }

    double overlap_for(int i) const {
        double sum = 0.0;
        for (int j = 0; j < n; ++j) {
            if (j != i) sum += trees_penetration(trees[i], trees[j], margin);
        }
        return sum;
    }

    double total_overlap() const {
        double sum = 0.0;
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j)
                sum += trees_penetration(trees[i], trees[j], margin);
        return sum;
    }

    void center() {
        if (n == 0) return;
        double min_x = trees[0].box.min_x, max_x = trees[0].box.max_x;
        double min_y = trees[0].box.min_y, max_y = trees[0].box.max_y;
        for (int i = 1; i < n; ++i) {
            min_x = std::min(min_x, trees[i].box.min_x);
            max_x = std::max(max_x, trees[i].box.max_x);
            min_y = std::min(min_y, trees[i].box.min_y);
            max_y = std::max(max_y, trees[i].box.max_y);
        }
        double cx = 0.5 * (min_x + max_x);
        double cy = 0.5 * (min_y + max_y);
        for (int i = 0; i < n; ++i) {
            poses[i].x -= cx;
            poses[i].y -= cy;
        }
        update_all();
    }
};

// Always-valid radial greedy decoder:
// genome has length 2*N: [theta_0, phi_0, theta_1, phi_1, ..., theta_{N-1}, phi_{N-1}]
// Each tree k slides outward along ray phi_k from current centroid until free, then binary-searches back.
inline PackingState decode_radial(int n, const std::vector<double>& genome, double margin = 1e-6) {
    PackingState st(n, margin);
    if (n == 0) return st;

    st.set_pose(0, {0.0, 0.0, genome[0]});
    double sum_x = 0.0, sum_y = 0.0;

    for (int k = 1; k < n; ++k) {
        double theta = genome[2 * k];
        double phi   = genome[2 * k + 1];
        double dx = std::cos(phi), dy = std::sin(phi);
        double cx = sum_x / k, cy = sum_y / k;

        // Scan outward from centroid so the tree can still fit into inner cavities
        double step = 0.12;
        double r = 0.0;
        while (true) {
            st.set_pose(k, {cx + r * dx, cy + r * dy, theta});
            if (!st.collides_any(k, k)) break;
            r += step;
        }

        // Binary search to tighten contact along the ray
        if (r > 0.0) {
            double lo = std::max(0.0, r - step), hi = r;
            for (int it = 0; it < 12; ++it) {
                double mid = 0.5 * (lo + hi);
                st.set_pose(k, {cx + mid * dx, cy + mid * dy, theta});
                if (st.collides_any(k, k)) lo = mid;
                else hi = mid;
            }
            st.set_pose(k, {cx + hi * dx, cy + hi * dy, theta});
        }

        sum_x += st.poses[k].x;
        sum_y += st.poses[k].y;
    }

    st.center();
    return st;
}

// Convert direct 3*N vector [x_0, y_0, theta_0, ...] into a PackingState.
inline PackingState decode_direct(int n, const std::vector<double>& x, double margin = 1e-6) {
    PackingState st(n, margin);
    for (int i = 0; i < n; ++i) {
        st.set_pose(i, {x[3 * i], x[3 * i + 1], x[3 * i + 2]});
    }
    return st;
}

// Direct-encoding continuous problem (3*N variables) with smooth overlap penalty.
inline opt::Problem make_santa_direct_problem(int n, double penalty = 50.0, double margin = 1e-6) {
    double bound = 0.9 * std::sqrt(static_cast<double>(n)) + 0.6;
    opt::Problem p;
    p.name = "santa_direct_" + std::to_string(n);
    p.dim = 3 * n;
    p.lo = -bound;
    p.hi = bound;
    p.optimum = TREE_AREA;
    p.eval = [n, bound, penalty, margin](const std::vector<double>& x) {
        PackingState st(n, margin);
        for (int i = 0; i < n; ++i) {
            double theta = (x[3 * i + 2] / bound) * opt::PI; // map [-bound, bound] -> [-pi, pi]
            st.set_pose(i, {x[3 * i], x[3 * i + 1], theta});
        }
        double ov = st.total_overlap();
        double pen = (ov > 0.0) ? (penalty * ov + 4.0 * penalty * ov * ov) : 0.0;
        return st.score() + pen;
    };
    return p;
}

// Helper to convert direct-problem vector back to PackingState (matching the theta scaling above).
inline PackingState state_from_direct_vec(int n, const std::vector<double>& x, double margin = 1e-6) {
    double bound = 0.9 * std::sqrt(static_cast<double>(n)) + 0.6;
    PackingState st(n, margin);
    for (int i = 0; i < n; ++i) {
        double theta = (x[3 * i + 2] / bound) * opt::PI;
        st.set_pose(i, {x[3 * i], x[3 * i + 1], theta});
    }
    st.center();
    return st;
}

// Decoder-encoding continuous problem (2*N angles in [0, 2*pi]): always produces valid packings.
inline opt::Problem make_santa_decoder_problem(int n, double margin = 1e-6) {
    opt::Problem p;
    p.name = "santa_decoder_" + std::to_string(n);
    p.dim = 2 * n;
    p.lo = 0.0;
    p.hi = 2.0 * opt::PI;
    p.optimum = TREE_AREA;
    p.eval = [n, margin](const std::vector<double>& x) {
        return decode_radial(n, x, margin).score();
    };
    return p;
}

} // namespace santa
