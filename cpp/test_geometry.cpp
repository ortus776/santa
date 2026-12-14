#include "benchmarks.hpp"
#include "packing.hpp"
#include "tree_geometry.hpp"

#include <cassert>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

static void test_benchmarks() {
    auto near0 = [](double v, double eps = 1e-6) { return std::abs(v) < eps; };

    assert(near0(opt::make_benchmark("sphere", 5).eval({0, 0, 0, 0, 0})));
    assert(near0(opt::make_benchmark("rosenbrock", 5).eval({1, 1, 1, 1, 1})));
    assert(near0(opt::make_benchmark("rastrigin", 5).eval({0, 0, 0, 0, 0})));
    assert(near0(opt::make_benchmark("ackley", 5).eval({0, 0, 0, 0, 0})));
    assert(near0(opt::make_benchmark("schwefel", 5).eval(
        {420.968746, 420.968746, 420.968746, 420.968746, 420.968746}), 1e-4));

    std::cout << "[OK] Classic benchmark optima verified.\n";
}

static void test_tree_basics() {
    santa::TreePoly a, b;
    a.update({0.0, 0.0, 0.0});
    b.update({0.0, 0.0, 0.0});
    assert(santa::trees_overlap(a, b, 0.0));
    assert(santa::trees_penetration(a, b, 0.0) > 0.1);

    // Separated horizontally: base width is 0.7 -> centers at 0 and 0.71 must not overlap
    b.update({0.71, 0.0, 0.0});
    assert(!santa::trees_overlap(a, b, 0.0));
    assert(santa::trees_penetration(a, b, 0.0) == 0.0);

    // Check radial decoder always produces valid non-overlapping packing
    std::mt19937_64 rng(123);
    std::uniform_real_distribution<double> u(0.0, 2.0 * opt::PI);
    for (int n : {2, 5, 15, 30}) {
        std::vector<double> g(2 * n);
        for (double& v : g) v = u(rng);
        auto st = santa::decode_radial(n, g, 1e-6);
        assert(st.total_overlap() == 0.0);
    }

    std::cout << "[OK] Tree geometry and radial decoder verified.\n";
}

// Dump N random pairs of trees so Python exact Decimal validator can cross-check our SAT detector.
static void dump_pairs_for_crosscheck(const std::string& path, int num_pairs) {
    std::mt19937_64 rng(2025);
    std::uniform_real_distribution<double> pos(-0.9, 0.9);
    std::uniform_real_distribution<double> deg(0.0, 360.0);

    std::ofstream out(path);
    out << std::setprecision(15) << "x1,y1,deg1,x2,y2,deg2,cpp_overlap\n";

    santa::TreePoly t1, t2;
    int overlaps = 0;
    for (int i = 0; i < num_pairs; ++i) {
        double x1 = 0.0, y1 = 0.0, d1 = deg(rng);
        double x2 = pos(rng), y2 = pos(rng), d2 = deg(rng);
        t1.update({x1, y1, d1 * opt::PI / 180.0});
        t2.update({x2, y2, d2 * opt::PI / 180.0});
        bool ov = santa::trees_overlap(t1, t2, 0.0);
        if (ov) ++overlaps;
        out << x1 << "," << y1 << "," << d1 << ","
            << x2 << "," << y2 << "," << d2 << "," << (ov ? 1 : 0) << "\n";
    }
    std::cout << "[OK] Dumped " << num_pairs << " random pairs (" << overlaps
              << " overlapping) to " << path << "\n";
}

int main(int argc, char** argv) {
    test_benchmarks();
    test_tree_basics();
    if (argc >= 2) {
        int n = (argc >= 3) ? std::stoi(argv[2]) : 2000;
        dump_pairs_for_crosscheck(argv[1], n);
    }
    return 0;
}
