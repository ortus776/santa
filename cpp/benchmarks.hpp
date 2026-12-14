#pragma once

#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace opt {

constexpr double PI = 3.14159265358979323846;

struct Problem {
    std::string name;
    int dim = 0;
    double lo = -5.0;
    double hi = 5.0;
    double optimum = 0.0;
    std::function<double(const std::vector<double>&)> eval;
};

inline double sphere(const std::vector<double>& x) {
    double s = 0.0;
    for (double v : x) s += v * v;
    return s;
}

inline double rosenbrock(const std::vector<double>& x) {
    double s = 0.0;
    for (size_t i = 0; i + 1 < x.size(); ++i) {
        double a = x[i + 1] - x[i] * x[i];
        double b = 1.0 - x[i];
        s += 100.0 * a * a + b * b;
    }
    return s;
}

inline double rastrigin(const std::vector<double>& x) {
    double s = 10.0 * static_cast<double>(x.size());
    for (double v : x) s += v * v - 10.0 * std::cos(2.0 * PI * v);
    return s;
}

inline double ackley(const std::vector<double>& x) {
    double sq = 0.0, cs = 0.0;
    for (double v : x) {
        sq += v * v;
        cs += std::cos(2.0 * PI * v);
    }
    double n = static_cast<double>(x.size());
    return -20.0 * std::exp(-0.2 * std::sqrt(sq / n))
           - std::exp(cs / n) + 20.0 + std::exp(1.0);
}

inline double schwefel(const std::vector<double>& x) {
    double s = 418.9828872724339 * static_cast<double>(x.size());
    for (double v : x) s -= v * std::sin(std::sqrt(std::abs(v)));
    return s;
}

inline Problem make_benchmark(const std::string& name, int dim) {
    if (name == "sphere")     return {"sphere",     dim, -5.12,   5.12,   0.0, sphere};
    if (name == "rosenbrock") return {"rosenbrock", dim, -5.0,    10.0,   0.0, rosenbrock};
    if (name == "rastrigin")  return {"rastrigin",  dim, -5.12,   5.12,   0.0, rastrigin};
    if (name == "ackley")     return {"ackley",     dim, -32.768, 32.768, 0.0, ackley};
    if (name == "schwefel")   return {"schwefel",   dim, -500.0,  500.0,  0.0, schwefel};
    throw std::invalid_argument("Unknown benchmark: " + name);
}

} // namespace opt
