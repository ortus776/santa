#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace santa {

struct Vec2 {
    double x = 0.0;
    double y = 0.0;
};

struct AABB {
    double min_x = 0.0, max_x = 0.0;
    double min_y = 0.0, max_y = 0.0;

    bool overlaps(const AABB& o, double margin = 0.0) const {
        return !(max_x + margin <= o.min_x || o.max_x + margin <= min_x ||
                 max_y + margin <= o.min_y || o.max_y + margin <= min_y);
    }
};

// Exact area of the Kaggle Santa 2025 Christmas tree polygon:
// top tri (0.0375) + mid trap (0.065625) + base trap (0.1125) + trunk (0.03)
constexpr double TREE_AREA = 0.245625;
constexpr double TREE_BOUNDING_RADIUS = 0.805; // max vertex distance from origin is 0.8

// Convex part with up to 4 vertices (CCW) and up to 3 unique unit outward edge normals.
struct ConvexPart {
    int nv = 0;
    int nn = 0;
    std::array<Vec2, 4> v{};
    std::array<Vec2, 3> n{};
    AABB box{};
};

// Exact partition of the 15-vertex Santa 2025 tree into 4 non-overlapping convex parts.
struct BaseTreeDef {
    std::array<ConvexPart, 4> parts{};

    BaseTreeDef() {
        auto make_normal = [](Vec2 a, Vec2 b) {
            double dx = b.x - a.x, dy = b.y - a.y;
            double inv = 1.0 / std::hypot(dx, dy);
            return Vec2{dy * inv, -dx * inv}; // outward normal for CCW edge
        };

        // 0: Top triangle
        parts[0].nv = 3;
        parts[0].v = {Vec2{0.0, 0.8}, Vec2{-0.125, 0.5}, Vec2{0.125, 0.5}};
        parts[0].nn = 3;
        parts[0].n = {
            make_normal(parts[0].v[0], parts[0].v[1]),
            make_normal(parts[0].v[1], parts[0].v[2]),
            make_normal(parts[0].v[2], parts[0].v[0]),
        };

        // 1: Middle trapezoid (top and bottom edges are parallel -> 3 unique normals)
        parts[1].nv = 4;
        parts[1].v = {Vec2{-0.0625, 0.5}, Vec2{-0.2, 0.25}, Vec2{0.2, 0.25}, Vec2{0.0625, 0.5}};
        parts[1].nn = 3;
        parts[1].n = {
            make_normal(parts[1].v[0], parts[1].v[1]),
            Vec2{0.0, -1.0},
            make_normal(parts[1].v[2], parts[1].v[3]),
        };

        // 2: Base trapezoid
        parts[2].nv = 4;
        parts[2].v = {Vec2{-0.1, 0.25}, Vec2{-0.35, 0.0}, Vec2{0.35, 0.0}, Vec2{0.1, 0.25}};
        parts[2].nn = 3;
        parts[2].n = {
            make_normal(parts[2].v[0], parts[2].v[1]),
            Vec2{0.0, -1.0},
            make_normal(parts[2].v[2], parts[2].v[3]),
        };

        // 3: Trunk rectangle (axis-aligned -> 2 unique normals)
        parts[3].nv = 4;
        parts[3].v = {Vec2{-0.075, 0.0}, Vec2{-0.075, -0.2}, Vec2{0.075, -0.2}, Vec2{0.075, 0.0}};
        parts[3].nn = 2;
        parts[3].n = {Vec2{-1.0, 0.0}, Vec2{0.0, -1.0}};
    }
};

inline const BaseTreeDef& base_tree() {
    static const BaseTreeDef def;
    return def;
}

struct Pose {
    double x = 0.0;
    double y = 0.0;
    double theta = 0.0; // radians, CCW (same convention as Shapely rotate)
};

struct TreePoly {
    std::array<ConvexPart, 4> parts{};
    AABB box{};

    void update(const Pose& p) {
        const auto& base = base_tree().parts;
        double c = std::cos(p.theta);
        double s = std::sin(p.theta);

        double tmin_x = std::numeric_limits<double>::infinity();
        double tmax_x = -tmin_x;
        double tmin_y = tmin_x;
        double tmax_y = -tmin_x;

        for (int k = 0; k < 4; ++k) {
            auto& dst = parts[k];
            const auto& src = base[k];
            dst.nv = src.nv;
            dst.nn = src.nn;

            double min_x = std::numeric_limits<double>::infinity();
            double max_x = -min_x;
            double min_y = min_x;
            double max_y = -min_x;

            for (int i = 0; i < src.nv; ++i) {
                double wx = p.x + src.v[i].x * c - src.v[i].y * s;
                double wy = p.y + src.v[i].x * s + src.v[i].y * c;
                dst.v[i] = {wx, wy};
                if (wx < min_x) min_x = wx;
                if (wx > max_x) max_x = wx;
                if (wy < min_y) min_y = wy;
                if (wy > max_y) max_y = wy;
            }
            for (int i = 0; i < src.nn; ++i) {
                dst.n[i] = {
                    src.n[i].x * c - src.n[i].y * s,
                    src.n[i].x * s + src.n[i].y * c
                };
            }
            dst.box = {min_x, max_x, min_y, max_y};
            if (min_x < tmin_x) tmin_x = min_x;
            if (max_x > tmax_x) tmax_x = max_x;
            if (min_y < tmin_y) tmin_y = min_y;
            if (max_y > tmax_y) tmax_y = max_y;
        }
        box = {tmin_x, tmax_x, tmin_y, tmax_y};
    }
};

// SAT penetration depth between two convex polygons (0.0 if separated by at least `margin`).
inline double sat_penetration(const ConvexPart& a, const ConvexPart& b, double margin = 0.0) {
    if (!a.box.overlaps(b.box, margin)) return 0.0;

    double min_overlap = std::numeric_limits<double>::infinity();

    auto test_axes = [&](const ConvexPart& src) -> bool {
        for (int i = 0; i < src.nn; ++i) {
            double nx = src.n[i].x, ny = src.n[i].y;

            double min_a = a.v[0].x * nx + a.v[0].y * ny, max_a = min_a;
            for (int j = 1; j < a.nv; ++j) {
                double proj = a.v[j].x * nx + a.v[j].y * ny;
                if (proj < min_a) min_a = proj;
                if (proj > max_a) max_a = proj;
            }

            double min_b = b.v[0].x * nx + b.v[0].y * ny, max_b = min_b;
            for (int j = 1; j < b.nv; ++j) {
                double proj = b.v[j].x * nx + b.v[j].y * ny;
                if (proj < min_b) min_b = proj;
                if (proj > max_b) max_b = proj;
            }

            double ov = std::min(max_a, max_b) - std::max(min_a, min_b) + margin;
            if (ov <= 0.0) return false; // separating axis found
            if (ov < min_overlap) min_overlap = ov;
        }
        return true;
    };

    if (!test_axes(a) || !test_axes(b)) return 0.0;
    return min_overlap;
}

// Fast boolean intersection check between two trees (early exit on first overlapping part pair).
inline bool trees_overlap(const TreePoly& a, const TreePoly& b, double margin = 0.0) {
    if (!a.box.overlaps(b.box, margin)) return false;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            if (sat_penetration(a.parts[i], b.parts[j], margin) > 0.0)
                return true;
    return false;
}

// Continuous overlap penalty between two trees (sum of SAT penetration depths across parts).
inline double trees_penetration(const TreePoly& a, const TreePoly& b, double margin = 0.0) {
    if (!a.box.overlaps(b.box, margin)) return 0.0;
    double total = 0.0;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            total += sat_penetration(a.parts[i], b.parts[j], margin);
    return total;
}

} // namespace santa
