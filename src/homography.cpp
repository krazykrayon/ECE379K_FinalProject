#include "stitch/homography.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace stitch {
namespace {

bool finite(const Matrix3 &h) {
    return std::all_of(h.begin(), h.end(), [](double value) { return std::isfinite(value); });
}

Matrix3 normalize_matrix(Matrix3 h) {
    if (!finite(h))
        throw std::invalid_argument("Nonfinite homography");
    double largest = 0;
    for (double value : h)
        largest = std::max(largest, std::abs(value));
    if (largest == 0)
        throw std::invalid_argument("Zero homography");
    const double divisor = std::abs(h[8]) > largest * 1e-12 ? h[8] : largest;
    for (double &value : h)
        value /= divisor;
    return h;
}

struct NormalizedPoints {
    std::vector<Point2> points;
    Matrix3 transform;
};
NormalizedPoints normalize_points(const std::vector<Point2> &points) {
    double cx = 0, cy = 0;
    for (auto point : points) {
        if (!std::isfinite(point.x) || !std::isfinite(point.y))
            throw std::invalid_argument("Nonfinite correspondence");
        cx += point.x / points.size();
        cy += point.y / points.size();
    }
    double distance = 0, xx = 0, xy = 0, yy = 0;
    for (auto point : points) {
        const double x = point.x - cx, y = point.y - cy;
        distance += std::hypot(x, y) / points.size();
        xx += x * x / points.size();
        xy += x * y / points.size();
        yy += y * y / points.size();
    }
    const double trace = xx + yy;
    if (!std::isfinite(distance) || distance <= 1e-12 || !std::isfinite(trace) ||
        xx * yy - xy * xy <= 1e-10 * trace * trace)
        throw std::invalid_argument("Coincident or collinear correspondences");
    const double scale = std::sqrt(2.0) / distance;
    NormalizedPoints out{{}, {scale, 0, -scale * cx, 0, scale, -scale * cy, 0, 0, 1}};
    out.points.reserve(points.size());
    for (auto point : points)
        out.points.push_back({scale * (point.x - cx), scale * (point.y - cy)});
    return out;
}

// Adapted from alignment_and_transformation:e28ff40, alignment_checkpoint/main.cpp.
// Four pairs determine eight unknowns with h33 fixed to one. The caller supplies
// normalized coordinates; homogeneous DLT handles cases this gauge cannot express.
using EquationSystem = std::array<std::array<double, 9>, 8>;

std::array<double, 8> solve_equations(EquationSystem equations) {
    for (std::size_t column = 0; column < 8; ++column) {
        std::size_t pivot_row = column;
        for (std::size_t row = column + 1; row < 8; ++row)
            if (std::abs(equations[row][column]) > std::abs(equations[pivot_row][column]))
                pivot_row = row;
        if (std::abs(equations[pivot_row][column]) < 1e-12)
            throw std::invalid_argument("Four-point equations need homogeneous DLT");
        std::swap(equations[column], equations[pivot_row]);
        const double pivot = equations[column][column];
        for (double &entry : equations[column])
            entry /= pivot;
        for (std::size_t row = 0; row < 8; ++row) {
            if (row == column)
                continue;
            const double factor = equations[row][column];
            for (std::size_t entry = 0; entry < 9; ++entry)
                equations[row][entry] -= factor * equations[column][entry];
        }
    }
    std::array<double, 8> solution{};
    for (std::size_t row = 0; row < 8; ++row)
        solution[row] = equations[row][8];
    return solution;
}

Matrix3 solve_four_pairs(const std::vector<Point2> &source, const std::vector<Point2> &target) {
    EquationSystem equations{};
    for (std::size_t index = 0; index < 4; ++index) {
        const auto [x, y] = source[index];
        const auto [u, v] = target[index];
        equations[2 * index] = {x, y, 1, 0, 0, 0, -u * x, -u * y, u};
        equations[2 * index + 1] = {0, 0, 0, x, y, 1, -v * x, -v * y, v};
    }
    const auto h = solve_equations(equations);
    return {h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1};
}

// Symmetric 9x9 eigensystem using cyclic Jacobi rotations. The fixed traversal
// also makes minimal samples and serial RANSAC reproducible for a given build.
Matrix3 null_vector(std::array<double, 81> a) {
    std::array<double, 81> vectors{};
    for (int i = 0; i < 9; ++i)
        vectors[i * 9 + i] = 1;
    bool converged = false;
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0, diag = 0;
        for (int p = 0; p < 9; ++p) {
            diag = std::max(diag, std::abs(a[p * 9 + p]));
            for (int q = p + 1; q < 9; ++q)
                off = std::max(off, std::abs(a[p * 9 + q]));
        }
        if (off <= 1e-13 * std::max(1.0, diag)) {
            converged = true;
            break;
        }
        for (int p = 0; p < 8; ++p)
            for (int q = p + 1; q < 9; ++q) {
                const double apq = a[p * 9 + q];
                if (std::abs(apq) <= 1e-15 * std::max(1.0, diag))
                    continue;
                const double tau = (a[q * 9 + q] - a[p * 9 + p]) / (2 * apq);
                const double t = std::copysign(1.0, tau) / (std::abs(tau) + std::hypot(1.0, tau));
                const double c = 1 / std::hypot(1.0, t), s = t * c;
                a[p * 9 + p] -= t * apq;
                a[q * 9 + q] += t * apq;
                a[p * 9 + q] = a[q * 9 + p] = 0;
                for (int k = 0; k < 9; ++k)
                    if (k != p && k != q) {
                        const double akp = a[k * 9 + p], akq = a[k * 9 + q];
                        a[k * 9 + p] = a[p * 9 + k] = c * akp - s * akq;
                        a[k * 9 + q] = a[q * 9 + k] = s * akp + c * akq;
                    }
                for (int k = 0; k < 9; ++k) {
                    const double vkp = vectors[k * 9 + p], vkq = vectors[k * 9 + q];
                    vectors[k * 9 + p] = c * vkp - s * vkq;
                    vectors[k * 9 + q] = s * vkp + c * vkq;
                }
            }
    }
    if (!converged)
        throw std::invalid_argument("Homography eigensolver did not converge");
    std::array<int, 9> order{};
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](int i, int j) { return a[i * 9 + i] < a[j * 9 + j]; });
    const double largest = std::max(1.0, a[order.back() * 9 + order.back()]);
    if (a[order[1] * 9 + order[1]] <= 1e-10 * largest)
        throw std::invalid_argument("Rank-deficient homography correspondences");
    Matrix3 out{};
    for (int i = 0; i < 9; ++i)
        out[i] = vectors[i * 9 + order[0]];
    return out;
}

// Each correspondence contributes two homogeneous equations A*h = 0.
// Accumulating A^T*A gives the fixed-size symmetric system used by the solver.
std::array<double, 81> build_dlt_normal_matrix(const std::vector<Point2> &source,
                                               const std::vector<Point2> &target) {
    std::array<double, 81> normal_matrix{};
    for (std::size_t index = 0; index < source.size(); ++index) {
        const auto from = source[index];
        const auto to = target[index];
        const Matrix3 equations[2] = {
            {-from.x, -from.y, -1, 0, 0, 0, to.x * from.x, to.x * from.y, to.x},
            {0, 0, 0, -from.x, -from.y, -1, to.y * from.x, to.y * from.y, to.y}};
        for (const auto &equation : equations) {
            for (int row = 0; row < 9; ++row) {
                for (int column = row; column < 9; ++column) {
                    normal_matrix[row * 9 + column] += equation[row] * equation[column];
                }
            }
        }
    }
    for (int row = 0; row < 9; ++row) {
        for (int column = 0; column < row; ++column) {
            normal_matrix[row * 9 + column] = normal_matrix[column * 9 + row];
        }
    }
    return normal_matrix;
}

struct Score {
    std::vector<std::size_t> inliers;
    double error = 0;
};
Score score(const Matrix3 &h, const std::vector<FeatureMatch> &matches, double limit) {
    Score out;
    out.inliers.reserve(matches.size());
    for (std::size_t i = 0; i < matches.size(); ++i) {
        const auto &m = matches[i];
        const double denominator = h[6] * m.bx + h[7] * m.by + h[8];
        if (!std::isfinite(denominator) || std::abs(denominator) < 1e-12)
            continue;
        const double x = (h[0] * m.bx + h[1] * m.by + h[2]) / denominator;
        const double y = (h[3] * m.bx + h[4] * m.by + h[5]) / denominator;
        const double dx = x - m.ax, dy = y - m.ay, error = dx * dx + dy * dy;
        if (error <= limit) {
            out.inliers.push_back(i);
            out.error += error;
        }
    }
    return out;
}
bool better(const Score &a, const Score &b) {
    return a.inliers.size() > b.inliers.size() ||
           (a.inliers.size() == b.inliers.size() && a.error < b.error);
}

} // namespace

Matrix3 identity_homography() {
    return {1, 0, 0, 0, 1, 0, 0, 0, 1};
}

Matrix3 multiply_homographies(const Matrix3 &left, const Matrix3 &right) {
    if (!finite(left) || !finite(right))
        throw std::invalid_argument("Nonfinite homography");
    Matrix3 out{};
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 3; ++col)
            for (int k = 0; k < 3; ++k)
                out[row * 3 + col] += left[row * 3 + k] * right[k * 3 + col];
    return normalize_matrix(out);
}

Matrix3 inverse_homography(const Matrix3 &matrix) {
    if (!finite(matrix))
        throw std::invalid_argument("Nonfinite homography");
    double largest = 0;
    for (double v : matrix)
        largest = std::max(largest, std::abs(v));
    if (largest == 0)
        throw std::invalid_argument("Singular homography");
    Matrix3 h = matrix;
    for (double &v : h)
        v /= largest;
    const double term0 = h[0] * (h[4] * h[8] - h[5] * h[7]);
    const double term1 = h[1] * (h[3] * h[8] - h[5] * h[6]);
    const double term2 = h[2] * (h[3] * h[7] - h[4] * h[6]);
    const double determinant = term0 - term1 + term2;
    if (!std::isfinite(determinant) ||
        std::abs(determinant) <= 1e-12 * (std::abs(term0) + std::abs(term1) + std::abs(term2)) ||
        determinant == 0)
        throw std::invalid_argument("Singular or numerically unstable homography");
    Matrix3 inverse{
        h[4] * h[8] - h[5] * h[7], h[2] * h[7] - h[1] * h[8], h[1] * h[5] - h[2] * h[4],
        h[5] * h[6] - h[3] * h[8], h[0] * h[8] - h[2] * h[6], h[2] * h[3] - h[0] * h[5],
        h[3] * h[7] - h[4] * h[6], h[1] * h[6] - h[0] * h[7], h[0] * h[4] - h[1] * h[3]};
    // The adjugate is already proportional to the inverse; avoid dividing by a
    // tiny determinant merely to normalize the projective matrix again.
    return normalize_matrix(inverse);
}

Point2 project_point(const Matrix3 &h, Point2 p) {
    if (!finite(h) || !std::isfinite(p.x) || !std::isfinite(p.y))
        throw std::invalid_argument("Nonfinite projection input");
    const double w = h[6] * p.x + h[7] * p.y + h[8];
    const double magnitude = std::abs(h[6] * p.x) + std::abs(h[7] * p.y) + std::abs(h[8]);
    if (!std::isfinite(w) || std::abs(w) <= 1e-12 * magnitude || w == 0)
        throw std::invalid_argument("Point lies on projective horizon");
    Point2 out{(h[0] * p.x + h[1] * p.y + h[2]) / w, (h[3] * p.x + h[4] * p.y + h[5]) / w};
    if (!std::isfinite(out.x) || !std::isfinite(out.y))
        throw std::invalid_argument("Nonfinite projection");
    return out;
}

Matrix3 fit_homography(const std::vector<Point2> &source, const std::vector<Point2> &target) {
    if (source.size() != target.size() || source.size() < 4)
        throw std::invalid_argument("Homography requires at least four paired coordinates");
    const auto normalized_source = normalize_points(source);
    const auto normalized_target = normalize_points(target);
    Matrix3 normalized_model;
    if (source.size() == 4) {
        try {
            normalized_model = solve_four_pairs(normalized_source.points, normalized_target.points);
        } catch (const std::invalid_argument &) {
            normalized_model = null_vector(
                build_dlt_normal_matrix(normalized_source.points, normalized_target.points));
        }
    } else {
        normalized_model = null_vector(
            build_dlt_normal_matrix(normalized_source.points, normalized_target.points));
    }
    const Matrix3 model =
        multiply_homographies(inverse_homography(normalized_target.transform),
                              multiply_homographies(normalized_model, normalized_source.transform));
    (void)inverse_homography(model);
    return model;
}

HomographyEstimate estimate_homography(const std::vector<FeatureMatch> &matches, double threshold,
                                       int max_iterations, unsigned seed) {
    if (matches.size() < 4 || !(threshold > 0) || !std::isfinite(threshold) || threshold > 1e8 ||
        max_iterations < 1)
        throw std::invalid_argument("Invalid RANSAC matches, pixel threshold or iteration count");
    for (const auto &m : matches)
        if (!std::isfinite(m.ax) || !std::isfinite(m.ay) || !std::isfinite(m.bx) ||
            !std::isfinite(m.by))
            throw std::invalid_argument("Nonfinite feature correspondence");
    std::mt19937 random(seed);
    std::uniform_int_distribution<std::size_t> pick(0, matches.size() - 1);
    Score best;
    Matrix3 best_h{};
    int iterations = 0, limit = max_iterations;
    for (; iterations < limit; ++iterations) {
        std::array<std::size_t, 4> chosen{};
        for (int i = 0; i < 4; ++i) {
            bool duplicate;
            do {
                chosen[i] = pick(random);
                duplicate = false;
                for (int j = 0; j < i; ++j)
                    duplicate |= chosen[i] == chosen[j];
            } while (duplicate);
        }
        std::vector<Point2> source, target;
        for (auto i : chosen) {
            const auto &m = matches[i];
            source.push_back({m.bx, m.by});
            target.push_back({m.ax, m.ay});
        }
        try {
            const auto h = fit_homography(source, target);
            auto candidate = score(h, matches, threshold * threshold);
            if (better(candidate, best)) {
                best = std::move(candidate);
                best_h = h;
                const double fraction = static_cast<double>(best.inliers.size()) / matches.size();
                const double success = std::pow(fraction, 4);
                if (success >= 1)
                    limit = iterations + 1;
                else if (success > 0) {
                    const double required = std::ceil(std::log(0.001) / std::log1p(-success));
                    if (required < limit)
                        limit = std::max(iterations + 1, static_cast<int>(required));
                }
            }
        } catch (const std::invalid_argument &) { /* Degenerate minimal sample. */
        }
    }
    if (best.inliers.size() < 4)
        throw std::runtime_error("RANSAC found no nondegenerate homography");
    for (int round = 0; round < 5; ++round) {
        std::vector<Point2> source, target;
        for (auto i : best.inliers) {
            const auto &m = matches[i];
            source.push_back({m.bx, m.by});
            target.push_back({m.ax, m.ay});
        }
        try {
            const auto h = fit_homography(source, target);
            auto candidate = score(h, matches, threshold * threshold);
            const bool same = candidate.inliers == best.inliers;
            if (better(candidate, best) || same) {
                best = std::move(candidate);
                best_h = h;
            } else
                break;
            if (same)
                break;
        } catch (const std::invalid_argument &) {
            break;
        }
    }
    return {best_h, best.inliers, std::sqrt(best.error / best.inliers.size()), iterations};
}

HomographyEstimate stabilize_registration(const std::vector<FeatureMatch> &matches,
                                          const HomographyEstimate &estimate, double threshold) {
    if (estimate.inliers.size() < 4 || !std::isfinite(estimate.rmse) || estimate.rmse < 0 ||
        !(threshold > 0) || !std::isfinite(threshold) || threshold > 1e8)
        throw std::invalid_argument("Invalid registration model selection inputs");
    for (const auto &m : matches)
        if (!std::isfinite(m.ax) || !std::isfinite(m.ay) || !std::isfinite(m.bx) ||
            !std::isfinite(m.by))
            throw std::invalid_argument("Nonfinite feature correspondence");
    std::vector<double> dx, dy;
    dx.reserve(estimate.inliers.size());
    dy.reserve(estimate.inliers.size());
    for (auto i : estimate.inliers) {
        if (i >= matches.size())
            throw std::invalid_argument("Invalid registration inlier index");
        dx.push_back(matches[i].ax - matches[i].bx);
        dy.push_back(matches[i].ay - matches[i].by);
    }
    const auto median = [](std::vector<double> &values) {
        const auto middle = values.begin() + values.size() / 2;
        std::nth_element(values.begin(), middle, values.end());
        const double high = *middle;
        return values.size() % 2 ? high
                                 : high * .5 + *std::max_element(values.begin(), middle) * .5;
    };
    Matrix3 translation = identity_homography();
    translation[2] = median(dx);
    translation[5] = median(dy);
    double consensus_error = 0;
    std::size_t retained = 0;
    for (auto i : estimate.inliers) {
        const auto &m = matches[i];
        const double ex = m.bx + translation[2] - m.ax, ey = m.by + translation[5] - m.ay;
        const double error = ex * ex + ey * ey;
        consensus_error += error;
        if (error <= threshold * threshold)
            ++retained;
    }
    const double rmse = std::sqrt(consensus_error / estimate.inliers.size());
    if (retained < static_cast<std::size_t>(std::ceil(.95 * estimate.inliers.size())) ||
        rmse > std::max(.5, 1.10 * estimate.rmse))
        return estimate;
    auto translated = score(translation, matches, threshold * threshold);
    return {translation, translated.inliers,
            std::sqrt(translated.error / translated.inliers.size()), estimate.iterations};
}

} // namespace stitch
