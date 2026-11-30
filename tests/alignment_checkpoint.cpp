#include <array>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <utility>

struct Point {
    double x;
    double y;
};

// 3x3 homography matrix
using Homography = std::array<std::array<double, 3>, 3>;

// corresponding points on 2 images
struct Correspondence {
    Point point_b;
    Point point_a;
};

Point transform_point(const Point &point, const Homography &h) {
    // homography calculations
    const double x_numerator = h[0][0] * point.x + h[0][1] * point.y + h[0][2];
    const double y_numerator = h[1][0] * point.x + h[1][1] * point.y + h[1][2];
    const double denominator = h[2][0] * point.x + h[2][1] * point.y + h[2][2];

    // near zero denominator would mess up division
    if (std::abs(denominator) < 1e-12) {
        throw std::runtime_error("Point cannot be projected: denominator is near zero.");
    }

    return {x_numerator / denominator, y_numerator / denominator};
}

// 8 coefficients in matrix, solve using system of equations (8x9 gaussian elim)
using EquationSystem = std::array<std::array<double, 9>, 8>;

std::array<double, 8> solve_equations(EquationSystem equations) {
    for (std::size_t column = 0; column < 8; ++column) {
        // Partial pivoting: choose the largest available coefficient in this column.
        // This avoids dividing by zero when another row has a usable coefficient.
        std::size_t pivot_row = column;
        for (std::size_t row = column + 1; row < 8; ++row) {
            if (std::abs(equations[row][column]) > std::abs(equations[pivot_row][column])) {
                pivot_row = row;
            }
        }
        if (std::abs(equations[pivot_row][column]) < 1e-12) {
            throw std::runtime_error(
                "Cannot solve: point pairs do not determine a stable unique transform.");
        }
        std::swap(equations[column], equations[pivot_row]);

        // Divide the entire pivot row to make this unknown's coefficient equal to 1.
        const double pivot = equations[column][column];
        for (std::size_t entry = 0; entry < 9; ++entry) {
            equations[column][entry] /= pivot;
        }

        // Subtract multiples of this row to eliminate this unknown from all other rows.
        for (std::size_t row = 0; row < 8; ++row) {
            if (row == column)
                continue;
            const double factor = equations[row][column];
            for (std::size_t entry = 0; entry < 9; ++entry) {
                equations[row][entry] -= factor * equations[column][entry];
            }
        }
    }

    // The left side is now (approximately) the identity matrix.
    // Each row reads: one unknown = its right-hand-side value.
    std::array<double, 8> solution{};
    for (std::size_t row = 0; row < 8; ++row) {
        solution[row] = equations[row][8];
    }
    return solution;
}

Homography estimate_homography(const std::array<Correspondence, 4> &matches) {
    // unknowns are [a,b,c,d,e,f,g,h] with the bottom right fixed to 1
    //  [a b c]
    //  [d e f]
    //  [g h 1]
    EquationSystem equations{};
    for (std::size_t index = 0; index < matches.size(); ++index) {
        const double x = matches[index].point_b.x;
        const double y = matches[index].point_b.y;
        const double u = matches[index].point_a.x;
        const double v = matches[index].point_a.y;

        // u = (a*x + b*y + c) / (g*x + h*y + 1) so a*x + b*y + c - g*u*x - h*u*y = u
        equations[2 * index] = {x, y, 1, 0, 0, 0, -u * x, -u * y, u};
        // same logic for v
        equations[2 * index + 1] = {0, 0, 0, x, y, 1, -v * x, -v * y, v};
    }

    const auto solution = solve_equations(equations);
    return {{{solution[0], solution[1], solution[2]},
             {solution[3], solution[4], solution[5]},
             {solution[6], solution[7], 1.0}}};
}

bool run_demo(const char *name, const std::array<Correspondence, 4> &matches) {
    std::cout << "\n=== " << name << " ===\n";
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "1. Given corresponding points (B -> A):\n";
    for (const Correspondence &match : matches) {
        std::cout << "B (" << match.point_b.x << ", " << match.point_b.y << ") -> A ("
                  << match.point_a.x << ", " << match.point_a.y << ")\n";
    }

    // The estimator receives only the supplied coordinates.
    const Homography estimated_h = estimate_homography(matches);
    std::cout << "\n2. Calculated homography H (B -> A):\n";
    std::cout << std::setprecision(6);
    for (const auto &row : estimated_h) {
        for (double value : row) {
            // Round tiny values to zero for display only; keep estimated_h unchanged.
            std::cout << std::setw(12) << (std::abs(value) < 0.0000005 ? 0.0 : value);
        }
        std::cout << "\n";
    }

    // Reapply H to each B point and compare with its supplied A partner.
    std::cout << "\n3. Apply H to the B points and compare with A:\n";
    double squared_error_sum = 0.0;
    for (const Correspondence &match : matches) {
        const Point predicted = transform_point(match.point_b, estimated_h);
        const double error =
            std::hypot(predicted.x - match.point_a.x, predicted.y - match.point_a.y);
        squared_error_sum += error * error;
        std::cout << std::fixed << std::setprecision(3) << "Mapped (" << predicted.x << ", "
                  << predicted.y << ") | Expected (" << match.point_a.x << ", " << match.point_a.y
                  << ") | Error: " << std::scientific << error << " px\n";
    }
    const double rmse = std::sqrt(squared_error_sum / matches.size());
    const bool passed = std::isfinite(rmse) && rmse <= 1e-8;
    std::cout << "Reprojection RMSE on the four fitting pairs: " << rmse << " px\n";
    std::cout << (passed ? "PASS" : "FAIL") << " (tolerance: 1e-8 px)\n";
    return passed;
}

int main() {
    // Each entry is {{point in B}, {matching point in A}}.
    // These are clean synthetic examples, supplied directly rather than generated at runtime.
    const std::array<Correspondence, 4> translation{{{{0, 0}, {40, 20}},
                                                     {{200, 0}, {240, 20}},
                                                     {{200, 100}, {240, 120}},
                                                     {{0, 100}, {40, 120}}}};
    const std::array<Correspondence, 4> scaling{
        {{{0, 0}, {10, 20}}, {{200, 0}, {310, 20}}, {{200, 100}, {310, 70}}, {{0, 100}, {10, 70}}}};
    const std::array<Correspondence, 4> perspective{
        {{{0, 0}, {40, 20}},
         {{200, 0}, {200, 50.0 / 3.0}}, // Keep the fraction, not a rounded decimal.
         {{200, 100}, {200, 100}},
         {{0, 100}, {40, 120}}}};

    try {
        const bool translation_ok = run_demo("Translation", translation);
        const bool scaling_ok = run_demo("Scaling + translation", scaling);
        const bool perspective_ok = run_demo("Perspective", perspective);
        return translation_ok && scaling_ok && perspective_ok ? 0 : 1;
    } catch (const std::exception &error) {
        std::cerr << "Demo failed: " << error.what() << "\n";
        return 1;
    }
}
