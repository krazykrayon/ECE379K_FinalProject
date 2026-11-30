#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <utility>

struct Point {
    double x;
    double y;
};

// A homography is a 3-by-3 matrix. Access an entry with h[row][column].
using Homography = std::array<std::array<double, 3>, 3>;

// Two coordinates representing the same feature in two hypothetical images.
struct Correspondence {
    Point point_b;
    Point point_a;
};

Point transform_point(const Point& point, const Homography& h) {
    // Multiply h by the column vector [x, y, 1].
    const double x_numerator = h[0][0] * point.x + h[0][1] * point.y + h[0][2];
    const double y_numerator = h[1][0] * point.x + h[1][1] * point.y + h[1][2];
    const double denominator = h[2][0] * point.x + h[2][1] * point.y + h[2][2];

    // This small demo assumes ordinary-sized matrix entries.
    // Division by a near-zero denominator would not give a usable image point.
    if (std::abs(denominator) < 1e-12) {
        throw std::runtime_error("Point cannot be projected: denominator is near zero.");
    }

    // Divide to convert the homogeneous result back to ordinary pixel coordinates.
    return {x_numerator / denominator, y_numerator / denominator};
}

std::array<Correspondence, 4> make_correspondences(const std::array<Point, 4>& points_b, const Homography& known_h) {
    std::array<Correspondence, 4> matches{};

    for (std::size_t index = 0; index < points_b.size(); ++index) {
        matches[index].point_b = points_b[index];
        matches[index].point_a = transform_point(points_b[index], known_h);
    }

    return matches;
}

// Eight equations: each row stores eight coefficients and then the right-hand side.
using EquationSystem = std::array<std::array<double, 9>, 8>;

// Work on a copy so the caller's equations remain unchanged.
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
            throw std::runtime_error("Cannot solve: point pairs do not determine a stable unique transform.");
        }
        std::swap(equations[column], equations[pivot_row]);

        // Divide the entire pivot row to make this unknown's coefficient equal to 1.
        const double pivot = equations[column][column];
        for (std::size_t entry = 0; entry < 9; ++entry) {
            equations[column][entry] /= pivot;
        }

        // Subtract multiples of this row to eliminate this unknown from all other rows.
        for (std::size_t row = 0; row < 8; ++row) {
            if (row == column) continue;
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

Homography estimate_homography(const std::array<Correspondence, 4>& matches) {
    // Unknowns are [a,b,c,d,e,f,g,h], with the bottom-right entry fixed to 1:
    // [a b c]
    // [d e f]
    // [g h 1]
    EquationSystem equations{};
    for (std::size_t index = 0; index < matches.size(); ++index) {
        const double x = matches[index].point_b.x;
        const double y = matches[index].point_b.y;
        const double u = matches[index].point_a.x;
        const double v = matches[index].point_a.y;

        // Rearrange u = (a*x + b*y + c) / (g*x + h*y + 1):
        // a*x + b*y + c - g*u*x - h*u*y = u.
        equations[2 * index] = {x, y, 1, 0, 0, 0, -u*x, -u*y, u};
        // The corresponding equation for v supplies the next row.
        equations[2 * index + 1] = {0, 0, 0, x, y, 1, -v*x, -v*y, v};
    }

    const auto solution = solve_equations(equations);
    return {{
        {solution[0], solution[1], solution[2]},
        {solution[3], solution[4], solution[5]},
        {solution[6], solution[7], 1.0}
    }};
}

int main() {
    // The same feature appears at (100, 80) in image B and (50, 70) in image A.
    // For now we SUPPLY the mapping B -> A; we do not estimate it yet.
    const Point point_b{100.0, 80.0};
    const Homography h_b_to_a{{
        {1.0, 0.0, -50.0},
        {0.0, 1.0, -10.0},
        {0.0, 0.0,   1.0}
    }};

    const Point point_a = transform_point(point_b, h_b_to_a);

    std::cout << "Point in B: (" << point_b.x << ", " << point_b.y << ")\n";
    std::cout << "Mapped into A: (" << point_a.x << ", " << point_a.y << ")\n";
    std::cout << "Expected for this example: (50, 70)\n";

    // Step 2: generate clean matching pairs for the estimator.
    // Spread the points over a rectangle, rather than putting them on one line.
    const std::array<Point, 4> points_b{{
        {0.0,   0.0},
        {200.0, 0.0},
        {200.0, 100.0},
        {0.0,   100.0}
    }};

    // Another hand-chosen matrix, now with perspective: W = 0.001*x + 1.
    // We keep this known answer separately to check the estimator.
    const Homography known_h{{
        {1.0,   0.0, 40.0},
        {0.0,   1.0, 20.0},
        {0.001, 0.0,  1.0}
    }};
    const auto matches = make_correspondences(points_b, known_h);

    std::cout << "\nSynthetic correspondences (B -> A):\n";
    for (const Correspondence& match : matches) {
        std::cout << "B (" << match.point_b.x << ", " << match.point_b.y
                  << ") -> A (" << match.point_a.x << ", " << match.point_a.y << ")\n";
    }

    // Step 3: the estimator gets ONLY the pairs, not known_h.
    const Homography estimated_h = estimate_homography(matches);
    std::cout << "\nEstimated homography (B -> A):\n";
    for (const auto& row : estimated_h) {
        std::cout << row[0] << " " << row[1] << " " << row[2] << "\n";
    }

    // Check new points, rather than just the four used to fit the matrix.
    const std::array<Point, 3> check_points{{{50.0, 25.0}, {100.0, 50.0}, {150.0, 75.0}}};
    std::cout << "\nErrors on additional points:\n";
    double squared_error_sum = 0.0;
    for (const Point& point : check_points) {
        const Point expected = transform_point(point, known_h);
        const Point predicted = transform_point(point, estimated_h);
        const double error = std::hypot(predicted.x - expected.x, predicted.y - expected.y);
        squared_error_sum += error * error;
        std::cout << "B (" << point.x << ", " << point.y << "): " << error << " pixels\n";
    }
    const double rmse = std::sqrt(squared_error_sum / check_points.size());
    std::cout << "Root mean square error: " << rmse << " pixels\n";
    if (rmse > 1e-8) {
        std::cerr << "Synthetic recovery check failed.\n";
        return 1;
    }
    return 0;
}
