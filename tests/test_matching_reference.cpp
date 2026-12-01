#include "stitch/features.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

double distance(const stitch::Feature &a, const stitch::Feature &b) {
    double sum = 0;
    for (int k = 0; k < 128; ++k) {
        const double delta = a.descriptor[k] - b.descriptor[k];
        sum += delta * delta;
    }
    return sum;
}

// Deliberately retain the original exhaustive backward search and scalar sum.
std::vector<stitch::FeatureMatch> reference(const std::vector<stitch::Feature> &a,
                                            const std::vector<stitch::Feature> &b, double ratio) {
    std::vector<int> forward(a.size(), -1), backward(b.size(), -1);
    std::vector<double> distances(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        double first = std::numeric_limits<double>::infinity(), second = first;
        int best = -1;
        for (std::size_t j = 0; j < b.size(); ++j) {
            const double d = distance(a[i], b[j]);
            if (d < first) {
                second = first;
                first = d;
                best = int(j);
            } else if (d < second)
                second = d;
        }
        if (first < ratio * ratio * second) {
            forward[i] = best;
            distances[i] = std::sqrt(first);
        }
    }
    for (std::size_t j = 0; j < b.size(); ++j) {
        double first = std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < a.size(); ++i) {
            const double d = distance(a[i], b[j]);
            if (d < first) {
                first = d;
                backward[j] = int(i);
            }
        }
    }
    std::vector<stitch::FeatureMatch> result;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (forward[i] >= 0 && backward[forward[i]] == int(i)) {
            const auto &target = b[forward[i]];
            result.push_back({a[i].x, a[i].y, target.x, target.y, distances[i]});
        }
    return result;
}

int main() {
    try {
        std::mt19937 rng(379);
        std::uniform_real_distribution<float> uniform(0, 1);
        std::vector<stitch::Feature> a(48), b(180);
        for (std::size_t j = 0; j < b.size(); ++j) {
            b[j].x = double(j);
            b[j].y = double(j * 2);
            for (auto &v : b[j].descriptor)
                v = uniform(rng);
        }
        for (std::size_t i = 0; i < a.size(); ++i) {
            a[i] = b[i * 3];
            a[i].x = double(i + 1000);
            for (auto &v : a[i].descriptor)
                v += .01f * uniform(rng);
        }
        a[1].descriptor = a[0].descriptor; // Multiple A features target the same B.
        b[7].descriptor = b[6].descriptor; // Equal nearest distances fail the ratio.
        for (double ratio : {.5, .75, .95}) {
            const auto expected = reference(a, b, ratio);
            for (int threads : {1, 4, 16, 256}) {
                const auto actual = stitch::match_features(a, b, ratio, threads);
                if (actual.size() != expected.size())
                    throw std::runtime_error("pruning changed match count");
                for (std::size_t i = 0; i < actual.size(); ++i)
                    if (actual[i].ax != expected[i].ax || actual[i].ay != expected[i].ay ||
                        actual[i].bx != expected[i].bx || actual[i].by != expected[i].by ||
                        std::abs(actual[i].distance - expected[i].distance) > 1e-12)
                        throw std::runtime_error(
                            "optimized matcher differs from exhaustive reference");
            }
        }
        // No forward ratio pass must not trigger a backward search on every B.
        for (auto &f : b)
            f.descriptor = a.front().descriptor;
        if (!stitch::match_features(a, b, .75, 16).empty())
            throw std::runtime_error("ambiguous targets passed ratio");
        std::cout << "Pruned matcher agrees with exhaustive scalar reference and tie rules\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
