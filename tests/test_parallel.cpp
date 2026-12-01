#include "stitch/parallel.hpp"
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>

void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}

int main() {
    try {
        // Reuse, growth and shrinking active subsets must cover each item once.
        for (int workers : {1, 4, 16, 2, 32, 8, 1}) {
            std::vector<int> visits(8193);
            stitch::parallel_ranges(visits.size(), workers,
                                    [&](std::size_t first, std::size_t last) {
                                        for (auto i = first; i < last; ++i)
                                            ++visits[i];
                                    });
            for (int count : visits)
                require(count == 1, "dispatch coverage");
        }
        // Nested calls must execute safely without deadlocking their parent pool.
        std::vector<int> nested(64);
        stitch::parallel_ranges(nested.size(), 8, [&](std::size_t first, std::size_t last) {
            stitch::parallel_ranges(last - first, 8, [&](std::size_t begin, std::size_t end) {
                for (auto i = begin; i < end; ++i)
                    nested[first + i] = 7;
            });
        });
        for (int value : nested)
            require(value == 7, "nested dispatch");
        bool caught = false;
        try {
            stitch::parallel_ranges(64, 8, [](std::size_t first, std::size_t) {
                if (first)
                    throw std::invalid_argument("worker failure");
            });
        } catch (const std::invalid_argument &) {
            caught = true;
        }
        require(caught, "worker exception propagation");
        int recovered = 0;
        stitch::parallel_ranges(1, 8, [&](std::size_t, std::size_t) { recovered = 1; });
        require(recovered == 1, "pool recovery after exception");
        const auto caller = std::this_thread::get_id();
        stitch::parallel_image_rows(8, 8, 32, [&](int first, int last) {
            require(std::this_thread::get_id() == caller && first == 0 && last == 8,
                    "small image pass should remain serial");
        });
        // Independent external callers own independent pools.
        std::vector<std::exception_ptr> failures(2);
        std::vector<std::jthread> callers;
        for (int k = 0; k < 2; ++k)
            callers.emplace_back([&, k] {
                try {
                    std::vector<int> values(2048);
                    for (int pass = 0; pass < 5; ++pass)
                        stitch::parallel_ranges(values.size(), 8,
                                                [&](std::size_t a, std::size_t b) {
                                                    for (auto i = a; i < b; ++i)
                                                        ++values[i];
                                                });
                    for (int value : values)
                        require(value == 5, "concurrent callers interfered");
                } catch (...) {
                    failures[k] = std::current_exception();
                }
            });
        callers.clear();
        for (auto failure : failures)
            if (failure)
                std::rethrow_exception(failure);
        std::vector<float> finite(stitch::image_grain * 8, 0);
        finite.back() = std::numeric_limits<float>::infinity();
        caught = false;
        try {
            stitch::validate_finite_samples(finite, 8);
        } catch (const std::invalid_argument &) {
            caught = true;
        }
        require(caught, "parallel validation missed remote invalid sample");
        std::cout
            << "Persistent pool coverage, nesting, exceptions, recovery and concurrency passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
