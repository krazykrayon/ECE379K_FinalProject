#pragma once

#include <algorithm>
#include <thread>
#include <vector>

namespace stitch {

// Each worker owns a disjoint half-open row range. jthread joins even if later
// thread creation fails. The callback must not throw from a worker thread.
template <class Function> void parallel_rows(int rows, int threads, const Function &work) {
    const int workers = std::min(rows, threads);
    if (workers <= 1) {
        work(0, rows);
        return;
    }
    std::vector<std::jthread> pool;
    pool.reserve(workers - 1);
    for (int worker = 1; worker < workers; ++worker) {
        const int first = static_cast<int>(static_cast<long long>(rows) * worker / workers);
        const int last = static_cast<int>(static_cast<long long>(rows) * (worker + 1) / workers);
        pool.emplace_back([&, first, last] { work(first, last); });
    }
    work(0, rows / workers);
}

} // namespace stitch
