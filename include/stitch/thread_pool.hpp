#pragma once

#include <algorithm>
#include <condition_variable>
#include <exception>
#include <functional>
#include <latch>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace stitch::detail {

inline thread_local bool inside_parallel = false;
struct ParallelScope {
    bool previous = inside_parallel;
    ParallelScope() {
        inside_parallel = true;
    }
    ~ParallelScope() {
        inside_parallel = previous;
    }
};

// Implements the persistent/static-dispatch design described by the CPU teammate.
// Each calling host thread owns its own pool; independent callers never share jobs.
// Nested parallel calls execute inline. Only active workers are notified, and the
// caller participates. Every invocation completes before referenced inputs expire.
class ThreadPool {
    struct alignas(64) Slot {
        std::mutex mutex;
        std::condition_variable wake;
        std::function<void()> job;
        bool stop = false;
        std::jthread thread;

        void loop() {
            for (;;) {
                std::function<void()> task;
                {
                    std::unique_lock lock(mutex);
                    wake.wait(lock, [&] { return stop || bool(job); });
                    if (stop)
                        return;
                    task = std::move(job);
                }
                task();
            }
        }
        ~Slot() {
            {
                std::lock_guard lock(mutex);
                stop = true;
            }
            wake.notify_one();
            if (thread.joinable())
                thread.join();
        }
    };
    std::vector<std::unique_ptr<Slot>> slots_;

    void grow(std::size_t count) {
        // Reserve before starting workers: publishing a started Slot cannot fail.
        slots_.reserve(count);
        while (slots_.size() < count) {
            auto slot = std::make_unique<Slot>();
            auto *address = slot.get();
            slot->thread = std::jthread([address] { address->loop(); });
            slots_.push_back(std::move(slot));
        }
    }

  public:
    template <class F>
    void run(std::size_t count, int requested, const F &work, std::size_t grain = 1) {
        if (requested < 1 || grain == 0)
            throw std::invalid_argument("Positive worker count and grain required");
        if (!count)
            return;
        const auto useful = std::max<std::size_t>(1, count / grain);
        const auto workers = std::min({count, useful, std::size_t(std::min(requested, 256))});
        if (workers == 1 || inside_parallel) {
            work(0, count);
            return;
        }
        ParallelScope caller_scope;
        grow(workers - 1);
        std::latch finished(static_cast<std::ptrdiff_t>(workers - 1));
        std::vector<std::exception_ptr> failures(workers);
        const auto boundary = [&](std::size_t i) {
            return count / workers * i + std::min(count % workers, i);
        };
        const auto execute = [&](std::size_t i) {
            ParallelScope scope;
            try {
                work(boundary(i), boundary(i + 1));
            } catch (...) {
                failures[i] = std::current_exception();
            }
        };
        // Construct every potentially allocating function before submitting any.
        std::vector<std::function<void()>> jobs;
        jobs.reserve(workers - 1);
        for (std::size_t i = 1; i < workers; ++i)
            jobs.emplace_back([&, i] {
                execute(i);
                finished.count_down();
            });
        for (std::size_t i = 1; i < workers; ++i) {
            auto &slot = *slots_[i - 1];
            {
                std::lock_guard lock(slot.mutex);
                slot.job = std::move(jobs[i - 1]);
            }
            slot.wake.notify_one();
        }
        execute(0);
        finished.wait();
        for (const auto &failure : failures)
            if (failure)
                std::rethrow_exception(failure);
    }
};

inline ThreadPool &thread_pool() {
    thread_local ThreadPool pool;
    return pool;
}
} // namespace stitch::detail
