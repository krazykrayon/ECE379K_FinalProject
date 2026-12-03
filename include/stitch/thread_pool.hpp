#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

namespace stitch::detail {

inline void cpu_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(_M_ARM64)
    __yield();
#endif
}

inline std::size_t hardware_threads() noexcept {
    static const std::size_t detected = [] {
        const auto n = std::thread::hardware_concurrency();
        return n ? static_cast<std::size_t>(n) : std::size_t(1);
    }();
    return detected;
}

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

// Persistent per-calling-thread pool with cache-line-aligned slots, zero
// per-dispatch heap allocations, adaptive spin-then-sleep wakeups, and
// per-slot completion epochs (avoiding shared-latch atomic contention).
// Nested parallel calls execute inline.
class ThreadPool {
    struct alignas(64) Slot {
        std::atomic<std::uint64_t> ready_epoch{0};
        std::atomic<std::uint64_t> done_epoch{0};
        std::atomic<bool> sleeping{false};
        std::atomic<bool> stop{false};
        std::atomic<int> spin_limit{0};
        std::uint64_t dispatched_epoch = 0;
        void (*fn)(void *, std::size_t) = nullptr;
        void *ctx = nullptr;
        std::size_t worker_index = 0;
        std::mutex mutex;
        std::condition_variable wake;
        std::jthread thread;

        void loop() {
            std::uint64_t seen = 0;
            for (;;) {
                const std::uint64_t next = seen + 1;
                const int spins = spin_limit.load(std::memory_order_relaxed);
                for (int s = 0; s < spins &&
                                ready_epoch.load(std::memory_order_acquire) < next &&
                                !stop.load(std::memory_order_acquire);
                     ++s) {
                    cpu_pause();
                }
                if (ready_epoch.load(std::memory_order_acquire) < next &&
                    !stop.load(std::memory_order_acquire)) {
                    std::unique_lock lock(mutex);
                    sleeping.store(true, std::memory_order_seq_cst);
                    wake.wait(lock, [&] {
                        return stop.load(std::memory_order_seq_cst) ||
                               ready_epoch.load(std::memory_order_seq_cst) >= next;
                    });
                    sleeping.store(false, std::memory_order_relaxed);
                }
                if (stop.load(std::memory_order_acquire))
                    return;
                seen = next;
                fn(ctx, worker_index);
                done_epoch.store(seen, std::memory_order_release);
            }
        }
        ~Slot() {
            {
                std::lock_guard lock(mutex);
                stop.store(true, std::memory_order_seq_cst);
            }
            wake.notify_one();
            if (thread.joinable())
                thread.join();
        }
    };
    std::vector<std::unique_ptr<Slot>> slots_;
    std::vector<std::exception_ptr> failures_;

    void grow(std::size_t count) {
        // Reserve before starting workers: publishing a started Slot cannot fail.
        slots_.reserve(count);
        if (failures_.size() < count + 1)
            failures_.resize(count + 1);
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
        struct DispatchState {
            std::size_t count;
            std::size_t workers;
            const F *work;
            std::exception_ptr *failures;
        } state{count, workers, &work, failures_.data()};

        auto trampoline = +[](void *raw, std::size_t i) {
            auto &s = *static_cast<DispatchState *>(raw);
            const auto first = s.count / s.workers * i + std::min(s.count % s.workers, i);
            const auto last =
                s.count / s.workers * (i + 1) + std::min(s.count % s.workers, i + 1);
            ParallelScope scope;
            try {
                (*s.work)(first, last);
            } catch (...) {
                s.failures[i] = std::current_exception();
            }
        };

        const int spins = workers <= hardware_threads() ? 512 : 0;
        for (std::size_t i = 1; i < workers; ++i) {
            auto &slot = *slots_[i - 1];
            slot.fn = trampoline;
            slot.ctx = &state;
            slot.worker_index = i;
            slot.spin_limit.store(spins, std::memory_order_relaxed);
            const auto target = ++slot.dispatched_epoch;
            slot.ready_epoch.store(target, std::memory_order_seq_cst);
            if (slot.sleeping.load(std::memory_order_seq_cst)) {
                std::lock_guard lock(slot.mutex);
                slot.wake.notify_one();
            }
        }
        trampoline(&state, 0);
        for (std::size_t i = 1; i < workers; ++i) {
            auto &slot = *slots_[i - 1];
            const auto target = slot.dispatched_epoch;
            int wait_spins = 0;
            while (slot.done_epoch.load(std::memory_order_acquire) < target) {
                if (wait_spins < spins) {
                    cpu_pause();
                    ++wait_spins;
                } else {
                    std::this_thread::yield();
                }
            }
        }
        std::exception_ptr first_failure;
        for (std::size_t i = 0; i < workers; ++i) {
            if (failures_[i]) {
                if (!first_failure)
                    first_failure = failures_[i];
                failures_[i] = nullptr;
            }
        }
        if (first_failure)
            std::rethrow_exception(first_failure);
    }
};

inline ThreadPool &thread_pool() {
    thread_local ThreadPool pool;
    return pool;
}
} // namespace stitch::detail
