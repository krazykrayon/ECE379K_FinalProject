#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace stitch {

// Persistent reusable worker pool with cache-line-aligned per-worker dispatch slots.
// Key HPC properties (specifically designed for dual-socket 256-thread AMD EPYC 7763):
//  1. Zero per-call OS thread creation/teardown overhead (threads persist across calls).
//  2. Selective wakeup: when a coarse pyramid level needs only K workers, only slots
//     [0..K-2] are notified; remaining threads stay asleep with zero mutex contention.
//  3. Static contiguous range partitioning [begin, end): zero atomic work-queue bouncing
//     across NUMA sockets and zero false sharing inside hot loops.
//  4. Grain-size floor (`min_chunk`): prevents oversubscribing tiny workloads.
class ThreadPool {
public:
    static ThreadPool& instance() {
        static ThreadPool pool;
        return pool;
    }

    template <class Fn>
    void parallel_for(int count, int threads, int min_chunk, const Fn& fn) {
        if (count <= 0) return;
        const int grain = std::max(1, min_chunk);
        const int max_useful = std::max(1, (count + grain - 1) / grain);
        const int workers = std::min({count, threads, max_useful, 256});
        if (workers <= 1 || in_worker_thread()) {
            fn(0, count);
            return;
        }

        std::unique_lock<std::mutex> call_lock(caller_mtx_);
        ensure_workers(workers - 1);

        const auto invoker = [](const void* ctx, int b, int e) {
            (*static_cast<const Fn*>(ctx))(b, e);
        };

        std::exception_ptr worker_err = nullptr;
        std::mutex err_mtx;
        const int bg = workers - 1;

        // Synchronize with previous batch's final notifier before resetting batch state.
        {
            std::lock_guard<std::mutex> lk(done_mtx_);
            batch_done_.store(false, std::memory_order_relaxed);
            remaining_.store(bg, std::memory_order_release);
        }

        for (int w = 0; w < bg; ++w) {
            const int slot_idx = w + 1;
            const int begin = static_cast<int>(static_cast<long long>(count) * slot_idx / workers);
            const int end = static_cast<int>(static_cast<long long>(count) * (slot_idx + 1) / workers);
            WorkerSlot& s = *slots_[static_cast<std::size_t>(w)];
            {
                std::lock_guard<std::mutex> lk(s.mtx);
                s.invoker = invoker;
                s.ctx = &fn;
                s.begin = begin;
                s.end = end;
                s.err_out = &worker_err;
                s.err_mtx = &err_mtx;
                s.has_work = true;
            }
            s.cv.notify_one();
        }

        // Calling thread executes chunk 0 directly.
        const int c0_end = static_cast<int>(static_cast<long long>(count) / workers);
        std::exception_ptr caller_err = nullptr;
        try {
            fn(0, c0_end);
        } catch (...) {
            caller_err = std::current_exception();
        }

        // Wait for all dispatched background workers to finish this batch.
        if (!batch_done_.load(std::memory_order_acquire)) {
            for (int spin = 0; spin < 128 && !batch_done_.load(std::memory_order_acquire); ++spin) {
                std::this_thread::yield();
            }
            if (!batch_done_.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(done_mtx_);
                done_cv_.wait(lk, [&] { return batch_done_.load(std::memory_order_acquire); });
            }
        }

        if (caller_err) std::rethrow_exception(caller_err);
        if (worker_err) std::rethrow_exception(worker_err);
    }

private:
    struct alignas(64) WorkerSlot {
        std::mutex mtx;
        std::condition_variable cv;
        void (*invoker)(const void*, int, int) = nullptr;
        const void* ctx = nullptr;
        int begin = 0;
        int end = 0;
        std::exception_ptr* err_out = nullptr;
        std::mutex* err_mtx = nullptr;
        bool has_work = false;
        bool stop = false;
        std::thread thread;
    };

    ThreadPool() = default;

    ~ThreadPool() {
        for (auto& sp : slots_) {
            {
                std::lock_guard<std::mutex> lk(sp->mtx);
                sp->stop = true;
            }
            sp->cv.notify_one();
        }
        for (auto& sp : slots_) {
            if (sp->thread.joinable()) sp->thread.join();
        }
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    static bool& in_worker_thread() {
        thread_local bool flag = false;
        return flag;
    }

    void ensure_workers(int needed) {
        const int target = std::min(needed, 255);
        while (static_cast<int>(slots_.size()) < target) {
            auto slot = std::make_unique<WorkerSlot>();
            WorkerSlot* raw = slot.get();
            slot->thread = std::thread([this, raw] { worker_loop(raw); });
            slots_.push_back(std::move(slot));
        }
    }

    void worker_loop(WorkerSlot* s) {
        in_worker_thread() = true;
        for (;;) {
            void (*invoker)(const void*, int, int) = nullptr;
            const void* ctx = nullptr;
            int begin = 0, end = 0;
            std::exception_ptr* err_out = nullptr;
            std::mutex* err_mtx = nullptr;
            {
                std::unique_lock<std::mutex> lk(s->mtx);
                s->cv.wait(lk, [s] { return s->stop || s->has_work; });
                if (s->stop) return;
                invoker = s->invoker;
                ctx = s->ctx;
                begin = s->begin;
                end = s->end;
                err_out = s->err_out;
                err_mtx = s->err_mtx;
                s->has_work = false;
            }

            if (begin < end && invoker) {
                try {
                    invoker(ctx, begin, end);
                } catch (...) {
                    if (err_mtx && err_out) {
                        std::lock_guard<std::mutex> elk(*err_mtx);
                        if (!*err_out) *err_out = std::current_exception();
                    }
                }
            }

            if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lk(done_mtx_);
                batch_done_.store(true, std::memory_order_release);
                done_cv_.notify_one();
            }
        }
    }

    std::mutex caller_mtx_;
    std::mutex done_mtx_;
    std::condition_variable done_cv_;
    std::atomic<int> remaining_{0};
    std::atomic<bool> batch_done_{true};
    std::vector<std::unique_ptr<WorkerSlot>> slots_;
};

// Convenience helper for contiguous chunked parallel execution.
template <class Fn>
inline void parallel_for_range(int count, int threads, int min_chunk, const Fn& fn) {
    ThreadPool::instance().parallel_for(count, threads, min_chunk, fn);
}

} // namespace stitch
