// Host conversion for a tensor model's parked cells. The serving thread owns each
// job until all its shards finish. Helpers never issue CUDA calls or grow buffers.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>

namespace basalt::models::museglimmer {

class CellWorkers {
    static constexpr int kWorkers = 4;
    std::array<std::thread, kWorkers - 1> helpers_;
    std::mutex mutex_;
    std::condition_variable ready_, done_;
    using Job = std::function<bool(int, int)>;
    const Job* job_ = nullptr;
    int count_ = 1, remaining_ = 0;
    unsigned epoch_ = 0;
    bool ok_ = true, stop_ = false, started_ = false;

    void worker(int id) {
        unsigned last = 0;
        std::unique_lock lock(mutex_);
        for (;;) {
            ready_.wait(lock, [&] { return stop_ || last != epoch_; });
            if (stop_) return;
            last = epoch_;
            lock.unlock();
            bool ok = false;
            try {
                ok = (*job_)(id, count_);
            } catch (...) {
                ok = false;
            }
            lock.lock();
            ok_ &= ok;
            if (--remaining_ == 0) done_.notify_one();
        }
    }

public:
    ~CellWorkers() {
        {
            std::lock_guard lock(mutex_);
            stop_ = true;
        }
        ready_.notify_all();
        for (auto& h : helpers_) if (h.joinable()) h.join();
    }

    bool run(size_t rows, const Job& job) {
        if (rows < 1024) return job(0, 1);
        std::unique_lock lock(mutex_);
        if (!started_) {
            started_ = true;
            const int limit = std::min<unsigned>(kWorkers, std::thread::hardware_concurrency());
            try {
                for (; count_ < limit; ++count_) helpers_[count_ - 1] = std::thread(&CellWorkers::worker, this, count_);
            } catch (const std::system_error&) {
                // Use the helpers already started.
            }
        }
        if (count_ == 1 || job_) {
            lock.unlock();
            return job(0, 1);
        }
        ok_ = true;
        remaining_ = count_ - 1;
        job_ = &job;
        ++epoch_;
        lock.unlock();
        ready_.notify_all();
        bool ok = false;
        {
            // Always wait for helpers before clearing job_ so an exception cannot dangle it.
            struct Finish {
                CellWorkers& self;
                std::unique_lock<std::mutex>& lock;
                ~Finish() {
                    if (!lock.owns_lock()) lock.lock();
                    self.done_.wait(lock, [&] { return self.remaining_ == 0; });
                    self.job_ = nullptr;
                }
            } finish{*this, lock};
            ok = job(0, count_);
        }
        return ok && ok_;
    }
};

// One pair of alternating slabs per rank. Allocated only for a qualifying
// transfer, shared across slots, and drained before returning to the scheduler.
struct CellStaging {
    static constexpr size_t kBytes = 2048u * 2080u;
    std::mutex mutex;
    int device[2] = {-1, -1};
    cudaStream_t stream[2] = {};
    cudaEvent_t ready[2][2] = {};
    uint8_t* slab = nullptr;

    ~CellStaging();
    bool init(const int* devices);
    void release();
    bool drain() const;
    uint8_t* ptr(int rank, int lane) const { return slab + (rank * 2 + lane) * kBytes; }
};

}  // namespace basalt::models::museglimmer
