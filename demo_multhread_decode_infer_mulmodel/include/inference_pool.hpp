#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

// 调度线程负责选帧和回收，三个工作线程从共享队列领取模型任务。
// 任务按入队顺序领取，帧按完成顺序发布。某帧较慢时，其他核心可以提前处理下一帧。
template<class Frame>
class InferencePool {
    // stream 为 -1 表示空闲。remaining 统计尚未返回的任务，包括已领取但仍在执行的任务。
    struct Slot {
        Frame frame{};
        int stream = -1;
        int remaining = 0;
        bool failed = false;
    };
    struct Task { Slot* slot; int model; };

    // 槽位在构造时一次分配，运行期间不扩容，两个队列中的指针始终指向原槽位。
    std::vector<Slot> slots;
    std::vector<Task> pending;
    std::vector<Slot*> completed;
    std::mutex mutex;
    // work 唤醒等待任务的工作线程，ready 唤醒等待完整帧的调度线程。
    std::condition_variable work, ready;
    bool closing = false;
    std::array<std::thread, 3> workers;

    template<class Execute>
    void worker(int core, Execute& execute) {
        for (;;) {
            std::unique_lock<std::mutex> lock(mutex);
            // 关闭后仍处理已入队的任务，队列为空才退出。
            work.wait(lock, [&] { return closing || !pending.empty(); });
            if (pending.empty()) return;
            auto task = pending.front();
            pending.erase(pending.begin());
            // 取出任务后立即解锁，避免一个核心推理时阻塞另外两个核心取任务。
            lock.unlock();

            auto& slot = *task.slot;
            bool ok = false;
            try {
                ok = execute(core, task.model, slot.stream, slot.frame);
            } catch (...) {
                // 单个任务异常也必须参与完成计数。
            }

            // 完成计数和失败标记共用队列锁。只有最后返回的线程能把该帧放进完成队列。
            lock.lock();
            if (!ok) slot.failed = true;
            if (--slot.remaining == 0) {
                slot.frame.finished = Clock::now();
                completed.push_back(&slot);
                ready.notify_one();
            }
        }
    }

    // 正常退出和线程创建中途失败都走这里，确保回调和帧数据在线程退出前仍然有效。
    void shutdown() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            closing = true;
        }
        work.notify_all();
        for (auto& thread : workers)
            if (thread.joinable()) thread.join();
    }

public:
    using Clock = std::chrono::steady_clock;
    explicit InferencePool(int capacity) : slots(capacity) {
        // 最多 6 帧、18 个任务。预留空间，确保同帧任务一次性提交。
        pending.reserve(3 * slots.size());
        completed.reserve(slots.size());
    }

    // prepare 返回真才占用槽位。execute 可并发执行，每帧只在调度线程调用一次 finish。
    template<class Prepare, class Execute, class Finish>
    void run(int streams, const std::atomic<bool>& stop,
             Prepare prepare, Execute execute, Finish finish) {
        // 以下状态只由调度线程修改。active 包括任务已完成但尚未回收的帧。
        std::vector<bool> busy(streams);
        int next = 0;
        size_t active = 0;
        try {
            for (int core = 0; core < 3; ++core)
                workers[core] = std::thread([&, core] { worker(core, execute); });

            while (active || !stop.load()) {
                std::unique_lock<std::mutex> lock(mutex);
                // 优先发布已完成的帧。融合期间不占队列锁，其他核心可以继续取任务。
                if (!completed.empty()) {
                    Slot& slot = *completed.front();
                    completed.erase(completed.begin());
                    lock.unlock();
                    finish(slot.stream, slot.frame, !slot.failed);
                    busy[slot.stream] = false;
                    slot.stream = -1;
                    --active;
                    continue;
                }
                // 池满时等待任意帧完成。收到停止信号后只回收已提交的帧。
                if (active == slots.size() || stop.load()) {
                    if (!active) break;
                    ready.wait(lock, [&] { return !completed.empty(); });
                    continue;
                }
                lock.unlock();

                Slot* freeSlot = nullptr;
                for (auto& slot : slots)
                    if (slot.stream < 0) { freeSlot = &slot; break; }
                bool submitted = false;
                // 从上次成功选中的下一路开始轮询，跳过在途通道和没有新帧的通道。
                for (int n = 0; n < streams && !stop.load(); ++n) {
                    int i = (next + n) % streams;
                    if (busy[i] || !prepare(i, freeSlot->frame)) continue;
                    busy[i] = true;
                    next = (i + 1) % streams;
                    ++active;
                    freeSlot->stream = i;
                    freeSlot->remaining = 3;
                    freeSlot->failed = false;
                    // 一次持锁连续提交三个任务。下一帧只需等它们被领取，无需等它们全部完成。
                    lock.lock();
                    freeSlot->frame.queued = Clock::now();
                    for (int model = 0; model < 3; ++model)
                        pending.push_back({freeSlot, model});
                    lock.unlock();
                    work.notify_all();
                    submitted = true;
                    break;
                }
                // 解码发布新帧不会通知 ready，短暂等待后重新查找新帧，避免空转。
                if (!submitted && !stop.load()) {
                    lock.lock();
                    ready.wait_for(lock, std::chrono::milliseconds(2),
                                   [&] { return !completed.empty(); });
                }
            }
        } catch (...) {
            shutdown();
            throw;
        }
        shutdown();
    }
};
