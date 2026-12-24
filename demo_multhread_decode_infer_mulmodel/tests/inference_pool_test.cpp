// 独立调度测试，用帧编号代替模型输出，无需开发板。请从应用源码目录编译，保留断言。
// g++ -std=c++17 -pthread -Iinclude tests/inference_pool_test.cpp -o pool_test
#include "inference_pool.hpp"
#include <cassert>
#include <iostream>

struct Frame {
    std::chrono::steady_clock::time_point queued, finished;
    int id, stream;
    int results[3];
};

void test(int capacity, int streams) {
    InferencePool<Frame> pool(capacity);
    std::atomic<bool> stop{false}, secondPublished{false};
    std::array<bool, 6> active{};
    std::array<int, 6> count{};
    std::array<std::thread::id, 3> owners{};
    int submitted = 0, done = 0, failures = 0, peak = 0;
    constexpr int frames = 1200;
    auto prepare = [&](int i, Frame& f) {
        assert(!active[i]);
        active[i] = true;
        ++count[i];
        f = Frame{{}, {}, ++submitted, i, {}};
        if (submitted == frames) stop = true; // 带任务退出，检查是否排空。
        if (submitted - done > peak) peak = submitted - done;
        assert(peak <= capacity);
        return true;
    };
    auto execute = [&](int core, int m, int i, Frame& f) {
        assert(core >= 0 && core < 3 && m >= 0 && m < 3 && f.stream == i);
        auto& owner = owners[core];
        if (owner == std::thread::id{}) owner = std::this_thread::get_id();
        assert(owner == std::this_thread::get_id());
        // 阻塞第一帧的一个任务，直到第二帧已经发布。
        if (capacity > 1 && f.id == 1 && m == 0) {
            auto until = std::chrono::steady_clock::now() + std::chrono::seconds(3);
            while (!secondPublished && std::chrono::steady_clock::now() < until)
                std::this_thread::yield();
            assert(secondPublished);
        }
        assert(!f.results[m]);
        f.results[m] = f.id;
        // 分别模拟抛异常和返回失败。即使同帧两种错误都出现，也只能回收一次。
        if (m == 1 && f.id % 17 == 0) throw 1;
        return m != 2 || f.id % 13 != 0;
    };
    // 核对三个结果的帧编号，检查是否串帧、提前回收或重复发布。
    auto finish = [&](int i, Frame& f, bool ok) {
        assert(active[i] && f.stream == i && f.finished >= f.queued);
        for (int result : f.results) assert(result == f.id);
        assert(ok == (f.id % 17 != 0 && f.id % 13 != 0));
        if (!ok) ++failures;
        if (f.id == 2) secondPublished = true;
        ++done;
        active[i] = false;
    };
    pool.run(streams, stop, prepare, execute, finish);
    assert(done == frames && submitted == frames);
    for (int i = 0; i < streams; ++i) assert(count[i] > 0 && !active[i]);
    std::cout << "capacity=" << capacity << " done=" << done << " peak=" << peak
              << " failed=" << failures << " per stream:";
    for (int i = 0; i < streams; ++i) std::cout << ' ' << count[i];
    std::cout << std::endl;
}

int main() {
    test(1, 1);
    for (int capacity : {2, 3, 4}) test(capacity, 4);
    test(6, 6);
}
