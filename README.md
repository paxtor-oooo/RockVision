# RockVision

RockVision 是面向 Rockchip RK3588 系列开发板的多路视频分析程序。它可以同时读取 1～6 路本地视频或 RTSP 流，使用 RKNN 模型检测人员、安全帽和手机，将检测框叠加到拼接画面上，保存为 FLV 文件或通过 RTMP 推流。

程序使用 C++17 编写。FFmpeg 负责解封装和输出封装，Rockchip MPP 负责视频硬件编解码，三个 NPU 核心并行执行推理，OpenCV 负责图像处理和画面拼接。

## 快速开始

将整个 `RockVision` 目录复制到运行 **AArch64 Linux** 的开发板上，保留各子目录的相对位置。板端需要可用的 MPP 和 NPU 驱动，以及 Bash、CMake、Make 和支持 C++17 的编译器。项目已附带 FFmpeg、MPP、RKNN 和 OpenCV 的头文件与库。

以下命令均从项目根目录执行。首次运行建议先用自带的四路视频，关闭输出，无需连接摄像头或推流服务器。

```bash
bash scripts/check_environment.sh
bash scripts/build.sh

(
  cd demo_multhread_decode_infer_mulmodel/build-release || exit 1
  ./myDemo 4 off
)
```

启动后应看到 `Inference pool=2 workers=3 contexts=9`。观察终端的 `[monitor]` 日志，确认各路 `decode` 和 `infer` 持续有数据。按 **Ctrl+C** 停止程序。

`off` 模式仍会执行解码、推理和拼图，但不会弹出预览窗口，也不会编码或写出视频。要检查检测框和拼接效果，可以录制一段本地视频，停止后播放项目根目录下的 `result.flv`。

```bash
(
  cd demo_multhread_decode_infer_mulmodel/build-release || exit 1
  ./myDemo 4 ../../result.flv
)
```

## 配置输入和输出

**直接执行 `bash scripts/run.sh` 会读取 [config/app.conf](config/app.conf)，并尝试向其中预设的局域网地址推流。** 建议为自己的环境单独建一份配置。以下示例将第一路换成摄像头，第二路保留自带的 `media/2.mp4`。

```bash
# config/local.conf
STREAM_COUNT=2
STREAM_URL_0='rtsp://192.168.1.100:554/stream1'
RTMP_URL='../../camera.flv'
OPENCV_THREADS=2
INFER_POOL_SIZE=2
```

将示例地址换成实际摄像头地址后运行 `bash scripts/run.sh config/local.conf`。脚本通过 Bash 加载配置，只使用可信的配置文件。含账号或密码的地址请保留在本地。

| 配置项 | 取值与作用 |
| --- | --- |
| `STREAM_COUNT` | 输入路数，范围 1～6，示例配置为 4 |
| `STREAM_URL_0` ～ `STREAM_URL_5` | 从 0 开始编号，可填写本地文件路径或 RTSP 地址。视频编码支持 H.264 和 H.265/HEVC |
| `RTMP_URL` | 填 `off` 关闭输出，填 `../../result.flv` 保存文件，填 `rtmp://服务器地址/live/stream` 推流 |
| `OPENCV_THREADS` | OpenCV 使用的线程数，示例配置为 2 |
| `INFER_POOL_SIZE` | 同时处于推理流程中的最大帧数，默认 2，允许 1～6，实际容量不超过输入路数 |

未指定地址的前四路依次读取 `media/1.mp4` 到 `media/4.mp4`，第五、六路分别复用 `2.mp4` 和 `3.mp4`。如果需要六路独立输入，请显式设置后两路地址。

**路径以程序运行目录为准。** `run.sh` 先加载配置，再切换到 `demo_multhread_decode_infer_mulmodel/build-release/` 启动程序。视频、模型和 CSV 的相对路径都从这里解析。例如，项目根目录下的自备视频应写成 `STREAM_URL_0='../../media/input.mp4'`，也可以直接用绝对路径。

## 处理流程

每路输入独立解封装和解码，缓存最新视频帧。调度器按帧序号跳过已经处理过的帧，将选中的帧拆成三个检测任务。三个工作线程各持有人员、安全帽和手机模型的一套实例，共九个 RKNN 上下文。每路同时最多占用一个帧槽位，三个任务完成后再汇总该帧的结果。

拼图线程读取各路最新画面和最近一次检测结果，将检测框缩放到对应的 640 × 360 区域。推理与拼图异步运行，因此检测框可能滞后于画面，输出帧率也不能直接代表检测速度。

| 输入路数 | 拼接画布 | 输出设置 |
| --- | --- | --- |
| 1～4 路 | 1280 × 720 | H.264，目标 24 FPS，码率 2 Mbps |
| 5～6 路 | 1280 × 1080 | H.264，目标 24 FPS，码率 2 Mbps |

## 性能监控

需要分析耗时时，可在运行时开启分阶段统计和逐帧采样。下面的命令使用自带视频，关闭推流，并把两份 CSV 写到项目根目录。

```bash
(
  cd demo_multhread_decode_infer_mulmodel/build-release || exit 1
  MONITOR_DETAIL=1 MONITOR_CSV=../../monitor.csv \
    INFER_SAMPLES=../../frames.csv INFER_POOL_SIZE=2 ./myDemo 4 off
)
```

- `monitor.csv` 按统计窗口记录各路数据。`decode` 为解码帧率，`infer` 为单路完成三个模型推理和融合的帧率，`infer_total` 为各路之和。每帧只计一次。
- `frames.csv` 逐帧记录流编号、帧序号、处理耗时 `latency_us` 和成功标记 `success`。耗时单位为微秒，不包含后续推流和播放延迟。

两份 CSV 都以追加方式写入。比较不同资源池容量时，保持输入和输出方式一致，每轮使用新的文件名，避免混入上一轮数据。

## 源码与测试

主程序位于 [demo_multhread_decode_infer_mulmodel](demo_multhread_decode_infer_mulmodel/)。阅读源码时可以从以下几个入口开始。

| 文件 | 职责 |
| --- | --- |
| [main.cpp](demo_multhread_decode_infer_mulmodel/main.cpp) | 初始化模型、启动各路输入、调度推理、拼接画面和退出清理 |
| [lib/stream_loader.cpp](demo_multhread_decode_infer_mulmodel/lib/stream_loader.cpp) | 读取视频流并向 MPP 解码器提交数据 |
| [include/inference_pool.hpp](demo_multhread_decode_infer_mulmodel/include/inference_pool.hpp) | 管理帧槽位、分配模型任务和回收已完成的帧 |
| [lib/detection_fusion_manager.cpp](demo_multhread_decode_infer_mulmodel/lib/detection_fusion_manager.cpp) | 融合多模型检测结果并绘制检测框 |
| [lib/streaming_manager.cpp](demo_multhread_decode_infer_mulmodel/lib/streaming_manager.cpp) | 管理输出队列、硬件编码和 FLV/RTMP 输出 |
| [lib/runtime_monitor.cpp](demo_multhread_decode_infer_mulmodel/lib/runtime_monitor.cpp) | 汇总运行指标并写入日志和 CSV |

调度器可以独立测试，无需加载模型或连接开发板。在有 C++17 编译器的 Linux 环境中执行以下命令，测试会覆盖单路、四路和六路输入下的不同资源池容量。

```bash
(
  cd demo_multhread_decode_infer_mulmodel || exit 1
  g++ -std=c++17 -pthread -Iinclude tests/inference_pool_test.cpp -o pool_test
  ./pool_test
)
```

## 常见问题

**提示找不到模型或视频。** 检查是否保留了完整目录结构，以及启动时的工作目录。直接从项目根目录执行深层路径下的 `myDemo` 会导致程序内置的 `../../models/` 和 `../../media/` 路径失效。

**编译中途被系统终止。** 开发板内存有限时，可用 `BUILD_JOBS=2 bash scripts/build.sh` 降低并行编译数量。若启动时报动态库缺失，运行 `ldd demo_multhread_decode_infer_mulmodel/build-release/myDemo`，检查标有 `not found` 的依赖。

**推流初始化失败。** 先用 `off` 确认输入和推理正常，再写入本地 FLV 验证编码。若文件能正常播放，重点检查 RTMP 服务是否已启动、开发板能否访问服务器，以及推流地址是否正确。
