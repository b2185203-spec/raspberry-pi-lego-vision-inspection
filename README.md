# 基于树莓派和YOLOv8n的视觉检测系统

运行于Raspberry Pi 4B的积木装配视觉检测项目。通过超声波触发USB摄像头截图，定位并校正灰色底板，识别五类积木，再根据黑色参考块判断彩色积木是否缺失或位置错误，通过Web页面反馈结果。

端侧使用C++完成图像处理、ONNX模型推理、位置规则判断与硬件接口调用；Python端提供数据预处理、标注、训练和ONNX导出工具。

## 效果展示

![检测界面](docs/images/detection_ui_1.png)

网页展示实时画面、底板透视图、检测框、类别及业务判断。[另一组检测界面](docs/images/detection_ui_2.png)

![树莓派部署](docs/images/deployment.jpg)

Raspberry Pi 4B、USB摄像头与超声波测距模块组成的检测装置。

## 技术栈

| 层次 | 实际使用技术 |
|---|---|
| 端侧平台 | Raspberry Pi 4B、AArch64 Linux |
| C++系统 | C++17、CMake、标准库线程、互斥锁与原子变量 |
| 视觉与推理 | OpenCV、YOLOv8n、ONNX Runtime CPU Execution Provider、FP32 ONNX |
| 硬件接口 | USB摄像头 / V4L2、libgpiod GPIO、超声波Trig/Echo测距 |
| 结果展示 | Linux Socket、HTTP、MJPEG视频流 |

## 系统流程

```text
超声波距离进入 (0, 12cm) 范围 → 请求下一帧截图
                                 ↓
USB摄像头 / V4L2 → 灰色底板定位 → 800×800透视校正
                                 ↓
640×640 Letterbox与归一化 → YOLOv8n / ORT CPU推理
                                 ↓
置信度筛选与NMS → 黑色参考块相对位置判断 → Web图像与文字反馈
```

超声波条件从不满足变为满足时触发一次截图；快照版本号用于识别新的截图。GPIO承担测距和触发，检测结果由Web页面展示。

检测类别为 `black_reference`、`beige`、`blue`、`brown`、`red`。位置判断选择各类别置信度最高的目标，以黑色参考块所在边统一方向，在800×800校正图上计算相对坐标偏差；先检查缺件，再使用100像素径向阈值判断位置错误。

## 核心工程实现

- **C++模块划分**：`Camera`、`Ultrasonic`、`ImagePreprocessor`、`YoloDetector`、`PositionRules`和`WebServer`分别封装采集、硬件、视觉、推理、规则与展示，由主程序协调。
- **采集与服务协同**由采集与底板处理线程、推理与规则线程、Web 线程分工完成。主线程管理退出，有界队列传递校正结果。
- **底板视觉处理**：HSV阈值分割、椭圆核开闭运算、轮廓与四角点定位、透视变换，将底板统一到800×800，保持校正后的画面方向。
- **推理执行与结果映射**：Session初始化一次并跨帧复用；完成640×640 Letterbox、归一化、ORT Run、输出解码、NMS及检测框坐标还原。
- **业务与硬件衔接**：libgpiod读取超声波Echo脉宽并控制Trig，距离阈值触发检测；位置规则输出缺失/位置错误判断，HTTP接口提供状态、截图和检测结果。
- **独立性能验收**：复用原C++检测类，分开测量普通延迟、资源占用和ORT节点Profiling，并对底板定位、Tensor、检测框和业务结果进行一致性比较。

## 性能优化与离线验收

**正式部署使用 Step 4 的 FP32 流水线。** 默认 ORT 自动线程、队列容量 1，满时丢弃最旧帧。Step 5 的混合精度模型只用于离线实验。下表来自树莓派 4B 真机，所有已验收版本的 15 张固定图片均通过等价性回归。

| 阶段 | 本地提交 | 本轮结果 |
|---|---|---|
| Step 1 六阶段基线 | `751558a` | 串行端到端均值 917.876 ms，P99 942.084 ms |
| Step 2-1 半尺度粗定位与原图精定位 | `56744af` | 底板 424.451 ms，串行均值 894.544 ms |
| Step 2-2 缓冲复用与循环融合 | `5d66700` | ASan 通过，预处理 6.674 ms，串行均值 876.368 ms |
| Step 3 NEON | `ac39d5d` | 归一化微基准 1.750 ms，完整预处理 4.928 ms，串行均值 874.020 ms |
| Step 4 线程与队列 | `e1743c5` | 3 线程不绑核、队满等待时 1.772 FPS。容量 1 丢旧帧时 1.720 FPS、P99 1703.332 ms |
| Step 5 选择性 QDQ | `d600850` | 同组对照 ORT 528.106 → 511.069 ms，FP32 1.844 FPS、混合精度 1.906 FPS |

每组预热 20 次，常规正式测试 300 次。Step 4 丢帧实验每组提交 450 帧。流水线延迟包含排队，不能直接与串行时间对比。所有数据均为离线处理，不含相机采集、超声波等待和 Web 传输。

全图量化曾导致 15 张图均无检测结果。通过回归的混合方案只量化 P3 分类分支的 3/64 个卷积，模型缩小 1.61%。校准集包含验收图，且第二组运行时触发软温度限制，因此这轮结果不足以证明稳定加速或新场景精度。

- [完整报告与各阶段结论](FINAL_REPORT.md#优化结论)
- [16 组延迟、吞吐、阶段占比、内存和温控](FINAL_REPORT.md#完整数据)
- [2026 年 10 月历史性能分析](raspberry_pi/docs/performance_optimization.md) · [历史 100 次验收数据](raspberry_pi/benchmarks/results/20261016_final_acceptance/README.md)

## 离线复现

在具有完整本地提交历史、模型及数据集的树莓派仓库根目录执行。先查看[依赖、校验值和完整脚本](FINAL_REPORT.md#一键复现)。以下命令从报告中提取 Bash 脚本，依次运行 Step 1–5 的验收版本。每次创建独立输出目录，回归失败即停止。无需接入相机。

```bash
set -euo pipefail
export ORT="$HOME/onnxruntime-linux-aarch64-1.26.0"
export MODEL="$PWD/models/lego_yolov8n_manual.onnx"
asan="$HOME/step2-2-fused-kyD9fi/asan-bookworm/extracted/usr/lib/aarch64-linux-gnu"
if [[ -f "$asan/libasan.so.8" ]]; then export STEP22_ASAN_LIBRARY_PATH="$asan"; fi
script=$(mktemp)
sed -n '/^<!-- replay-start -->$/,/^<!-- replay-end -->$/p' FINAL_REPORT.md | sed '1,2d;$d' | sed '$d' > "$script"
grep -qx '#!/usr/bin/env bash' "$script"
bash -n "$script"
bash "$script"
```

## 编译与运行

树莓派端依赖C++17编译器、CMake、OpenCV、libgpiod 2.x C++库和AArch64版ONNX Runtime。使用现有ONNX模型，无需重新训练。

从仓库根目录执行，将ORT路径替换为设备上的实际安装目录：

```bash
cd raspberry_pi
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CXX_FLAGS=-fno-omit-frame-pointer \
    -DONNXRUNTIME_ROOT="$HOME/onnxruntime-linux-aarch64-1.26.0"
cmake --build build --target gpio_test -j2
./build/gpio_test ../models/lego_yolov8n_manual.onnx 0 1
```

三个参数依次为 FP32 模型路径、ORT 线程数（0 自动，1–4 显式设置）、队列容量（1 或 2）。示例使用默认值。
运行用户需要访问 `/dev/video0` 和 `/dev/gpiochip0`。当前源码使用GPIO line offset 23/24作为Trig/Echo，并对摄像头帧顺时针旋转90°。

浏览器访问：

```text
http://树莓派IP:8080
```

离线验收入口与正式硬件程序分开运行，具体命令见[离线复现](#离线复现)。

## 仓库导航

| 目录 | 内容 |
|---|---|
| [raspberry_pi/](raspberry_pi/) | C++正式程序、硬件接口与检测模块 |
| [raspberry_pi/benchmarks/](raspberry_pi/benchmarks/) | 独立测试入口、参数对照和验收数据 |
| [python/](python/) | 数据预处理、人工标注、训练及ONNX导出工具 |
| [models/](models/) | 模型权重与ONNX文件 |
| [dataset/](dataset/) | 项目数据与标注 |
| [results/](results/) | 模型训练结果 |

模型训练记录见[训练曲线](docs/images/training_results.png)和[混淆矩阵](docs/images/confusion_matrix.png)。训练指标与本次15张图片的性能/一致性验收分别记录。

项目当前检测五类固定积木，业务规则针对既定底板布局，判断范围为缺件与位置错误。
