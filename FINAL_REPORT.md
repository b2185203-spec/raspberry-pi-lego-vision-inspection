# 树莓派积木检测系统｜端侧性能与验收报告

**正式部署沿用 Step 4 的 FP32 模型和流水线。** [部署命令](README.md#编译与运行)使用 `models/lego_yolov8n_manual.onnx`。Step 5 仅增加离线混合精度实验工具，没有替换生产模型、入口或规则。本文汇总 2026-12-23 至 24 日的真机记录，文末保留 10 月的历史验收。

[测试口径](#测试口径) · [优化结论](#优化结论) · [完整数据](#完整数据) · [一键复现](#一键复现) · [历史验收](#历史验收)

## 测试口径

- Raspberry Pi 4 Model B Rev 1.4，4 核 Cortex-A72，AArch64 Linux，GCC 14.2.0，OpenCV 4.10.0（4 线程），ONNX Runtime 1.26.0 CPU EP。性能构建使用 C++17、RelWithDebInfo 和 `-fno-omit-frame-pointer`。
- [固定清单](raspberry_pi/benchmarks/acceptance/image_manifest.csv)含 3 张完整装配和 12 张缺件图。每组预热 20 次，常规压测 15 张 × 20 轮，丢帧实验 15 张 × 30 轮。16 组共完成 5,051 帧，不计预热、算子微基准、ASan 和回归。没有测量超声波触发、真实采集或 Web 传输延迟。
- 每个验收版本都通过 15/15。Step 1 对比直接运行与插桩结果。后续检查底板定位、四个独立角点、透视像素、框和类别配对、业务判断与预览图。Step 2–3 对照 Step 1，Step 4 对照已验收 Step 3，Step 5 先核对 FP32 再与混合精度逐图比较。输出张量的数值差异另列。
- Step 1–3 的串行端到端时间从读图到绘制。Step 4–5 的帧延迟还包含排队，FPS 为完成帧数除以该阶段实际墙钟时间。延迟分位数只统计完成帧，按排序后 `(n−1)×q` 线性插值。不能用流水线 FPS 的倒数代替单帧延迟。
- 下列提交均为本地 Git 历史。日志与模型保留在独立验收目录，复现不依赖已发布的远端分支。

| 阶段 | 本地提交 | 验收内容 |
| --- | ---: | ---: |
| 1 | `751558a921f65a0892d0cad4d2b326754ff6739f` | 六阶段基线 |
| 2-1 | `56744af84acc96c96c01b29701fb158364bc6a24` | 半尺度粗定位与原图精定位 |
| 2-2 | `5d6670028601b3ad0cbce590c8b093c0509c8b27` | 输入复用及融合 |
| 3 | `ac39d5d0a57bc106dda8cc35a0cd29f96c89a903` | NEON 微基准及合入 |
| 4 | `e1743c51a8f84845e06d3f0a5aae96739ca3f66c` | FP32 流水线与线程对照 |
| 5 | `d60085060e4469b08f468f5f1fb0b77395f8ddae` | 仅混合精度实验 |

## 优化结论

### Step 1–3 串行优化

1. **Step 1** 的 ORT 和底板处理分别占 48.79% 与 47.32%。设备返回 `perf: command not found`，按六阶段计时定位瓶颈，没有推断函数级热点。
2. **Step 2-1** 直接把降采样角点乘二时，`missing_blue_014.jpg` 出现重复角点，最大坐标偏差 399.438 px。验收版仅用 1/2 尺度粗定位，再回原分辨率精定位。底板阶段从 434.360 降到 424.451 ms。
3. **Step 2-2** 预分配输入缓冲，把 BGR→RGB、HWC→CHW 和归一化合并。预处理从 22.994 降到 6.674 ms。原 ASan 在地址空间初始化时失败，改用私有目录中的 Debian Bookworm GCC 12 `libasan.so.8` 后通过 15 张检查。FP32 舍入顺序改变，ORT 输出相对 Step 2-1 的最大绝对差为 0.0006103515625，在 `atol=1e-5, rtol=1e-4` 下无超差元素。框与判断全部一致。
4. **Step 3** 合入手写 NEON 后，预处理为 4.928 ms，串行端到端均值从 Step 1 的 917.876 降至 874.020 ms（下降 4.78%）。相对 Step 2-2 的 ORT 输出逐字节一致。表中预处理包括缩放与补边，下面的微基准只测归一化与布局转换。

| 640×640 算子 | 均值 ms | 有效 GB/s | 对标量最大绝对误差 | 反汇编观察 |
|---|---:|---:|---:|---|
| 标量 `-O3 -fno-tree-vectorize` | 3.625878 | 1.694486 | 基准 | 无向量归一化 |
| 自动向量化 `-O3` | 1.755702 | 3.499454 | 0 | 有向量归一化 |
| 手写 NEON `-O3` | 1.749916 | 3.511026 | 0 | `ld3`、`ucvtf`、`fmul` |

使用 `all_correct_001.jpg`，每版预热 20 次、计时 500 次，尾部检查通过。读 1,228,800 B、写 4,915,200 B，每帧按 6,144,000 B 折算有效带宽。温度 49.1 → 50.1°C，前后状态均为 `0x0`。自动与手写相差约 0.33%，同期 memcpy 对照为 5.516596 GB/s。向量化显著降低标量计算开销，转换、重排和访存仍有成本，现有数据不足以证明 DRAM 带宽饱和。

### Step 4 线程与队列

**正式参数**为 ORT 自动线程（参数 0）、容量 1、满时丢最旧帧。以下 3 线程是实验选择。生产者处理采集与底板，消费者完成推理、规则与结果发布。队列测试、SIGINT 和 SIGTERM 退出检查通过。

- **自由**允许 CPU 0–3。**绑**将消费者与 ORT 限于 CPU 0–2，生产者固定在 CPU 3。线程扫描均为容量 1、队满等待，各完成 300 帧。3 线程自由调度的吞吐最高（1.772 FPS）。绑核改善了 1、2 线程的 P99，3、4 线程的 P99 反而升高。4 线程与外部处理并行时表现较差，温度差异也会影响结果。
- **Q1/Q2** 使用 3 线程自由调度，满时丢旧帧。各提交 450 帧，容量 1 完成 439、丢 11，容量 2 完成 412、丢 38。Q2 的 FPS 高 6.47%，P99 增加 419.714 ms。输入产生速率与温度不同，不能将差异完全归因于容量。重视结果新鲜度时保留容量 1。

### Step 5 混合精度实验

使用 ONNX 1.21.0、ORT 1.26.0，静态 QDQ、MinMax、逐通道权重、带符号 INT8。原模型 opset 12 无法通过带 `axis` 的反量化检查，转换为 opset 13 副本后，15 张原始输出逐字节相同。校准取仓库全部 100 张图，94 张透视校正，6 张定位失败仅在校准时按原图缩放补边。校准集包含全部验收图，结论限于回归一致性，不能用来评估未见样本的准确率。

| 方案 | 字节数 | 分数 ≥ 0.40 | 最终目标数 | 回归 |
|---|---:|---:|---:|---|
| 原始 FP32 | 12,241,632 | 545 | 63 | 15/15 |
| 全图 QDQ（失败） | 3,525,932 | 0 | 0 | 0/15，未压测 |
| P3 混合精度 | 12,044,049 | 545 | 63 | 15/15 |

全图 QDQ 把坐标与类别分数拼接后统一量化，输出步长 2.4995978 使 0–1 的分数归零，15 张均未检测到 `black_reference`。修复版只对 P3 高分辨率分类分支的 3/64 个卷积做 QDQ，保留共享特征的其他消费者、坐标回归和输出拼接为浮点。阈值与 NMS 不变。P3 最高分约 0.00457，低于阈值，最终 63 条检测记录完全相同。该结果不能外推到依赖 P3 检出的小目标。

两组均用 3 线程、CPU 0–3、容量 1、队满等待，均完成 300 帧且未丢帧。混合模型缩小 1.61%，本轮 ORT 均值下降 3.23%，FPS 增加 3.38%。排队从 569.431 降到 407.380 ms，解释了大部分端到端变化。第二组起温高 12.6°C，途中采到 81.8°C 和 `0xe0008`。只有一对顺序运行，不足以确认稳定加速，**保留 Step 4 FP32 部署**。

## 完整数据

### 端到端延迟与吞吐量

除完成帧数和 FPS 外均为 ms。非推理均值等于端到端均值减 ORT 均值。串行实验未单独测连续吞吐量。

| 组别 | 完成 | FPS | 均值 | 非推理 | ORT | P50 | P95 | P99 | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 300 | — | 917.876 | 470.020 | 447.856 | 918.636 | 923.792 | 942.084 | 958.537 |
| 2-1 | 300 | — | 894.544 | 460.082 | 434.461 | 903.604 | 934.720 | 939.339 | 948.543 |
| 2-2 | 300 | — | 876.368 | 443.967 | 432.401 | 885.797 | 920.357 | 925.735 | 972.328 |
| 3 | 300 | — | 874.020 | 441.600 | 432.420 | 883.041 | 916.913 | 922.165 | 928.187 |
| 4·1自由 | 300 | 0.871 | 3427.524 | 2291.065 | 1136.459 | 3439.001 | 3442.564 | 3444.086 | 3448.332 |
| 4·1绑 | 300 | 0.904 | 3301.854 | 2207.608 | 1094.246 | 3314.133 | 3316.211 | 3316.857 | 3317.183 |
| 4·2自由 | 300 | 1.562 | 1907.129 | 1280.364 | 626.765 | 1915.907 | 1920.399 | 1925.329 | 1927.307 |
| 4·2绑 | 300 | 1.584 | 1880.965 | 1262.342 | 618.622 | 1889.799 | 1894.329 | 1899.048 | 1903.948 |
| 4·3自由 | 300 | 1.772 | 1631.981 | 1082.122 | 549.859 | 1652.709 | 1719.466 | 1754.682 | 1768.507 |
| 4·3绑 | 300 | 1.726 | 1698.814 | 1135.429 | 563.386 | 1714.672 | 1774.342 | 1790.753 | 1808.178 |
| 4·4自由 | 300 | 1.245 | 2363.297 | 1577.839 | 785.458 | 2382.875 | 2509.919 | 2536.043 | 2595.827 |
| 4·4绑 | 300 | 1.137 | 2624.032 | 1764.377 | 859.654 | 2607.862 | 2979.472 | 3092.242 | 3119.984 |
| 4·Q1 | 439 | 1.720 | 1394.004 | 827.939 | 566.065 | 1417.149 | 1645.062 | 1703.332 | 1787.519 |
| 4·Q2 | 412 | 1.832 | 1789.349 | 1256.311 | 533.038 | 1806.471 | 2075.770 | 2123.045 | 2148.865 |
| 5·FP32 | 300 | 1.844 | 1604.514 | 1076.408 | 528.106 | 1621.293 | 1642.315 | 1656.499 | 1661.516 |
| 5·混合 | 300 | 1.906 | 1443.253 | 932.184 | 511.069 | 1456.871 | 1577.343 | 1591.089 | 1600.112 |

### 六阶段耗时与排队

单元格为均值 ms / 占端到端均值比例。排队单列，四舍五入可能造成尾差。

| 组别 | 读图 | 底板与透视 | Letterbox 与归一化 | ORT Run | NMS 与规则 | 绘制与输出 | 排队 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 6.890 / 0.75% | 434.360 / 47.32% | 23.047 / 2.51% | 447.856 / 48.79% | 1.807 / 0.20% | 3.916 / 0.43% | — |
| 2-1 | 6.933 / 0.78% | 424.451 / 47.45% | 22.994 / 2.57% | 434.461 / 48.57% | 1.818 / 0.20% | 3.886 / 0.43% | — |
| 2-2 | 6.833 / 0.78% | 426.178 / 48.63% | 6.674 / 0.76% | 432.401 / 49.34% | 0.432 / 0.05% | 3.849 / 0.44% | — |
| 3 | 6.885 / 0.79% | 425.453 / 48.68% | 4.928 / 0.56% | 432.420 / 49.47% | 0.430 / 0.05% | 3.903 / 0.45% | — |
| 4·1自由 | 7.595 / 0.22% | 437.641 / 12.77% | 5.541 / 0.16% | 1136.459 / 33.16% | 0.427 / 0.01% | 3.855 / 0.11% | 1836.007 / 53.57% |
| 4·1绑 | 7.726 / 0.23% | 432.976 / 13.11% | 5.673 / 0.17% | 1094.246 / 33.14% | 0.431 / 0.01% | 3.905 / 0.12% | 1756.897 / 53.21% |
| 4·2自由 | 7.755 / 0.41% | 458.513 / 24.04% | 7.455 / 0.39% | 626.765 / 32.86% | 0.428 / 0.02% | 3.876 / 0.20% | 802.335 / 42.07% |
| 4·2绑 | 7.750 / 0.41% | 457.205 / 24.31% | 6.897 / 0.37% | 618.622 / 32.89% | 0.432 / 0.02% | 3.905 / 0.21% | 786.153 / 41.80% |
| 4·3自由 | 10.034 / 0.61% | 523.059 / 32.05% | 8.031 / 0.49% | 549.859 / 33.69% | 0.469 / 0.03% | 4.191 / 0.26% | 536.339 / 32.86% |
| 4·3绑 | 8.878 / 0.52% | 527.013 / 31.02% | 9.327 / 0.55% | 563.386 / 33.16% | 0.480 / 0.03% | 4.440 / 0.26% | 585.292 / 34.45% |
| 4·4自由 | 14.329 / 0.61% | 718.594 / 30.41% | 10.087 / 0.43% | 785.458 / 33.24% | 0.568 / 0.02% | 4.727 / 0.20% | 829.535 / 35.10% |
| 4·4绑 | 7.816 / 0.30% | 492.473 / 18.77% | 11.411 / 0.43% | 859.654 / 32.76% | 0.628 / 0.02% | 6.195 / 0.24% | 1245.854 / 47.48% |
| 4·Q1 | 9.028 / 0.65% | 559.034 / 40.10% | 7.729 / 0.55% | 566.065 / 40.61% | 0.515 / 0.04% | 4.343 / 0.31% | 247.291 / 17.74% |
| 4·Q2 | 8.255 / 0.46% | 489.831 / 27.37% | 7.331 / 0.41% | 533.038 / 29.79% | 0.447 / 0.03% | 3.937 / 0.22% | 746.510 / 41.72% |
| 5·FP32 | 9.738 / 0.61% | 484.818 / 30.22% | 7.867 / 0.49% | 528.106 / 32.91% | 0.484 / 0.03% | 4.070 / 0.25% | 569.431 / 35.49% |
| 5·混合 | 8.937 / 0.62% | 504.395 / 34.95% | 6.925 / 0.48% | 511.069 / 35.41% | 0.496 / 0.03% | 4.052 / 0.28% | 407.380 / 28.23% |

### 内存与温控

内存取自进程状态，单位 MiB。温度为 °C，状态是 `vcgencmd get_throttled` 原始值。箭头两侧为压测前后快照，历史标志会保留，端点相同不能排除中途触发限制。

| 组别 | VmRSS | VmHWM | 温度 | 降频状态 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 150.930 | 160.910 | 59.4 → 73.5 | 0x0 → 0x0 |
| 2-1 | 151.148 | 160.117 | 49.1 → 68.1 | 0x0 → 0x0 |
| 2-2 | 155.496 | 155.496 | 56.0 → 72.5 | 0x0 → 0x0 |
| 3 | 155.488 | 155.488 | 55.5 → 72.5 | 0x0 → 0x0 |
| 4·1自由 | 150.324 | 163.348 | 54.0 → 63.7 | 0x0 → 0x0 |
| 4·1绑 | 150.234 | 163.094 | 63.7 → 66.2 | 0x0 → 0x0 |
| 4·2自由 | 150.430 | 162.430 | 75.4 → 78.8 | 0x0 → 0x80000 |
| 4·2绑 | 150.352 | 162.430 | 66.7 → 76.9 | 0x0 → 0x0 |
| 4·3自由 | 150.578 | 161.629 | 79.3 → 81.8 | 0x80000 → 0xe0000 |
| 4·3绑 | 150.496 | 161.551 | 81.3 → 82.7 | 0xe0008 → 0xe0008 |
| 4·4自由 | 150.695 | 162.809 | 81.3 → 83.2 | 0xe0000 → 0xe0008 |
| 4·4绑 | 150.609 | 163.613 | 81.8 → 82.7 | 0xe0000 → 0xe0008 |
| 4·Q1 | 150.578 | 161.898 | 81.8 → 81.8 | 0xe0008 → 0xe0000 |
| 4·Q2 | 150.578 | 163.441 | 79.8 → 81.3 | 0xe0000 → 0xe0000 |
| 5·FP32 | 150.586 | 161.754 | 63.3 → 76.9 | 0xe0000 → 0xe0000 |
| 5·混合 | 150.941 | 162.203 | 75.9 → 81.8 | 0xe0000 → 0xe0000 |

## 一键复现

在树莓派上使用包含上述六个提交、完整 `dataset/images` 和 FP32 模型的 Git 工作树。Windows 稀疏工作区或仅复制可执行文件的设备目录可能缺少 Git 对象和图片。请使用完整本地副本。下方脚本按提交解包源码到新目录，不切换分支、不覆盖部署文件。可直接从 [README](README.md#离线复现) 提取执行。脚本按各阶段入口合并编写，已检查提取结果及语法，未在真机上整段重跑。

- 准备 Bash、Git、CMake ≥ 3.19、GCC、pkg-config、OpenCV 开发包、libgpiod 2.x C++、binutils、taskset、vcgencmd、Python 3.13、NumPy 2.2.4。ORT C++ 目录可用 `ORT` 指定，模型可用 `MODEL` 指定。脚本校验两者的 SHA-256。`perf` 缺失时 Step 1 自动记录并使用阶段数据。
- 若复用本次设备的 ASan 运行库，在启动前设置 `export STEP22_ASAN_LIBRARY_PATH="$HOME/step2-2-fused-kyD9fi/asan-bookworm/extracted/usr/lib/aarch64-linux-gnu"`。该库 SHA-256 为 `c444b0c16f2aa35677e744fb0984fd3ab839955c37d7a4076b586f8db9189b3e`。其他环境先用可工作的系统 ASan，不跳过检查。
- Step 5 默认复用本次设备的 `ortpy`。其他设备可设 `QDQ_DEPS` 指向含 `onnx==1.21.0`、`onnxruntime==1.26.0`、`sympy==1.14.0` 及依赖的目录。只复现验收通过的混合模型，失败模型不进入压测。
- 每个阶段失败立即退出。Step 4 会按本次最高吞吐重新选配比，重测不保证选中相同线程数。Step 5 固定 3 线程。保留终端显示的 `Output` 目录，查阅各版本的 `run/baseline.txt`、`run/latency/stage_timing.csv`、Step 4 的 `run/summary.csv` 和 `experiment/` 下两组 `*-timing.log`、`*.csv` 与 `pair.log`。

<!-- replay-start -->
```bash
#!/usr/bin/env bash
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
cd "$repo"
ort=$(realpath -e "${ORT:-$HOME/onnxruntime-linux-aarch64-1.26.0}")
model=$(realpath -e "${MODEL:-$repo/models/lego_yolov8n_manual.onnx}")
work=$(mktemp -d "$HOME/vision-replay-XXXXXX")
echo "Output: $work"
echo "fd2208bbe7d7c5bb9a76a2f0b7e363f81ee19af0aed3810817ab6b2d40047082  $model" | sha256sum -c -
echo "115ecb838e703d390262b8b4d07d5248e6693c67658d4c98c48f94905ab27af4  $ort/lib/libonnxruntime.so" | sha256sum -c -
for rev in 751558a 56744af 5d66700 ac39d5d e1743c5 d600850; do
    mkdir "$work/$rev"
    git archive "$rev" raspberry_pi | tar -x -C "$work/$rev"
done
a=raspberry_pi/benchmarks/acceptance
lab4=$work/e1743c5
cmp_script=$lab4/$a/step4/compare.py
base=$work/751558a/run
bash "$work/751558a/$a/step1/run.sh" "$ort" "$model" "$repo" "$base"
images=$base/inputs
previous=$base/verify_step1
flags=(-DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CXX_FLAGS=-fno-omit-frame-pointer
       -DCMAKE_EXPORT_COMPILE_COMMANDS=ON "-DONNXRUNTIME_ROOT=$ort")
for rev in 56744af 5d66700 ac39d5d; do
    lab=$work/$rev
    src=$lab/raspberry_pi
    out=$lab/run
    mkdir "$out"
    cp -r "$images" "$out/inputs"
    inputs=("$model" "$out/inputs" "$out/inputs/images.txt")
    sha256sum "$model" "$ort/lib/libonnxruntime.so" > "$lab/console.log"
    if [[ $rev == 5d66700 ]]; then
        cmake -S "$lab/$a" -B "$out/asan" -DCMAKE_BUILD_TYPE=Debug \
            "-DONNXRUNTIME_ROOT=$ort" -DCMAKE_EXE_LINKER_FLAGS=-fsanitize=address \
            '-DCMAKE_CXX_FLAGS=-fsanitize=address -g -fno-omit-frame-pointer'
        cmake --build "$out/asan" --target acceptance_verify -j2
        ( if [[ -n ${STEP22_ASAN_LIBRARY_PATH:-} ]]; then
              export LD_LIBRARY_PATH="$STEP22_ASAN_LIBRARY_PATH${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
          fi
          ldd "$out/asan/acceptance_verify" | grep libasan
          ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:abort_on_error=1 LSAN_OPTIONS=exitcode=23 \
              "$out/asan/acceptance_verify" "${inputs[@]}" "$out/verify_asan"
        ) 2>&1 | tee "$out/asan.txt"
        grep -Fx 'PASS images=15' "$out/asan.txt"
    fi
    if [[ $rev == ac39d5d ]]; then
        sha256sum "$src/input_normalization.hpp" >> "$lab/console.log"
        b=$lab/micro
        cmake -S "$src/benchmarks" -B "$b" -DCMAKE_BUILD_TYPE=RelWithDebInfo
        cmake --build "$b" --target bench_preprocess_neon -j2
        obj=$b/CMakeFiles
        for v in scalar auto; do
            objdump -d "$obj/preprocess_$v.dir/preprocess_scalar.cpp.o" > "$b/$v.asm"
        done
        objdump -d "$obj/bench_preprocess_neon.dir/preprocess_neon.cpp.o" > "$b/neon.asm"
        if grep -Eq '(ucvtf|fmul)[[:space:]]+v[0-9]' "$b/scalar.asm"; then exit 1; fi
        grep -Eq '(ucvtf|fmul)[[:space:]]+v[0-9]' "$b/auto.asm"
        for op in ld3 ucvtf fmul; do grep -Eq "$op[[:space:]]+[{]?v" "$b/neon.asm"; done
        "$b/bench_preprocess_neon" "$images/all_correct_001.jpg" | tee "$b/microbench.txt"
        grep -F 'PASS precision and tail checks' "$b/microbench.txt"
    fi
    cmake -S "$src" -B "$out/build-production" "${flags[@]}"
    cmake --build "$out/build-production" --target gpio_test -j2
    cmake -S "$lab/$a" -B "$out/build" "${flags[@]}"
    cmake --build "$out/build" --target step1_benchmark step1_verify -j2
    candidate=$out/verify_candidate
    "$out/build/step1/step1_verify" "${inputs[@]}" "$candidate"
    python3 "$cmp_script" "$base/verify_step1" "$candidate" "${inputs[2]}" \
        "$out/regression_step1_images.csv" | tee "$out/regression_step1.txt"
    if [[ $rev != 56744af ]]; then
        python3 "$cmp_script" "$previous" "$candidate" "${inputs[2]}" "$out/previous.csv"
    fi
    previous=$candidate
    { vcgencmd measure_temp; vcgencmd get_throttled; } | tee "$out/temperature_before.txt"
    "$out/build/step1/step1_benchmark" "${inputs[@]}" "$out/latency" | tee "$out/baseline.txt"
    { vcgencmd measure_temp; vcgencmd get_throttled; } | tee "$out/temperature_after.txt"
done
prior=$work/ac39d5d/run
python3 "$lab4/$a/step4/run_suite.py" "$ort" "$model" "$images" "$prior" "$lab4/run" \
    2>&1 | tee "$lab4/console.log"

s5=$work/d600850/$a/step5
mkdir "$work/experiment"
cd "$work/experiment"
export PYTHONPATH="${QDQ_DEPS:-$HOME/step5-fxzKaS/ortpy}${PYTHONPATH:+:$PYTHONPATH}"
g++ -O2 -std=c++17 -I "$lab4/raspberry_pi" "$s5/calibrate.cpp" -o calibrate $(pkg-config --cflags --libs opencv4)
./calibrate "$repo/dataset/images" calibration > cal.log 2>&1
test "$(find calibration -name '*.f32' | wc -l)" -eq 100
python3 - "$model" <<'PY'
import sys, onnx
m = onnx.version_converter.convert_version(onnx.load(sys.argv[1]), 13)
onnx.checker.check_model(m)
onnx.save(m, 'converted.onnx')
PY
mkdir original converted
(cd original && bash "$s5/regress.sh" "$lab4" "$prior" "$model")
(cd converted && bash "$s5/regress.sh" "$lab4" "$prior" "$work/experiment/converted.onnx")
for i in {0..14}; do
    cmp "original/fp32/i$i/tensor.f32" "converted/fp32/i$i/tensor.f32"
done
python3 -u "$s5/export_qdq.py" converted.onnx calibration p3.onnx | tee export.log
bash "$s5/run_pair.sh" "$lab4" "$prior" "$model" "$PWD/p3.onnx" | tee pair.log
cmp fp32/detections.csv int8/detections.csv
echo "Verified: $work"
```
<!-- replay-end -->

## 历史验收

以下为 2026-10-16 的独立 100 次测试记录。文中的部署路径、已发布提交和配置均为当时状态，不代表本轮 Step 1–5 的发布状态。

2026-10-16完成正式源码配置落地、编译、离线验收和GitHub更新。本次验收范围为固定15张图片的原C++检测链路。

- 正式源码只修改 `raspberry_pi/yolo_detector.hpp` 第31行：取消 `SetIntraOpNumThreads(2)`，使用ORT默认自动线程配置。
- Extended、默认自旋开启、Sequential、CPU EP保持原样；FP32模型、640×640输入、OpenCV参数、31×31与49×49椭圆核、底板定位和业务规则均保留。
- 新增独立离线入口及测量支持文件：`raspberry_pi/benchmarks/acceptance/`；补充性能文档、原始CSV、资源序列和输出一致性结果，保留原README必要内容。
- 设备源码和GitHub源码改动前后的正式 `gpio_test` 目标均编译成功。原C++检测类的独立离线入口运行成功，底板检测、透视校正、YOLO及PositionRules均参与测试。
- 已将验收通过的正式可执行文件部署至 `/home/benben/vision_project/build/gpio_test`，并核对文件SHA256；原可执行文件和原源码快照保留。

设备：Raspberry Pi 4B，4核Cortex-A72，MemTotal 3887804 KiB，Debian 13.4/aarch64，内核6.12.75+rpt-rpi-v8，ORT 1.26.0，OpenCV 4.10.0，GCC 14.2.0。业务程序编译选项为 `-std=gnu++17 -Wall -Wextra`，前后相同。

每个进程只创建一次Session，固定15张图片循环，预热20次，正式总计100次。普通延迟与资源监控分进程采集。

| 指标 | 原显式2线程 | 默认自动线程 | 变化 |
|---|---:|---:|---:|
| ORT Run平均（ms） | 608.09 | 443.75 | 降低27.03% |
| ORT Run P95（ms） | 612.15 | 446.41 | 降低27.07% |
| 离线完整流程平均（ms） | 1080.76 | 917.52 | 降低15.10% |
| 离线完整流程P95（ms） | 1089.00 | 924.92 | 降低15.07% |
| 进程CPU均值（单核100%） | 160.17% | 247.62% | 增加87.44个百分点 |
| RSS均值（MiB） | 154.62 | 153.30 | 减少1.32 |
| PSS均值（MiB） | 146.19 | 144.88 | 减少1.31 |
| 内核峰值RSS（MiB） | 163.86 | 163.77 | 减少0.09 |
| 最高采样温度（℃） | 68.65 | 74.50 | 增加5.84 |

完整流程包含图片读取、底板定位与校正、YOLO预处理/Run/后处理、业务判断与结果绘制。资源均值覆盖独立监控进程的初始化、预检、预热、正式测量及退出，采样请求间隔100ms；不与普通延迟混用。四核监控采样频率均为1.8GHz，降频标志均为 `0x0`。

15张图片的底板Mask、四角点、透视图和最终绘制图一致；检测数量、类别、整数框、中心点、最终业务判断一致。原类与插桩副本共4组对比、源码改动前后共2组对比均通过。原始FP32 Tensor全部满足 `atol=1e-5, rtol=1e-4`，最大绝对差0.00030517578125；检测置信度最大绝对差2.39e-7。普通/监控前后4个进程各120次业务字符串均与原版对应结果一致。

GitHub优化提交：[`96a7f62fe79f1bdd081c6c0739e5101e4c75f257`](https://github.com/b2185203-spec/raspberry-pi-lego-vision-inspection/commit/96a7f62fe79f1bdd081c6c0739e5101e4c75f257)。提交已发布并核对远端文件树；未删除历史提交或原始实验数据。新增发布文件已检查，不含密码、密钥、模型、图片、实验ZIP或编译缓存。

- [性能原理、两轮参数对照与正式复测](raspberry_pi/docs/performance_optimization.md)
- [100次原始延迟、内存/CPU/温度/频率及一致性记录](raspberry_pi/benchmarks/results/20261016_final_acceptance/README.md)
- [离线入口及复现命令](raspberry_pi/benchmarks/acceptance/README.md)
- 设备完整实验及原文件备份：`/home/benben/vision_project/benchmarks/experiments/20261016_165702_final_acceptance`。
