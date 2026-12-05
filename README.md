# 车道线检测模型 C++ 部署

[![CI](https://github.com/ImJRong/lane_deploy/actions/workflows/ci.yml/badge.svg)](https://github.com/ImJRong/lane_deploy/actions/workflows/ci.yml)
![C++17](https://img.shields.io/badge/C%2B%2B-17-blue)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.31.0-005CED)
![OpenVINO](https://img.shields.io/badge/OpenVINO-2026.4.1-0B6EFD)
![License](https://img.shields.io/badge/license-MIT-green)

*C++17 lane detection for ONNX Runtime and OpenVINO, benchmarked on CPU and iGPU in FP32 and INT8.*

自训练 YOLOv8n 车道线检测模型（单类 lane，输入 640×640）的 C++ 推理工程。同一套前后处理分别对接 ONNX Runtime 与 OpenVINO，用于对比推理引擎、计算设备、数值精度三个变量对吞吐的影响。

运行平台为 WSL2 Ubuntu（x86_64），不包含 RK3588 板端实现。

![检测结果](output/lane_result_ort.jpg)

## 性能

测试条件：Intel i5-12500H（Iris Xe 核显），输入 640×640，conf=0.25，iou=0.5，20 秒视频共 599 帧，跳过前 30 帧预热，统计后 500 帧均值。单帧耗时为预处理、推理、后处理三段之和，不含解码与显示。

| 引擎 | 设备 | 精度 | 单帧耗时 | 帧率 | NMS 后框数 |
|---|---|---|---|---|---|
| ONNX Runtime | CPU | FP32 | 39.42 ms | 25.37 FPS | 7.77 |
| ONNX Runtime | CPU | INT8 | 60.42 ms | 16.55 FPS | 7.13 |
| OpenVINO | CPU | FP32 | 41.44 ms | 24.13 FPS | 7.77 |
| OpenVINO | CPU | INT8 | 27.37 ms | 36.54 FPS | 7.21 |
| OpenVINO | 核显 | FP32 | 14.37 ms | 69.6 FPS | 7.77 |
| OpenVINO | 核显 | INT8 | 18.66 ms | 53.6 FPS | 7.21 |

- 核显仅测 OpenVINO：ONNX Runtime 在 WSL 下无 Intel GPU provider。
- 核显两行的耗时由帧率折算，取三次独立运行的稳定值。

结论：

1. 设备是影响吞吐的首要变量。精度同为 FP32 时，CPU 24.13 FPS 提升至核显 69.6 FPS，2.9 倍，模型与代码不变。
2. INT8 量化的效果随引擎与设备变化，无统一收益：ONNX Runtime + CPU 25.37 → 16.55 FPS（−35%），OpenVINO + CPU 24.13 → 36.54 FPS（+51%），OpenVINO + 核显 69.6 → 53.6 FPS（−23%）。
3. 引擎差异在精度与结果层面可忽略：FP32 下两者 NMS 后框数一致（7.77），速度差 5%；量化后为 7.13 与 7.21，约 8% 的召回下降由量化引入。
4. 读帧线程化的收益有限：端到端 31.14 → 31.83 FPS（+2.2%），不作为优化方向。

## 环境要求

| 组件 | 版本 | 说明 |
|---|---|---|
| OpenCV | 4.10.0 | 图像读写、预处理、可视化 |
| ONNX Runtime | 1.31.0 | 系统包或 linux-x64 预编译包 |
| OpenVINO | 2026.4.1 | Runtime 与 ONNX Frontend，`pip install openvino` |
| CMake | ≥ 3.16 | 构建 |
| 编译器 | 支持 C++17 | GCC / Clang |

## 构建

```bash
git clone https://github.com/ImJRong/lane_deploy.git
cd lane_deploy

sudo apt install libopencv-dev libonnxruntime-dev
pip install openvino

cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

依赖默认按系统安装位置与 pip 包查找。ONNX Runtime 使用解压包、或 OpenVINO 装在别处时，用 `-DORT_ROOT=<解压目录>`、`-DOpenVINO_DIR=<openvino/cmake>` 覆盖；路径无效时配置阶段终止并给出取值方法。

产物输出到 `build/bin/`，源码目录不产生中间文件。

## 运行

| 可执行文件 | 引擎 | 用途 |
|---|---|---|
| `lane_ort` | ONNX Runtime | 单图检测，结果写入 `output/` |
| `lane_ov` | OpenVINO | 单图检测，结果写入 `output/` |
| `lane_fps_ort` | ONNX Runtime | 视频帧率统计 |
| `lane_fps_ov` | OpenVINO | 视频帧率统计 |
| `lane_fps_mt_ov` | OpenVINO | 视频帧率统计，读帧独立线程 |
| `lane_bench_ov` | OpenVINO | 单图循环 500 轮基准 |
| `lane_prof_ov` | OpenVINO | 逐层耗时剖析 |

```bash
./build/bin/lane_ort
./build/bin/lane_fps_ov
```

程序按当前工作目录解析 `config.json`、模型与数据的相对路径，需在仓库根目录执行。视频窗口按 Q 或 Esc 退出。后三个目标为调试工具，不参与结论数据。

## 配置

运行参数集中在 `config.json`，修改后无需重新编译。

| 字段 | 类型 | 说明 |
|---|---|---|
| `model_ort` / `model_ov` | string | 两引擎各自的模型路径 |
| `device` | string | 推理设备，`CPU` 或 `GPU` |
| `image` / `video` | string | 单图与视频输入 |
| `input_width` / `input_height` | int | 模型输入尺寸，须与导出时一致 |
| `conf_thres` | float | 分数阈值 |
| `iou_thres` | float | NMS 去重阈值 |
| `skip_frames` | int | 视频开头跳过的预热帧数 |
| `count_frames` | int | 参与统计的帧数 |
| `class_names` | array | 类别名，长度即类别数 |

模型路径分列两个字段：ONNX Runtime 无法读取 OpenVINO 的 `.xml`。

## 目录结构

```
lane_deploy/
├── CMakeLists.txt          # 构建配置
├── config.json             # 运行参数
├── src/
│   ├── lane_ort.cpp        # 单图检测，ONNX Runtime
│   ├── lane_ov.cpp         # 单图检测，OpenVINO
│   ├── lane_fps_ort.cpp    # 视频帧率，ONNX Runtime
│   ├── lane_fps_ov.cpp     # 视频帧率，OpenVINO
│   ├── lane_fps_mt_ov.cpp  # 视频帧率，读帧独立线程
│   ├── lane_bench_ov.cpp   # 单图循环基准
│   ├── lane_prof_ov.cpp    # 逐层耗时剖析
│   ├── config.hpp          # 配置读取与 Config 结构体
│   ├── json.hpp            # 单文件 JSON 库
│   └── stb_image*.h        # 单文件图像编解码
├── models/                 # FP32 / INT8 模型
├── data/                   # 测试图与测试视频
├── output/                 # 检测结果图
└── tools/
    └── quant_for_ov.py     # NNCF 训练后量化，ONNX → OpenVINO INT8
```

## 模型

yolov8n，单类，迁移学习 50 轮。训练集为 Cityscapes 之外自采的 94 张车道线图像。导出 ONNX 时 `imgsz` 与训练一致，为 640。

INT8 模型由 `tools/quant_for_ov.py` 调用 NNCF 对 ONNX 做训练后量化生成。

## 已知限制

- 核显上 INT8 慢于 FP32，原因未定位，仅保留可复现的总耗时差。
- 训练后量化造成约 8% 的召回下降（NMS 后框数 7.77 → 7.13 / 7.21）。
- 预处理为直接 resize 而非 letterbox，框坐标按缩放比例回算；输入宽高比与 1:1 差异较大时精度下降。
- 测试视频 39.7 MB，占仓库体积一半以上，克隆成本偏高。

### 核显 INT8 排查记录

- `get_profiling_info()` 取逐层耗时，仅能定位算子执行层差异，GPU 侧开销无法拆分。
- 分段计时不可复现：同一行 `blobFromImage` 在不同运行中测得 1.9–4.8 ms，数据不能用于归因。
- OpenVINO `queue_throttle` 属性对预处理耗时无影响。
- 计时器由 `high_resolution_clock` 改为 `steady_clock`，结果不变。

## 许可

[MIT](LICENSE)
