# RallyIQ 部署加速调研（第 3 轮）：Apple Silicon 与 CPU/GPU 服务器上的快速、许可干净的推理

> 注：原始调研稿。许可证和数字已另行逐条核查，更正见 `../2026-11-28-web-research-round3.md` 第六节和 `verification.json`；不一致时以核查为准。


> 调研日期：2026-11-28。范围：CoreML / ONNX Runtime CoreML EP / MLX / MPS 上的 TrackNet 类热图网络、RTMO/RTMPose 和梯度提升树；INT8/FP16 量化对关键点和小目标精度的影响；体育分析系统用来快速处理一小时 1080p60 比赛的跳帧和 ROI 策略。
> 前几轮已覆盖的模型和数据集不再重复（TrackNet 系列只作为被部署对象出现）。
>
> **许可证核验方式**：每个条目都写明了依据（仓库 LICENSE 文件、wheel 包里附带的 LICENSE，或 PyPI 元数据）。没有 LICENSE 文件的仓库一律按"保留所有权利"处理，只借用其方法。
> **数字来源**：所有数字都摘自原文，并注明硬件和数据集；标"估算"的是本文自己的推算。
> **本轮受限**：WebFetch 配额中途用完；docs.nvidia.com、pytorch.org、pmc.ncbi 和 onnxruntime.ai 用 curl 也打不开。因此 NVDEC 在 L4 上的官方吞吐、ORT CoreML EP 的 FP16 行为、羽毛球有效比赛时间占比都没能核实，文中已标注。

---

## 0. 结论速览

1. **先修"重复解码"，这是最便宜的提速。** RallyIQ 现在用 `cv2.VideoCapture` 把同一段视频至少完整解码两遍：羽毛球检测（`perception/shuttle/detector.py`，另有一次背景中值采样）一遍，姿态检测（`perception/players/runner.py`）一遍。`players_stride` 只是少做推理，`grab()` 照样解码每一帧。一小时 1080p60 有 216,000 帧。按 torchcodec 公开基准里单路 CPU 解码约 123–155 fps 推算，每解码一遍约 23–29 分钟（估算）。改成只解码一次、同时分发给两个阶段，再用 VideoToolbox（Mac）或 NVDEC（服务器）硬件解码。
2. **在 Mac 上，FP16 是用上神经网络引擎（ANE）的前提。** Ultralytics 在 M4 上的实测显示：FP32 的 Core ML 模型即使设成 `CPU_AND_NE` 也和纯 CPU 一样慢（13.6 vs 13.7 ms）；FP16 降到 1.8 ms，而 COCO mAP 不变（40.9）。TrackNet 是纯卷积加上采样的 U-Net，可以用 coremltools 转成固定形状的 FP16 mlpackage 放到 ANE 上跑，把 GPU 腾给 RTMO，两个阶段就能真正并行。
3. **RTMO 的 CoreML EP 路径还有提升空间。** RallyIQ 自己的记录（`pose.py`，2026-11-06）显示，NeuralNetwork 格式只接管了 RTMO 656 个节点中的 195 个，速度和 CPU 一样；现在改成了 MLProgram，但图仍是 FP32 的动态形状。建议把动态长度的后处理切到 numpy，再固定输入形状、转成 FP16，然后用 `ProfileComputePlan` 确认算子是否落在 ANE 上。
4. **姿态不必每帧都跑。** RTMPose 官方的流水线测速本身就是"每 5 帧检测一次"，rtmlib 示例用的是 `det_frequency=10`。DeciWatch 只采样不到 10% 的帧，再恢复其余帧，在 Sub-JHMDB 上 PCK@0.1 不降反升（81.61% → 94.05%）。对 RallyIQ 的建议：回合外不跑，回合内稀疏跑，击球时刻 ±0.25 s 内逐帧跑。
5. **量化：全面用 FP16，羽毛球热图不要做 INT8 激活量化。** 证据如下。XS-VID 小目标数据集上，PTQ INT8 让极小目标 AP 从 0.034 降到 0.022（相对下降 35%），ID 切换从 1194 次增至 1556 次。COCO 上 TensorRT INT8 比 FP32 低 3–7 个点 mAP。YOLO11n-pose 做 INT8 PTQ 后，姿态 mAP 从 50.0 降到 43.9。反过来，FP16 和只量化权重的 W8A16 调色板压缩只损失 0.1–0.2 mAP。
6. **MLX 不适合 TrackNet。** mlx-benchmark 在 M3–M6 上测得 Conv2d 比 PyTorch MPS 慢 19–60%。梯度提升树也不需要优化：RallyIQ 的 numpy JSON 求值器每小时视频只处理几千个候选点。

---

## 1. 一小时 1080p60 比赛的算力账（估算，需实测替换）

| 环节 | 帧数/调用次数 | 参考单价（出处） | 现状耗时（估算） | 优化后（估算） |
|---|---|---|---|---|
| 解码 | 216,000 帧/遍 × ≥2 遍 | 单路 CPU 解码 1080p60 H.264 约 123–155 fps，CUDA 约 194–326 fps（torchcodec 基准，22 核 x86 + NVIDIA PG509-210，只测了"前 100 帧"） | ≥ 46–58 分钟（不并行时） | 解码 1 遍 + 硬件解码 + 按关键帧分段并行：预计 ≤ 1/3 |
| 姿态（RTMO） | 216,000 帧（stride=1） | RTMO-s 在 V100 上用 ORT 约 8.9 ms/帧（mmpose）。Mac 上没有 RTMO 实测；同为 nano 级单阶段姿态模型的 YOLO26n-pose 在 M4 上用 Core ML，CPU 14.6 ms，`CPU_AND_NE` 6.2 ms（Ultralytics） | V100 级 GPU 约 32 分钟；Mac CPU 预计更久 | 回合门控 + 稀疏调度后只剩约 25% 的帧，再上 ANE：预计 < 10 分钟 |
| 羽毛球（TrackNetV3 类） | seq_len=8 时约 27,000 次前向/小时 | 本轮没有找到 M 系列上 TrackNet 的公开测速，需用 tracknet-coreml 的 `tracknet-bench` 自测 | 未知 | FP16 + ANE，与姿态并行 |
| GBT 击球评分/击球类型 | 约 10³–10⁴ 行 | lleaves 基准：NYC-taxi 上 100 行一批，LightGBM 441 µs，ORT 191 µs（i7-4770） | 可忽略 | 不需要优化 |

估算方法：帧数 × 单价，假设串行，不计流水线重叠。表中只是数量级，目的是说明"解码 + 姿态"远大于"羽毛球 + GBT"。第 6 节给出了实测计划。

---

## 2. Top 5（按对 RallyIQ 的收益/成本排序）

| 排名 | 条目 | 许可证 | 一句话理由 |
|---|---|---|---|
| 1 | coremltools：FP16 ML Program 跑在 ANE 上（TrackNet + RTMO） | BSD-3-Clause | M4 实测 FP16 + ANE 比 FP32 快 7.6 倍，mAP 不变；可让 shuttle 和 pose 分别占用 ANE 和 GPU 并行 |
| 2 | 回合门控 + 稀疏姿态调度（DeciWatch 方法） | Apache-2.0 | 姿态帧数可以减到四分之一左右；DeciWatch 只用 10% 的帧，PCK 反而更高 |
| 3 | 只解码一次 + 硬件解码（PyAV VideoToolbox / torchcodec / PyNvVideoCodec） | BSD-3-Clause / BSD-3-Clause / MIT（各自捆绑的 FFmpeg 部分为 LGPL） | 现状至少重复解码 2 遍，每遍约 20+ 分钟（估算） |
| 4 | rtmlib / RTMPose 的"隔 N 帧检测 + 人框裁剪"ROI 策略 | Apache-2.0 | 远端球员 crop 后像素更多；RTMPose-m 在 i7 上用 ORT 11 ms，在 RTX 3090 上用 TRT-FP16 1.18 ms |
| 5 | INT8 对小目标/关键点影响的证据（XS-VID 论文 + QRID） | 论文；QRID 代码 MIT | 明确划线：FP16 可以放心用，羽毛球热图做 INT8 激活量化风险高 |

备选第 6–8：tracknet-coreml 转换器（MIT）、ORT CoreML EP 参数调优（MIT）、服务器端 ORT CUDA EP / TensorRT（MIT / NVIDIA 专有 SLA）。

---

## 3. 条目详情

### 3.1 coremltools：FP16 ML Program + Apple 神经网络引擎（ANE） ★Top 1

- **链接**：https://github.com/apple/coremltools ；精度文档 https://apple.github.io/coremltools/docs-guides/source/typed-execution.html ；量化性能 https://apple.github.io/coremltools/docs-guides/source/opt-quantization-perf.html
- **许可证**：BSD-3-Clause（读了仓库 `LICENSE.txt`："Copyright © 2020-2023, Apple Inc. … Redistribution and use … permitted"）。PyPI 上的 coremltools 9.0 标注为 BSD。
- **报告数字**：
  - 官方文档（typed-execution）：ML Program 的类型是强制的，runtime 不会降低精度。FP32 类型的程序"只会以 float 32 执行"，转换器默认输出 FP16。可以用 `compute_precision=ct.transform.FP16ComputePrecision(op_selector=…)` 让个别层保留 FP32。
  - Ultralytics 在 Apple M4 上用 coremltools 9.0、macOS 27.2 实测 YOLO26n 检测（COCO val2017，batch=1，20 次中位数）：
    | 精度 | CPU_ONLY | CPU_AND_NE | ALL | CPU_AND_GPU |
    |---|---|---|---|---|
    | FP32 | 13.7 ms | 13.6 ms | 8.3 ms | 8.0 ms |
    | FP16 | 9.6 ms | **1.8 ms** | 2.0 ms | 7.7 ms |
    | INT8（W8A16 调色板） | 9.4 ms | 1.8 ms | 1.8 ms | 8.1 ms |
    mAP50-95 依次为 PyTorch 40.9、FP32 40.9、FP16 40.9、INT8 40.8。YOLO26x 用 `YOLO()` 测：FP32 334.2 ms，FP16 28.6 ms，INT8 24.3 ms。
  - coremltools 文档中 ResNet50 的 W8A8（128 张校准图）结果：top-1 从 76.13% 到 76.1%，延迟从 1.63 ms 降到 1.07 ms（iPhone 15 Pro / A17 Pro）。文档说明 int8-int8 计算加速只在较新的芯片（A17 Pro、M4）的 ANE 上生效。只量化权重的 8 bit 加速比只有 0.92–1.11 倍。
- **接入 RallyIQ**：把 `perception/shuttle` 的 TrackNet（288×512 输入，seq_len 帧加背景通道）导出为固定 batch 的 FP16 mlpackage，Mac 上用 `CPU_AND_NE` 运行，PyTorch MPS 保留为回退。验收标准：在 512×288 网格上，每帧热图峰值与 FP32 PyTorch 的距离 < 1 px，可见性判定一致。这样 ANE 跑羽毛球、GPU 跑 RTMO，`stage.py` 里"两个最重的阶段并行"才不会互相争抢 GPU。

### 3.2 tracknet-coreml（TrackNetV3 → Core ML 转换器，可直接参考）

- **链接**：https://github.com/gericapo98/tracknet-coreml （上游 https://github.com/qaz812345/TrackNetV3 ）
- **许可证**：MIT（读了 LICENSE："Copyright (c) 2026 zero"）。上游 TrackNetV3 也是 MIT（读了 master 分支的 LICENSE，授权文字明确写了包括 "pretrained model checkpoints"）。
- **报告数字**：README 里没有公布测速数字。从代码看：`convert.py` 用 `compute_precision=FLOAT16`、`ComputeUnit.CPU_AND_NE`、`minimum_deployment_target=iOS16` 和固定输入形状导出；转换后会做一致性检查（最大和平均绝对误差，以及逐帧 argmax 是否相同）。`bench.py` 能测 CPU/MPS 在 FP32/FP16 下的吞吐。仓库 2026-08 创建，0 星，属于未经验证的模板。
- **接入 RallyIQ**：直接借用它的转换和一致性检查脚本，换成 RallyIQ 自己的 checkpoint。InpaintNet 也可以用同样方式转换。`tracknet-bench` 可以作为第 6 节基准的起点。

### 3.3 ONNX Runtime CoreML Execution Provider：RTMO 路径调优

- **链接**：https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html
- **许可证**：MIT（从 onnxruntime 1.32.0 macOS arm64 wheel 中的 `onnxruntime/LICENSE` 读到："MIT License, Copyright (c) Microsoft Corporation"）。
- **报告数字**：
  - 官方文档中的选项和默认值：`ModelFormat` 默认是 NeuralNetwork，MLProgram 需要 macOS 12+；`MLComputeUnits` 默认 ALL；`RequireStaticInputShapes` 默认 0；`SpecializationStrategy` 可选 Default 或 FastPrediction；`ProfileComputePlan=1` 会记录每个算子被派发到哪个硬件以及预估耗时；`AllowLowPrecisionAccumulationOnGPU=1` 改用 FP16 累加；`ModelCacheDirectory` 不会检测模型是否变化，换模型后要自己清缓存。文档明确说动态形状输入"performance may be negatively impacted"。
  - RallyIQ 内部记录（`rallyiq/perception/players/pose.py` 的注释，2026-11-06）：NeuralNetwork 格式只接管了 RTMO 656 个节点中的 195 个，速度和 CPU 相同；RTMO 的候选人数张量是动态长度，空帧时长度为 0，CoreML 会拒绝执行，于是退回 CPU。
  - 参照数据（Ultralytics，M4 Mac mini，macOS 27.0）：同为单阶段姿态模型的 YOLO26n-pose FP16 Core ML，总耗时 CPU_ONLY 15.5 ms，CPU_AND_NE 7.0 ms。iPhone 17 Pro 上的 INT8 版本为 11.9 → 5.4 ms。
- **接入 RallyIQ**：
  ① 先开 `ProfileComputePlan=1` 跑一次，看哪些算子落在 CPU 上；
  ② 导出 RTMO ONNX 时截在 head 输出处，NMS 和按框解码挪到 numpy，让剩下的图完全静态（640×640、batch 固定）；同时设 `RequireStaticInputShapes=1` 和 `SpecializationStrategy=FastPrediction`，这样 `CpuFallbackSession` 处理空帧的分支也能去掉；
  ③ 用 onnxconverter-common（MIT）把图转成 FP16 后再测。ORT 文档没有写 CoreML EP 是否会把 FP16 图派给 ANE，本轮未能核实；如果派不过去，就改走 3.1 的 coremltools 直接转换。

### 3.4 只解码一次 + 硬件解码（PyAV / torchcodec / PyNvVideoCodec） ★Top 3

- **链接**：PyAV https://github.com/PyAV-Org/PyAV ；torchcodec https://github.com/meta-pytorch/torchcodec ；PyNvVideoCodec https://pypi.org/project/PyNvVideoCodec/ ；FFmpeg 许可说明 https://github.com/FFmpeg/FFmpeg/blob/master/LICENSE.md
- **许可证**：
  - PyAV：BSD-3-Clause（读了 `LICENSE.txt`；PyPI 的 license_expression 也是 BSD-3-Clause）。wheel 自带 FFmpeg，其许可要另外看。
  - FFmpeg：LGPL-2.1+；用 `--enable-gpl` 编译时整体变为 GPL-2+（读了 `LICENSE.md`）。
  - torchcodec：BSD-3-Clause（读了 LICENSE，"Copyright 2024 Meta"）；README 提醒 CUDA 版本另受 NVIDIA CUDA EULA 约束。
  - PyNvVideoCodec 2.2.4：MIT（读了 wheel 里的 `licenses/LICENSE.txt`）；`NOTICES.txt` 写明其中包含 LGPL-3.0 的 FFmpeg 部分。
- **报告数字**：torchcodec 仓库的 `benchmarks/decoders/benchmark_readme_data.json`，测试机为 22 核 x86 加 NVIDIA PG509-210：
  - 1080p60 H.264（mandelbrot 测试片，GOP 600）顺序解码"前 100 帧"：CPU 123.5–154.6 fps；CPU 近似 seek 模式 158–427 fps；CUDA 194–326 fps。
  - 960×540 30 fps：CPU 617.7 fps。片源和编码参数都与上面不同，只能说明分辨率对解码速度影响很大（量级参考）。
  - 随机访问很贵：在 120 秒的 1080p60 视频里随机解码 10 帧，CPU 只有 1.8 fps，因为每次 seek 都要从关键帧重新解码。RallyIQ 代码里也记录了"1080p 每次 seek 约 100 ms"。
  - PyAV 文档的硬件解码写法：`av.open(path, hwaccel=HWAccel(device_type="videotoolbox"))`。
- **接入 RallyIQ**：新增一个 `decode` 阶段，用单个解码进程（Mac 上用 VideoToolbox，服务器上用 NVDEC）。每帧同时产出两份张量：TrackNet 用的 512×288（INTER_AREA 缩放），RTMO 用的 640 letterbox；可选再产出一份远端半场的高分辨率 crop。通过有界队列分发给 shuttle 和 pose 两个消费者。服务器上按关键帧把视频切成 N 段并行解码。iPhone 默认录 HEVC，软件解码 HEVC 比 H.264 慢，硬件解码的收益会更大（推测，需实测）。注意：只解码不编码时，LGPL 版 FFmpeg 就够用；如果要用 libx264 输出叠加视频，需要 GPL 版本，许可后果不同。

### 3.5 回合门控 + 稀疏姿态：DeciWatch ★Top 2

- **链接**：https://github.com/cure-lab/DeciWatch ；论文 https://arxiv.org/abs/2203.08713 （ECCV 2022）
- **许可证**：Apache-2.0（读了 LICENSE："Copyright 2022 DeciWatch Authors"）。预训练权重基于 Sub-JHMDB、3DPW 等学术数据集，商用前要看各数据集条款；建议只用代码和方法。
- **报告数字**：README 的说法是"均匀采样不到 10% 的帧做精细估计，用 Transformer 去噪，再恢复其余帧"，实现 10 倍效率且精度不降。Sub-JHMDB（SimplePose 骨干，采样率 10%）上，输入→输出：PCK@0.05 从 57.30% 到 79.44%，PCK@0.1 从 81.61% 到 94.05%，PCK@0.2 从 93.94% 到 98.75%。
- **接入 RallyIQ**：
  ① 用 RallyIQ 自己已有的回合分段（`match.rally_time_pct`）跳过回合之间的时间（捡球、走位）；
  ② 回合内用 RTMO 每 6 帧跑一次（60 fps 视频下即 10 fps）；
  ③ 击球候选时刻 ±0.25 s 内逐帧跑，保证 stroke 模型需要的挥拍特征；
  ④ 其余帧用 DeciWatch 式的恢复网络补全，训练数据就用 RallyIQ 自己逐帧跑出的 RTMO 结果做自蒸馏，不需要第三方数据。
  风险：羽毛球挥拍时手腕和小臂动作很快，10 fps 采样会丢失峰值，所以第 ③ 步不能省；上线前要用 stroke 模型的特征误差做验收。

### 3.6 rtmlib / RTMPose：隔帧检测 + 人框裁剪 ROI ★Top 4

- **链接**：https://github.com/Tau-J/rtmlib ；RTMPose https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose ；RTMO https://github.com/open-mmlab/mmpose/tree/main/projects/rtmo
- **许可证**：rtmlib 是 Apache-2.0（读了 LICENSE；PyPI 0.0.16 同样标注）；mmpose 是 Apache-2.0（读了 LICENSE）。注意：RTMO 和 RTMPose 的 body7 权重训练时用了 AI Challenger、Halpe、CrowdPose 等多个数据集，权重是否能商用要逐个核查数据集条款。mmpose 也提供只用 COCO 训练的 checkpoint。
- **报告数字**（mmpose 官方 README）：
  - RTMPose 单模型（256×192）：RTMPose-m 的 COCO AP 为 75.8；ORT 在 i7-11700 上 11.06 ms；TRT-FP16 在 GTX 1660Ti 上 2.29 ms，在 RTX 3090 上 1.18 ms；ncnn-FP16 在骁龙 865 上 26.44 ms。RTMPose-t：AP 68.5，ORT 3.20 ms。
  - 整条流水线（RTMDet-nano 加 RTMPose-m，按"每 5 帧检测一次"测得）：ORT 26.6 ms（i7-11700），TRT-FP16 4.3 ms（1660Ti），Pipeline AP 73.2。
  - RTMO（640×640，ORT，V100）：-s、-m、-l 分别为 8.9、12.4、19.1 ms，COCO AP 分别为 0.677、0.709、0.724。README 说明 RTMO 在 4 人以上时比 RTMPose 快。羽毛球单打 2 人、双打 4 人，正好落在两者的分界附近。
  - rtmlib 的 `PoseTracker(det_frequency=10)` 每 10 帧检测一次，中间帧用上一帧的姿态生成人框。设备设为 `mps` 时，内部映射到 ORT 的 `CoreMLExecutionProvider`。
- **接入 RallyIQ**：球员轨迹锁定之后，改用"RTMO 每 N 帧做一次全图检测（或者轨迹丢失时立即补测），其余帧对 2–4 个人框各做一次 RTMPose-m 的 256×192 crop"。好处有两点。一是远端球员在 640 letterbox 里只有几十个像素，按人框 crop 后分辨率明显更高，可以替代现在 `tile_far_half` 的第二遍全图推理。二是 crop 推理量可控：RTMPose-m 在 256×192 下为 1.93 GFLOPs（mmpose README），4 人共约 7.7 GFLOPs，并且 RTMPose 天然支持 batch。是否真的比 RTMO 全图更快、更准，要在 RallyIQ 的评估片段上测。

### 3.7 TTNet 的"全局低分辨率 → 局部高分辨率"两级球检测（只借方法）

- **链接**：论文 https://arxiv.org/abs/2004.09927 ；第三方实现 https://github.com/maudzung/TTNet-Real-time-Analysis-System-for-Table-Tennis-Pytorch
- **许可证**：实现仓库没有 LICENSE（GitHub 的 license 字段为 null，LICENSE 和 LICENSE.md 均返回 404），按保留所有权利处理，只能参照论文自己实现。
- **报告数字**：论文摘要称，在单块消费级 GPU 上每个输入张量推理不到 6 ms，在 OpenTTGames（120 fps 全高清乒乓球视频）上球定位 RMSE 2 px，准确率 97.5%。第三方实现的 README 称在 GTX1080Ti 上超过 130 FPS，1920×1080 下 RMSE 小于 4 px。功能列表里有"global stage"和"local stage (refinement)"两级。
- **接入 RallyIQ**：TrackNet 的 512×288 输入相当于"全局级"。只在置信度低、或靠近远端底线的候选点周围，从 1080p 原帧裁一块（比如 256×144）做局部精修。这一步主要提升远端 1–3 px 小球的召回率和定位精度，额外计算只发生在少量帧上。

### 3.8 证据：INT8 对小目标检测和跟踪的影响（XS-VID 论文 + QRID） ★Top 5

- **链接**：Leiden LIACS 论文 https://theses.liacs.nl/pdf/2025-2026-JohannsenL.pdf ；QRID 论文 https://arxiv.org/abs/2508.19600 ，代码 https://github.com/AllanK24/QRID
- **许可证**：学位论文本身只引用数字，没有代码许可问题；QRID 代码是 MIT（读了 master 分支的 LICENSE："Copyright (c) 2025 Allan Kazakov, Toghrul Karimov"）。
- **报告数字**：
  - XS-VID（航拍视频，目标平均 10.6×10.6 px，规模和远端羽毛球相当）上的 YOLOv11n：FP32 的 AP、AP50、APeS（极小目标 AP）分别为 0.181、0.306、0.034；ORT PTQ INT8（MinMax，500 帧校准）为 0.162、0.288、**0.022**。ByteTrack 跟踪：MOTA 0.247 → 0.235，IDF1 0.404 → 0.376，ID 切换 1194 → 1556。QAT 反而更差（AP 0.106），作者指出原因之一是训练设置不对等。
  - QRID（COCO 上 YOLO n 到 x 各尺寸）：TensorRT 静态 INT8 比 FP32 快 1.5–3.3 倍，mAP50-95 低 3–7%。用退化图像做校准并不能稳定提升鲁棒性。
- **接入 RallyIQ**：羽毛球热图网络只用 FP16，不做 INT8 激活量化。如果服务器为了吞吐要试 INT8，验收指标要用"远端小球召回率 + 峰值像素误差 + 轨迹断裂次数"，不能只看平均 AP。

### 3.9 证据：INT8/FP16 对关键点精度的影响

- **链接**：ESP-DL YOLO11n-pose 部署教程 https://docs.espressif.com/projects/esp-dl/en/latest/tutorials/how_to_deploy_yolo11n-pose.html （仓库 https://github.com/espressif/esp-dl ）；NVIDIA TAO BodyPoseNet 博客 https://developer.nvidia.com/blog/training-optimizing-2d-pose-estimation-model-with-tlt-part-2
- **许可证**：ESP-DL 是 MIT（读了 LICENSE，"Copyright (c) 2021 Espressif Systems"）；NVIDIA 博客只引用数字。
- **报告数字**：
  - ESP-DL（ESP32-P4，COCO）：YOLO11n-pose 的姿态 mAP50-95，浮点 50.0%，INT8 PTQ 43.9%，INT8 QAT 44.9%。这是微控制器上的逐张量量化，属于最坏情况。
  - NVIDIA TAO：INT8 模型精度"与原模型相差 2–3% AP 以内"，FP16 和 FP32"没有或只有极小下降"。INT8 在 RTX 2080 上 224×320 到 320×448 输入耗时 1.33–1.80 ms。
  - 对照：Core ML 的 FP16 和 W8A16 在 COCO 检测上分别只降 ≤0.1 和 ≤0.2 mAP（Ultralytics M4，见 3.1）。
- **接入 RallyIQ**：RTMO 和 RTMPose 用 FP16。只有在 M4 及以后的 ANE 上（int8-int8 有吞吐收益），才考虑对 RTMO 的 backbone 做 W8A8，而且 head 保持 FP16。验收时对比 FP32 CPU 参考结果的 PCK@0.05（用球员框高度归一化），以及 stroke 模型输入特征的漂移。

### 3.10 服务器：ONNX Runtime CUDA EP / TensorRT（以及 Intel 服务器上的 OpenVINO）

- **链接**：onnxruntime-gpu https://pypi.org/project/onnxruntime-gpu/ ；TensorRT OSS https://github.com/NVIDIA/TensorRT ；OpenVINO https://github.com/openvinotoolkit/openvino ；NNCF https://github.com/openvinotoolkit/nncf
- **许可证**：
  - onnxruntime-gpu：MIT（PyPI 分类，和 3.3 的 wheel 同源）。
  - TensorRT：GitHub 上的开源组件（插件、ONNX parser）是 Apache-2.0；核心库 libnvinfer 是专有的（读了 PyPI tensorrt 11.5.0.63 sdist 里的 `LICENSE.txt`，即 NVIDIA Software License Agreement）。条款要点：非独占、不可转让；Supplement 12.1 允许随应用分发 libnvinfer 和 libnvinfer_plugin；许可期限首期一年、自动续期，NVIDIA 可提前 90 天通知终止续期；音视频编解码相关的第三方授权由用户自行负责。
  - OpenVINO、NNCF：Apache-2.0（读了 LICENSE）。
- **报告数字**：RTMPose-m 在 TRT-FP16 下，GTX 1660Ti 2.29 ms，RTX 3090 1.18 ms，Jetson Orin NX 3.35 ms；ORT CPU（i7-11700）11.06 ms（mmpose benchmark README）。RTMO-s/m/l 在 V100 上用 ORT 分别为 8.9、12.4、19.1 ms。OpenVINO 和 NNCF 下 RTMO 的数字本轮没有找到。
- **接入 RallyIQ**：线上 GPU worker（`docs/deploy.md` 估算用 L4）先用 ORT CUDA EP 加 FP16 ONNX。因为是离线批处理，可以给 RTMO 加 batch 维（8–16 帧一批）。TensorRT EP 作为第二步再上：要开引擎缓存，并在镜像里遵守 SLA。纯 CPU 的 Intel 服务器可以用 rtmlib 的 openvino 后端。

### 3.11 MLX / PyTorch MPS（结论：TrackNet 不要迁移到 MLX）

- **链接**：MLX https://github.com/ml-explore/mlx ；mlx-benchmark https://github.com/TristanBilot/mlx-benchmark
- **许可证**：MLX 是 MIT（读了 LICENSE，"Copyright © 2023 Apple Inc."）；mlx-benchmark 是 MIT（读了 LICENSE）。PyTorch MPS 跟随 PyTorch，为 BSD-3-Clause。
- **报告数字**：mlx-benchmark `average_benchmark.md` 中 Conv2d 一项，MLX GPU 对比 PyTorch MPS：
  - M3（mlx 0.30.1）：3.50 vs 1.39 ms，MLX 慢 60%
  - M4 Max（mlx 0.31.2）：0.88 vs 0.71 ms，慢 19%
  - M5（mlx 0.32.2）：2.24 vs 1.17 ms，慢 47%
  - M5 Max：0.80 vs 0.55 ms，慢 31%
  - M6（mlx 0.32.4）：1.86 vs 1.42 ms，慢 23%

  注意这是微基准：输入如 1×256×256×128，输出只有 8 个通道，不能代表 TrackNet 的整网性能。
- **接入 RallyIQ**：羽毛球网络在 Mac 上的回退路径继续用 PyTorch MPS（`detector.py` 的 `pick_device`），主路径换成 3.1 的 Core ML。MLX 只值得留给本地 LLM 教练这类场景，不在本题范围。

### 3.12 Apple Core AI + coreai-torch（macOS 27 新框架，先观察）

- **链接**：https://github.com/apple/coreai-torch ；Ultralytics 的实测页 https://github.com/ultralytics/ultralytics/blob/main/docs/en/integrations/coreai.md
- **许可证**：coreai-torch 是 BSD-3-Clause（读了 LICENSE，"Copyright 2026 Apple Inc."）；coreai-core 1.0.0 在 PyPI 上的 license_expression 为 BSD-3-Clause。运行时是系统框架，只在 iOS/macOS 27 这一代系统上可用。
- **报告数字**：M4 Mac mini、macOS 27.0，YOLO26n-pose FP16 的总耗时：Core ML CPU 15.5 ms，Core ML CPU_AND_NE 7.0 ms，Core AI CPU 17.8 ms，**Core AI 优先 ANE 2.7 ms**。FP16 的 mAP 与 FP32 相同（42.0，取 COCO 的 500 张图）。但用 coreai-core 1.0.0 导出的资产在 Python 运行时里每张图要 1.7–2.0 s，退化严重。
- **接入 RallyIQ**：等 Mac 端最低系统版本能要求 macOS 27、而且这个退化修复后，再用 `torch.export` 加 `TorchConverter` 试转 TrackNet 和 RTMO。目前继续用 Core ML。

### 3.13 梯度提升树推理：skl2onnx / Treelite / lleaves（结论：不需要优化）

- **链接**：https://github.com/onnx/sklearn-onnx ；https://github.com/dmlc/treelite ；https://github.com/siboehm/lleaves
- **许可证**：skl2onnx 是 Apache-2.0（读了 LICENSE）；Treelite 是 Apache-2.0（读了 LICENSE）；lleaves 是 MIT（读了 LICENSE）。
- **报告数字**：lleaves README，i7-4770 上 20,000 次运行取最小值：
  - NYC-taxi，100 行一批：LightGBM 441.15 µs，ORT 190.87 µs，Treelite 94.14 µs，lleaves 31.88 µs。
  - MTPL2，678k 行：LightGBM 7034.65 ms，ORT 2849.42 ms，Treelite 2854.10 ms，lleaves 388.88 ms。

  另外，skl2onnx 的 `_supported_operators.py` 里列出了 `HistGradientBoostingClassifier`，即 RallyIQ 现在用的模型类型可以转换。lleaves 只支持 LightGBM。
- **接入 RallyIQ**：`rallyiq/gbt.py` 的 numpy JSON 求值器每小时视频只处理 10³–10⁴ 个候选，耗时在毫秒级，维持现状即可；它的 JSON 格式也带来了"安全加载、不依赖 sklearn 版本"的好处。只有当击球评分改成逐帧打分（每小时约 21.6 万行）时，才需要考虑 skl2onnx 转 ORT TreeEnsemble。

### 3.14 NoScope：差分检测器 + 专用小模型做帧过滤（只借方法）

- **链接**：https://github.com/stanford-futuredata/noscope ；论文 https://arxiv.org/abs/1703.02529 （VLDB 2017）
- **许可证**：仓库没有 LICENSE（GitHub license 字段为 null，LICENSE 返回 404），按保留所有权利处理，只借思路。
- **报告数字**：DAWN 博客的标题是 "NoScope: 1000x Faster Deep Learning Queries over Video"。机制是先用廉价的帧差检测器和专门训练的小模型过滤掉无关帧，再由代价优化器决定什么时候调用大模型。论文正文里的具体数字本轮因配额用完未能核实。
- **接入 RallyIQ**：在回合分段之前加一道门：在 64×36 的灰度图上算帧差能量，能量低于阈值的片段（捡球、站立）直接跳过 pose 和 shuttle。对于三脚架固定机位的业余视频，背景几乎不动，这一招特别有效。节省比例用 `match.rally_time_pct` 实测。

---

## 4. 许可证红线汇总

| 项 | 许可证 | 对 RallyIQ 的含义 |
|---|---|---|
| Ultralytics（YOLO26 及其 CoreML/Core AI 导出代码和权重） | AGPL-3.0（读了 LICENSE） | 本报告只引用它公开的测速数字。闭源或 SaaS 商用产品不要引入它的代码和权重 |
| TensorRT 核心库 | NVIDIA 专有 SLA | 可以免费使用，也允许随应用分发 libnvinfer，但许可有期限、可终止。纯 ORT CUDA EP 方案更干净 |
| FFmpeg | LGPL-2.1+；`--enable-gpl` 时为 GPL-2+ | 只解码用 LGPL 版本；用 libx264 编码叠加视频会变成 GPL |
| PyNvVideoCodec | MIT + LGPL-3.0（FFmpeg 部分） | 动态链接 FFmpeg，保留 NOTICES |
| TTNet 实现、NoScope | 无 LICENSE | 只能借方法，不能拷代码 |
| RTMO/RTMPose 的 body7 权重 | 代码 Apache-2.0；权重受多个训练数据集的条款约束 | 商用前逐个核查，或改用 COCO-only 权重或自训权重 |
| TrackNetV3 上游、tracknet-coreml | MIT（上游明确包括 checkpoints） | 可以放心使用 |

---

## 5. 建议的落地顺序

1. **第 1 周**：加 `decode` 阶段，一次解码同时分发给两个阶段；Mac 上用 PyAV 的 VideoToolbox，服务器上用 NVDEC。按关键帧分段并行。
2. **第 1–2 周**：TrackNet 转成 Core ML FP16（参考 tracknet-coreml 的转换和一致性检查）；Mac 上 shuttle 跑 ANE、pose 跑 GPU，并行执行。
3. **第 2 周**：RTMO 拆出静态主干和 numpy 后处理，转 FP16，开 `ProfileComputePlan` 定位落在 CPU 的算子；如果 ORT EP 上不了 ANE，就改用 coremltools 直接转换。
4. **第 3 周**：回合门控 + 稀疏姿态调度（帧差门 + 回合分段 + 击球窗口逐帧），之后再评估是否值得做 DeciWatch 式恢复网络。
5. **一直保持**：FP16 是默认精度；INT8 只在服务器上试，并且必须过小球召回率和 PCK 的验收。

## 6. 需要自测的基准（建议脚本 `scripts/bench_deploy.py`）

| 测项 | 对比组 | 指标 |
|---|---|---|
| 解码 | cv2 / PyAV 软件解码 / PyAV VideoToolbox / torchcodec CUDA；H.264 和 HEVC；1080p60 | fps，CPU 占用 |
| TrackNet | MPS FP32 / MPS FP16 / Core ML FP16 CPU_AND_NE / Core ML FP16 ALL | fps；与 FP32 的峰值误差 px；可见性一致率；远端小球召回率 |
| RTMO | ORT CPU / CoreML EP MLProgram FP32 / FP16 静态图 / coremltools ANE | ms/帧；与 CPU FP32 的 PCK@0.05；CPU 回退次数 |
| 端到端 | 现状 vs 优化后 | 1 小时 1080p60 单打和双打视频的总耗时；报告各项统计的差异 |

## 7. 局限与未核实项

- **ORT CoreML EP 对 FP16 图的派发行为**：官方页只提到 `AllowLowPrecisionAccumulationOnGPU`，FP16 图能否上 ANE 需要实测。
- **NVDEC 在 L4/A10 上的 1080p 解码吞吐**：NVIDIA 文档域名被代理拒绝，未能读取。torchcodec 的数字来自 A100 级设备，而且只测了"前 100 帧"，包含了打开文件的开销。
- **羽毛球比赛的有效回合时间占比**：JSSM 2015 的奥运男单决赛研究只拿到定性结论（有效比赛时间在 1992–2012 年间下降），没有具体数字。建议直接用 RallyIQ 的 `match.rally_time_pct` 统计自己的用户视频。
- **Ultralytics 的 Mac 数字**：来自 YOLO26（检测和姿态），不是 RTMO 或 TrackNet，只能作为同量级的参照。
- **DeciWatch 的结果**：来自 Sub-JHMDB 和 SimplePose，没有在羽毛球这种快速挥拍动作上验证过。
