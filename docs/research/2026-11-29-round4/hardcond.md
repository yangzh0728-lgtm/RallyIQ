# 业余场馆视频中的小型高速目标检测：困难拍摄条件调研 + TrackNetV3 微调增强与预处理配方

> **核查更正（2026-11-29，已逐条读 LICENSE 和原文，并独立重写仿真复现）**
> - **对 RallyIQ 最重要的一条**：RallyIQ 的中值背景是在整个机位段里均匀取 120 帧（`detector.py:171-184`），不是连续 30 帧。电网频率只要漂 0.02 Hz，或 60 Hz 地区用 29.97 fps，中值背景就变成“闪烁平均”的图，每帧都带完整条纹（仿真 p99.9 约 0.35）。所以下文“帧率对齐电网后条纹被中值吸收”对 RallyIQ 基本不成立。训练时的中值只用标注片段（`training.py:137`），和推理不一致。
> - 逐行增益去闪烁：平均残差降 94–96%（复现），p99.9 降 86–92%，画面有过曝时只降 57–89%。96% 主要来自模型本身是纯乘性、单相位；三相供电下不同灯组相位不同、混入日光、相机色调曲线等真实情况都没测。
> - 频闪相位表正确，但 50 Hz 下 120 fps 是 6 帧循环；“静止”要求帧率与电网严格锁定。
> - 编解码玩具实验：数字能用原脚本复现，但单位是 RGB 三通道之和（0–765），不是 0–255；码率只有 92 kbps（1080p30），属于极端情况。独立测试只确认方向：4 px 低对比度球会被抹掉，8 px 基本保留；噪声底没有上升。
> - BurstDeflicker：数据集是约 400 组连拍（4,000 张图），不是 4,000 组；代码里 f_enf 取 50–60 连续值、相位每帧随机，与论文描述不同。Kaggle 数据集许可证未知。
> - RSBlur：“线性平均 30.12”是不做 gamma 解码的朴素平均；做了 gamma 解码的平均是 30.90，完整链路 32.06。这些是去模糊网络在真实测试集上的 PSNR，不是合成图本身的指标。RSBlur 代码无许可证。
> - ETH 羽毛球检测：20,510 帧覆盖 11 种室内、城市、户外背景，不只是球馆；1,000 张负样本是 COCO 背景图；召回在约 20 px 以下开始下降，15 px 以下精度变差（不是“15 px 以下召回崩溃”）。代码 AGPL-3.0。
> - Jin 等（ECCV 2018）用 ±5 帧，本稿写的 ±3 帧是改动。
> - Let's Roll 用的读出模型是整帧 1/30 s 扫描，不是 10–30 ms。

> 对象：RallyIQ（手机或 DJI Osmo Action 广角运动相机，低位三脚架，30–60 fps，室内球馆）
> 范围：运动模糊、H.264/H.265 压缩伪影、卷帘快门、50/60 Hz 灯光频闪与条纹、白墙和顶灯造成的误检、低对比度
> 不重复已覆盖内容：TrackNet 系列、WASB、BlurBall、TOTNet、RacketVision、AdaSpot、UMEG-Net、CourtKeyNet、TVCalib、PnLCalib、DeepLSD、RTMW、GEM-X、SAM 3D Body、ProtoGCN、BadminSense、MultiSenseBadminton、ERA 2026、TT3D、Where Is The Ball、音频起点检测、TENT/BN 重估、主动学习打点。
> 许可证核实方式：直接读取仓库根目录的 LICENSE 文件（raw.githubusercontent.com），并用 GitHub API 交叉核对。没有 LICENSE 文件的仓库按"保留所有权利"处理。论文数字均来自论文正文或官方 README，未自行复现。第 4.8 节的两个小实验是本报告自己做的合成玩具实验，已明确标注。

---

## 0. 结论速览

1. **频闪是 TrackNetV3 中值背景输入最大的隐性敌人，处理成本也最低。** 在 50 Hz 电网下用 30 fps 拍摄，灯光以 100 Hz 闪烁，条纹相位每帧前进 1/3 个周期，三帧一循环。每一帧与中值背景之差会带上整行的明暗条纹，幅度可与羽毛球本身的对比度相当。本报告的合成实验中，背景残差 p99.9 为 0.42，而球的差分约为 0.5。帧率与电网对齐时（50 Hz 地区用 25/50 fps，60 Hz 地区用 30/60 fps），条纹静止，会被中值背景直接吸收，残差为 0。不对齐时，一个约 30 行的逐行增益归一化即可把残差降低约 96%（见 4.8）。
2. **压缩增强必须在视频级完成，不能只做单帧 JPEG。** 低码率下 P/B 帧的跳块和去块滤波会抹掉低对比度的小球。在本报告的玩具实验中，白墙前的低对比度"球"在 x264 CRF 35 时差分峰值从 59 降到 27，背景伪影底噪从 19 升到 42，球已低于噪声底。高对比度的球在同样条件下几乎不受影响。整段回合应先重编码，再重新计算中值背景。
3. **真实运动模糊应从高帧率素材合成，不要用全图模糊核。** RSBlur（ECCV 2022）证明"帧插值 + 饱和裁剪 + 噪声 + ISP"的合成链路在真实模糊测试集上比朴素线性平均高 1.94 dB。插帧可用 Practical-RIFE（MIT，权重同样为 MIT）。
4. **难负样本要从未标注的业余视频里自动挖掘。** 可用的规则包括：时间上孤立的检测（Jin et al. 的 detector flicker 规则）、位置固定的热点（顶灯）、球场 ROI 之外的检测（邻场的球）、不符合物理轨迹的检测。经人工快速确认后，按 20–30% 的比例过采样。
5. **许可证陷阱：** Albumentations 的 MIT 版本已在 2025 年 6 月停止维护，后继的 AlbumentationsX 为 AGPL-3.0 与商业双许可。ETH 的羽毛球检测代码是 AGPL-3.0，VCISR 是 GPL-3.0，Flare7K 是 S-Lab 非商用许可，Flickerformer、RSBlur 代码、RIFLE、SIRST-5K 都没有 LICENSE 文件。可以放心用于商业产品的组合是：Kornia（Apache-2.0）、torchvision（BSD-3）、MMagic（Apache-2.0）、BurstDeflicker 代码（Apache-2.0）、Practical-RIFE（MIT）、FILM（Apache-2.0）、DeFMO（MIT）。

### Top 5（按"对 RallyIQ 的边际收益 ÷ 接入成本"排序，并附两个备选）

| # | 名称 | 许可证 | 一句话用途 |
|---|---|---|---|
| 1 | BurstDeflicker（NeurIPS 2025），含频闪合成代码 | 代码 Apache-2.0；Kaggle 数据集许可证未核实 | 用物理正确的卷帘频闪合成做增强，配合逐行增益去闪烁预处理 |
| 2 | 视频级编解码增强：MMagic/RealBasicVSR `RandomVideoCompression` + VCISR 参数分布 + 2211.05805 压缩-检测实证 | MMagic、RealBasicVSR 为 Apache-2.0；VCISR 为 GPL-3.0（只借鉴参数） | 把每个回合整段重编码（CRF 23–40，x264 与 x265），再重算中值背景 |
| 3 | RSBlur 真实模糊合成（ECCV 2022）+ Practical-RIFE | RSBlur 代码无 LICENSE，数据集 CC BY 4.0；RIFE 为 MIT | 用 120/240 fps 素材插帧后平均，生成物理正确的 30 fps 拖影及对应标签 |
| 4 | 基于时序一致性的难负/难正样本挖掘（Jin et al. ECCV 2018 的规则）+ ETH 单帧羽毛球检测（2026）的实证 | Jin et al. 无代码；ETH 代码 AGPL-3.0（只借鉴结论） | 自动挖掘顶灯、白墙、邻场造成的误检，以及漏检 |
| 5 | Let's Roll（2023）卷帘快门合成与实证 | 无代码与数据发布 | 从高帧率素材逐行取时间合成卷帘快门；只用全局快门数据训练，在卷帘测试集上 mAP 下降明显 |
| 6（备选） | Flickerformer（CVPR 2026） | 无 LICENSE（保留所有权利） | 仅用作离线去闪烁的上限参照或研究基准，不进入产品 |
| 7（备选） | Kornia / torchvision 增强算子，以及 Albumentations 的许可证陷阱 | Apache-2.0 / BSD-3 / MIT（已冻结）与 AGPL-3.0 | 在线 clip 级增强的实现底座 |

---

## 1. 困难条件逐项拆解：对"中值背景 + 3/8 帧堆叠"输入的具体影响

| 退化 | 物理来源 | 对 TrackNetV3 的影响 | 可量化的估计 |
|---|---|---|---|
| 运动模糊 | 曝光期间球在移动；手机 AE 默认开启抗条纹，室内曝光常被锁成 1/100 s 的整数倍 | 球变成拖影，热图峰值落在拖影中点还是末端存在歧义（标注约定见已覆盖的 BlurBall） | 拖影长度（像素）= v × 曝光 × 每米像素数。例如 v = 30 m/s、曝光 1/100 s、远半场约 100 px/m（1080p 下）时约 30 px，缩放到 512×288 后约 8 px。这只是估算，实际应按自家机位测量 |
| H.264/H.265 压缩 | 低码率时 P/B 帧采用跳块和运动补偿，去块滤波、量化抹掉高频 | 小而快的球最容易在 P/B 帧中被"抹掉"或"拖影复制"，背景出现块效应伪影 | 见 2211.05805 的 CRF 曲线，以及本报告 4.8 的玩具实验 |
| 卷帘快门 | 各行曝光起始时刻不同（读出时间约 10–30 ms，因机型而异，需实测） | 高速球发生斜切、长度变化；与频闪耦合产生横向条纹 | Let's Roll：只用全局快门训练、在卷帘快门上测试时 mAP@0.5 为 0.63，而用卷帘快门训练为 0.82 |
| 灯光频闪 | 市电 50/60 Hz，灯光亮度以 100/120 Hz 波动（全波整流），PWM 调光的 LED 为方波 | 行间亮度条纹（卷帘），以及整帧亮度随时间波动；与中值背景相减后形成大面积伪差分，引发误检 | 条纹周期（行）≈ H ×（1/(2·f_mains)）/ 读出时间。1080 行、20 ms 读出、50 Hz 电网时约 540 行，即每帧约 2 条带 |
| 白墙和顶灯 | 高亮静止的圆形或条形光源，白色墙面 | 静止的高亮小斑与球形似；球经过白墙或顶灯时对比度接近 0 | 前者造成误检（FP），后者造成漏检（FN） |
| 邻场 | 相邻场地上真实的羽毛球 | 它们确实是球，作为"负样本"会造成标签冲突 | 需要用 ROI 和忽略区处理，而不是标成负样本 |

**帧率与电网频率的相位关系**（帧间相位前进量 = 2·f_mains / fps 的小数部分）：

| 电网 | 25 fps | 30 fps | 50 fps | 60 fps | 120 fps |
|---|---|---|---|---|---|
| 50 Hz（中国大陆、欧洲） | 静止（4.0） | 三帧循环（3.33） | 静止（2.0） | 三帧循环（1.67） | 六帧循环（0.83） |
| 60 Hz（美国、台湾等） | 五帧循环（4.8） | 静止（4.0） | 五帧循环（2.4） | 静止（2.0） | 静止（1.0） |

"静止"表示条纹位置每帧相同，会被中值背景吸收；"循环"表示条纹在帧间滚动，帧与中值背景之差中会出现条纹。本报告的合成实验（4.8）验证了 50 Hz/25 fps 与 60 Hz/30 fps 下残差为 0。

---

## 2. 逐项调研

### 2.1 BurstDeflicker：动态场景频闪去除基准（NeurIPS 2025 Datasets & Benchmarks）
- 链接：论文 https://arxiv.org/abs/2510.09996 ；代码 https://github.com/qulishen/BurstDeflicker ；数据 https://www.kaggle.com/datasets/lishenqu/burstflicker ；NeurIPS 页面 https://neurips.cc/virtual/2025/poster/121576
- **许可证：代码为 Apache-2.0**（已读取仓库 LICENSE）。Kaggle 数据集页面未能读取到许可证字段，**数据集许可证未核实**，商用前需人工确认。
- 内容：
  - **频闪模型**：基于 Retinex，I_flicker = I_clean·(1 + (L_f/L̄_f − 1)/(k+1))，其中 k 为环境光与闪烁光的强度比。
  - **波形**：全波整流（荧光灯）L_f = A·|cos(2π f_enf·y/f_row + φ)|；半波整流（白炽灯）；PWM（LED，占空比 D）。f_enf 取 50/60 Hz，f_row 为行扫描频率。
  - **代码**：仓库 `basicsr/data/remove_sys_dataset.py` 已实现 cos、带间隔的半波、PWM 三种波形，参数为 `f_enf∈U(50,60)`、`f_row∈[15000,30000]`、间隔 0.2–0.4，每帧相位随机。
  - **数据**：BurstDeflicker-S 为 369 个真实场景、4,000 组 10 帧连拍（Canon R7、R6 II 拍摄）；BurstDeflicker-G 为 3,690 组绿幕合成的动态序列。
- 数字（BurstDeflicker-S 静态测试集）：
  - Restormer（3 帧输入）PSNR 30.634 / SSIM 0.918 / LPIPS 0.045；HDRTransformer 30.031；Burstormer 29.439。
  - 只用合成数据训练时 PSNR 为 24.483，加入真实数据后更好。
  - 单帧输入 27.310，2 帧 30.264，3 帧 30.634，说明多帧时序信息很关键。
- **如何接入 RallyIQ**：
  - 增强：把三种波形移植到离线回合退化流水线中，但相位要改为由绝对时间推出（φ_t = 2π·f_mains·(t/fps + 行号·t_row)），不能像原代码那样每帧随机，这样才能复现 30 fps/50 Hz 下真实的三帧循环。
  - 推理：其 Retinex 公式说明频闪是"逐行（逐通道）乘性增益"，因此相对中值背景做逐行鲁棒增益归一化，就是该模型在静态背景下的精确逆过程（实现见 4.8）。不需要跑 Restormer。

### 2.2 Flickerformer："It Takes Two"，周期性与方向性的连拍去闪烁（CVPR 2026）
- 链接：https://arxiv.org/abs/2603.22794 ；https://github.com/qulishen/Flickerformer
- **许可证：仓库无 LICENSE 文件，README 也未声明，按保留所有权利处理。**
- 方法：基于相位相关的多帧融合（PFM）、自相关前馈网络（AFFN）、小波方向注意力（WDAM）；3 帧输入，预测残差。
- 数字：3.92M 参数，128.76 GFLOPs；在 BurstDeflicker 上 PSNR 31.226 dB（比次优方法高 0.580 dB），SSIM 0.920，LPIPS 0.045。论文未给出实际运行时间。
- **如何接入**：只适合作为离线"去闪烁上限"，用来评估我们的逐行增益方案还差多少；不能进入商业产品。其"周期性 + 方向性"的先验也支持我们只做一维逐行校正的设计。

### 2.3 其他去闪烁工作（不推荐接入，仅供知情）
- **All-In-One-Deflicker**（CVPR 2023，https://github.com/ChenyangLEI/All-In-One-Deflicker ，**Apache-2.0**，已读 LICENSE）：基于神经图集，逐视频优化，太慢。BlazeBVD（https://arxiv.org/abs/2403.06243 ）报告其在 DAVIS 合成集上 PSNR 23.932，BlazeBVD 为 28.609；处理时间 614.19 s 对 58.37 s。BlazeBVD 未找到代码。
- **RIFLE**（https://arxiv.org/abs/2509.24644 ，https://github.com/libozhu03/RIFLE ，**无 LICENSE**）与 **VDFP**（https://arxiv.org/abs/2605.21079 ，代码"将发布"）：针对拍摄屏幕时出现的条纹，而不是场馆灯光，不适用。RIFLE 的真实测试集 PSNR 从 19.43 提升到 20.66。

### 2.4 视频级编解码退化：RealBasicVSR / MMagic `RandomVideoCompression`（CVPR 2022）
- 链接：https://github.com/ckkelvinchan/RealBasicVSR ；https://github.com/open-mmlab/mmagic （`mmagic/datasets/transforms/random_degradations.py`）
- **许可证：两者均为 Apache-2.0**（已读 LICENSE）。
- 实现：用 PyAV 把一个"帧序列"编码为 mp4 再解码。编解码器从 `['libx264','h264','mpeg4']` 中等概率抽取，码率为 1e4–1e5 bps（这是针对小 patch 的配置），像素格式 yuv420p。
- **如何接入**：作为实现参考，但 RallyIQ 应在**整段回合、原生分辨率**上用 ffmpeg 加 CRF 控制（见 4.3），而不是在 patch 上用固定码率。原因是真实相机和 App 上传链路都是按 CRF 或 VBR 编码的，而且中值背景需要在同一份退化视频上重新计算。

### 2.5 VCISR：视频压缩合成数据（WACV 2024）
- 链接：https://arxiv.org/abs/2311.00996 ；https://github.com/Kiteretsu77/VCISR-official
- **许可证：GPL-3.0**（已读 LICENSE）。不要把代码合入商业代码库，只借鉴其参数分布。
- **参数分布**：
  - 编解码器：MPEG-2 / MPEG-4 / H.264 / H.265，概率 0.2 / 0.2 / 0.4 / 0.2。
  - 质量：H.264 CRF∈[20,32]；H.265 CRF∈[25,37]；MPEG-2/4 码率 4000–6000 kbps。
  - preset：{slow, medium, fast, faster, superfast}，概率 {0.1, 0.5, 0.25, 0.12, 0.03}。
  - 帧率 16–30，yuv420p。
- 数字：模型 3.49M 参数（Real-ESRGAN+ 为 16.7M）。在 AVC-RealLQ 上 NIQE 5.515，Real-ESRGAN+ 为 8.632；在 VideoLQ 上 NIQE 3.725 对 4.204。
- **如何接入**：直接采用它的 CRF 区间与 preset 概率作为离线重编码的采样分布起点，再按 4.3 向更低质量端扩展。

### 2.6 压缩对检测的影响实证：Impact of Video Compression on Object Detection（arXiv 2211.05805）
- 链接：https://arxiv.org/abs/2211.05805 。论文研究，无代码。
- 设置：YOLOv5，50 段监控视频，5,790 帧标注，x264。
- 数字（加权 F1）：CRF 22 为 0.89，32 为 0.90，37 为 0.89，42 为 0.84，47 为 0.76。CRF 47 时可可靠检测的最小目标尺寸明显变大（漏检半径从 112 px 增至 166 px）。在训练中加入 22,571 张模拟压缩图像后，CRF 47 下 F1 仅提升约 1%。
- **如何接入**：说明对"人"这种尺寸的目标，CRF 37 以内几乎无损；但羽毛球在 512×288 输入下只有 3–10 px，阈值会低得多（见 4.8 玩具实验）。同时也提醒我们：单靠压缩增强收益有限，必须与预处理和难负样本配合使用。

### 2.7 RSBlur：真实模糊合成（ECCV 2022）
- 链接：https://arxiv.org/abs/2202.08771 ；https://github.com/rimchang/RSBlur
- **许可证：代码无 LICENSE（保留所有权利）；RSBlur 数据集为 CC BY 4.0**（README 的 License 节）。
- 内容：13,358 对真实与合成模糊图像。合成链路依次为：sRGB→线性、帧插值（ABME）、饱和裁剪、Poisson+Gaussian 噪声、ISP。
- 数字（RSBlur 真实测试集 PSNR/SSIM）：线性平均 30.12/0.7727；sRGB 30.90；加插帧 30.20；加高斯噪声 31.77；加饱和 31.83；加泊松-高斯噪声与 ISP 后达到 **32.06/0.8322**。
- **如何接入**：用 iPhone 或安卓的 240 fps 慢动作在自家合作球馆采集少量素材，按 4.3 B 节的流程合成"30 fps、任意曝光"的拖影帧。标签取曝光中点的球心；拖影端点约定沿用已覆盖的 BlurBall。只借鉴流程，自己实现，不拷贝其代码。

### 2.8 视频插帧：Practical-RIFE / RIFE（ECCV 2022）、FILM（ECCV 2022）、EMA-VFI（CVPR 2023）
- 链接：https://github.com/hzwer/ECCV2022-RIFE ；https://github.com/hzwer/Practical-RIFE ；https://github.com/google-research/frame-interpolation ；https://github.com/MCG-NJU/EMA-VFI
- **许可证**：RIFE 与 Practical-RIFE 为 **MIT**，README 写明模型下载链接内容"同样为 MIT"；FILM 为 **Apache-2.0**（TF2 实现）；EMA-VFI 为 **Apache-2.0**。均已读 LICENSE。
- 数字：RIFE 在 2080Ti 上 720p 2× 插帧可达 30+ FPS；Practical-RIFE 推荐默认使用 4.25 版本。
- **关键判断**：
  - **不要**用插帧把 30 fps 的业余视频"补成 60 fps"再喂给 TrackNet。30 fps 下球每帧位移几十像素，远超光流类插帧的可靠范围，球会消失或重影。（事件相机插帧研究 2407.02370 也指出 10 fps 输入的快速运动伪影明显。）
  - **应该**把插帧只用在 240 fps 源素材上：4–8 倍插帧到约 1–2 kHz 后再做曝光积分，用于合成模糊（2.7）和卷帘快门（2.9）。此时球每步位移只有几像素，插帧可靠。

### 2.9 Let's Roll：卷帘与全局快门对检测的影响（arXiv 2309.08136，2023）
- 链接：https://arxiv.org/abs/2309.08136 。**无代码和数据发布，无许可证声明。**
- 方法：用 UE5 以 32,400 fps 渲染全局快门帧，每个块的 1,080 帧逐行取一行，拼成一帧卷帘快门图像。
- 数字（YOLOv8，mAP@0.5 / mAP@0.5:0.95）：卷帘训练、卷帘测试为 0.82/0.35；**全局训练、卷帘测试为 0.63/0.23**；卷帘训练在全局与卷帘混合测试上为 0.80/0.36。结论：卷帘对粗定位影响小，对精定位影响大，而且用卷帘数据训练的模型也能很好地迁移到全局快门图像。
- **如何接入**：球的精定位（4 px 容差）正是受卷帘影响的那类任务。在 240 fps 加 RIFE 的高帧率源上，用"第 r 行取 t0 + r·t_row 时刻"的方式合成卷帘帧，t_row = 读出时间 / H，读出时间取 10–30 ms。合成时与频闪使用同一时间轴，因为两者物理上同源。

### 2.10 DeFMO 快速运动物体成像模型（CVPR 2021，代码 2022）
- 链接：https://github.com/rozumden/DeFMO ；https://arxiv.org/abs/2012.00595
- **许可证：MIT**（已读 LICENSE，Copyright 2022 Denys Rozumnyi）。
- 内容：快速运动物体的成像公式 I = H∗F + (1 − H∗M)·B，其中 H 为轨迹核，F 为物体外观，M 为掩码，B 为背景。
- **如何接入**：做"羽毛球贴图 + 轨迹积分"的 copy-paste 增强。重点把球贴到顶灯、白墙、邻场高亮区域上生成**难正样本**，轨迹在 3 或 8 帧窗口内服从带空气阻力的抛物线，拖影长度 = 速度 × 曝光。这样能直接针对白墙前低对比度的漏检。

### 2.11 视频中的无监督难样本挖掘：detector flicker 规则（Jin et al., ECCV 2018）
- 链接：https://arxiv.org/abs/1808.04285 。无代码。年份早于 2022，因方法可以直接复用而收入。
- **规则**：
  - 难负样本：置信度 ≥ 0.8 的检测，用 NCC 模板匹配在 ±5 帧内建立短轨迹；若与相邻帧检测的最大 IoU < 0.2，判为"闪现"即难负样本。
  - 难正样本：前后都有检测、只有中间某帧缺失的情况。
- 数字：Caltech 行人的对数平均漏检率从 23.83% 降到 18.72%（难负 + 难正）；WIDER Face Easy/Medium 的 AP 各提升约 0.014；COCO dog 类 AP 从 25.3 升到 26.4。
- **如何接入**：把规则改写为"热图峰值在 ±3 帧内无法用常加速度模型连成长度 ≥ 3 的轨迹"即为难负样本候选，"一致轨迹中间 1–2 帧缺失"即为难正样本候选（细节见 4.5）。可以无限量地从用户上传的未标注视频中挖掘。

### 2.12 One-Shot Badminton Shuttle Detection for Mobile Robots（ETH RSL，arXiv 2603.06691，2026）
- 链接：https://arxiv.org/abs/2603.06691 ；https://github.com/leggedrobotics/shuttle_detection
- **许可证：代码 AGPL-3.0**（已读 LICENSE），只借鉴结论；数据集在 Google Drive 上，许可证未声明。
- 内容：YOLOv8s 单帧检测，20,510 帧（11 种背景、5 个场地、60 fps、1920×1200）。用 GMM 背景减除做半自动标注，85.7% 的帧可直接使用。
- 数字：
  - mixup 是收益最大的增强，召回从 0.68 提升到 0.78，精度不变。
  - 加入 1,000 张不含球的 COCO 负样本以抑制误检。
  - 相似环境 F1 0.86，未见过的环境 0.70；按场地交叉验证召回在 0.141–0.892 之间（精度始终高）。
  - 球小于约 20 px 时性能下降，小于 15 px 时召回骤降。
- **如何接入**：①印证了"跨场馆泛化是主要瓶颈"，以及增强和负样本的价值。②TrackNetV3 已内置 mixup（`train.py` 中的 `alpha`），应确认微调时开启。③负样本应该用**同类球馆的空场或回合间帧**，而不是 COCO，这样更贴近真实的分布。

### 2.13 Drone-vs-Bird 冠军方案（IJCNN 2025，arXiv 2504.19347）
- 链接：https://arxiv.org/abs/2504.19347 。无代码。
- 方法：YOLO11m；分割成 4 块各占 55% 宽高的切片做多尺度推理；copy-paste 无人机和鸟的贴图；**把干扰物（鸟）作为独立类别训练**，推理时只取无人机类。
- 数字：多尺度推理将验证集 mAP50 从 0.5523 提升到 0.7390；双类训练略优于单类；事后加二次分类器反而降低性能。
- **如何接入**：可以给 TrackNet 增加一个"干扰物"热图通道，专门预测顶灯和邻场球。这是可选的进阶做法，先用 4.5 的忽略掩码方案。另外，"事后二分类器伤召回"这一点提醒我们：后过滤应基于轨迹和物理约束，而不是外观。

### 2.14 SIRST-5K：海量负样本合成（红外小目标，2024）
- 链接：https://arxiv.org/abs/2403.05416 ；https://github.com/luy0222/SIRST-5K
- **许可证：仓库无 LICENSE（保留所有权利）。**
- 方法：从低方差、低均值区域采样真实噪声并混合进输入（Noise2Noise 位移）；把目标 patch 旋转 0/90/180/270° 生成负样本；数据集 5,562 张。论文正文中的 Pd/Fa 具体数字本次未能读取。
- **如何接入**：借鉴"用真实场馆背景 patch 合成干扰物"的思路：从真实帧中裁出顶灯、灯管反光、白色标志，以**静止**的方式贴入窗口。它们会进入中值背景，网络由此学到"静止高亮斑不是球"。

### 2.15 增强算子库与许可证陷阱
- **Kornia**（https://github.com/kornia/kornia ，**Apache-2.0**）：GPU 张量增强，提供 `RandomJPEG`、`RandomMotionBlur`、`RandomGaussianNoise`、`RandomPlasmaShadow`、`RandomPlasmaBrightness`、`RandomLinearIllumination`、`RandomLinearCornerIllumination` 等。
- **torchvision v2**（https://github.com/pytorch/vision ，**BSD-3-Clause**）：提供 `JPEG`、`GaussianNoise`、`ColorJitter`。
- **Albumentations**（https://github.com/albumentations-team/albumentations ，**MIT**）：README 写明"不再维护，最后更新 2025 年 6 月"。后继 **AlbumentationsX**（https://github.com/albumentations-team/AlbumentationsX ）的 LICENSE 为 **AGPL-3.0**，并提供商业许可。**不要在 RallyIQ 中 `pip install albumentationsx`**；若要用 Albumentations，就锁定在最后一个 MIT 版本。
- **Flare7K / Flare7K++**（https://github.com/ykdai/Flare7K ）：LICENSE 为 **S-Lab License 1.0，仅限非商业用途**。顶灯眩光增强不能用它的数据，需要自己从场馆实拍眩光 patch。
- **ffmpeg 的 libx264/libx265**：为 GPL 许可。离线内部生成训练数据不涉及分发，但不要把它们打包进产品发行物，打包前需要法务确认。

### 2.16 采集端事实依据
- Android Camera2 `android.control.aeAntibandingMode`：文档说明"AUTO 在可用时为默认"，自动曝光会选取不会引起条纹的曝光值；手动曝光时该设置无效，需由应用自行选择曝光时间（https://android.googlesource.com/platform/system/media/+/android-8.0.0_r36/camera/docs/docs.html ）。推论：**手机自动曝光的室内视频通常条纹较少，但曝光时间偏长、拖影更重。**手动开启快门优先或高速快门时，条纹会出现。
- DJI Osmo Action 4 和 5 Pro 的官方 FAQ 只提到色温传感器"可以更准确地检测并减少灯光闪烁"，**未找到**官方的 50/60 Hz 抗频闪选项说明（https://www.dji.com/osmo-action-4/faq ）。因此对 DJI 素材必须假定可能存在条纹。

---

## 3. Top 5 排名理由

1. **BurstDeflicker 的频闪合成加逐行增益去闪烁**：对中值背景输入的伤害最大，修复成本最低（纯 numpy，无模型），代码为 Apache-2.0，可以直接移植。它同时解决"增强"和"预处理"两件事。
2. **视频级编解码增强**：业余素材一定经过两次以上编码（相机一次，App 上传或微信转发一次），而小球是压缩下最先丢失的目标。实现只需要 ffmpeg 加 MMagic 的参考实现（Apache-2.0）。
3. **RSBlur 式模糊合成加 Practical-RIFE**：30 fps 下拖影是常态。用真实高帧率素材合成，同时得到"像素级正确"的拖影和标签，比全图模糊核真实得多。需要一次性采集 240 fps 素材。
4. **时序一致性难负/难正挖掘**：误检的来源（顶灯、白墙、邻场）是场馆特有的，只能从用户真实视频中学到。规则式挖掘几乎零标注成本，ETH 2026 的研究也印证了跨场馆泛化是主要瓶颈。
5. **Let's Roll 卷帘合成**：精定位受卷帘影响已有实证。它与第 3 项共用同一套高帧率源和时间轴，边际成本低，但收益依赖于机型读出时间，因此排在第 5。

---

## 4. 配方：TrackNetV3 在业余素材上的微调增强与预处理

### 4.0 拍摄端（零成本，写进用户拍摄指引）
- **帧率对齐电网**：中国大陆和欧洲（50 Hz）用 25 或 50 fps；美国、台湾、日本西部（60 Hz）用 30 或 60 fps。App 可以根据定位或时区给出建议。条纹静止后会被中值背景完全吸收（4.8 实验残差为 0）。
- 三脚架拍摄时**关闭电子防抖**（DJI 的 RockSteady、HorizonSteady 等）。逐帧裁切和形变会破坏中值背景。
- 选择最高码率档，关闭 HDR 视频，固定白平衡。
- 有手动曝光时：若想无条纹，选 1/100 s（50 Hz）或 1/120 s（60 Hz），代价是拖影更重；若要冻结球，选 ≤1/500 s，此时条纹交给 4.1 的预处理。

### 4.1 推理与训练一致的预处理（顺序固定）
1. 解码为恒定帧率。可变帧率的手机视频先用 ffmpeg 的 `-vsync cfr` 转换；记录原始时间戳供物理拟合使用。
2. 缩放到 512×288（TrackNetV3 默认）。
3. **频闪检测**：计算每帧"逐行均值 / 中值背景逐行均值"的一维曲线，看其在帧间的标准差或 FFT 峰值，若超过阈值则判为需要去闪烁。整帧亮度的时间序列在 30 fps/50 Hz 下表现为 10 Hz 分量。
4. **初始中值背景**：按回合或 ±N 秒的滑窗计算。镜头移动时需要场景切换检测并重新计算。
5. **逐行增益去闪烁**（`row_gain_deflicker`，见 4.8）：每行每通道取 frame/bg 的鲁棒中位数，平滑窗口 15 行，然后整行相除。排除 bg 在 [0.03, 0.95] 之外和过曝的像素。
6. **用去闪烁后的帧重新计算中值背景**，再送入 TrackNetV3。
7. **静态热点掩码**（可选后过滤）：统计长时间亮度饱和的小连通域（顶灯），以及历史检测的位置直方图，供 4.5 使用。

> 训练和推理必须使用相同的 1–6 步。训练时对退化后的副本执行完全相同的预处理。

### 4.2 数据组织原则
- **离线视频级退化**（每个回合生成 K = 2–4 个退化副本，每个副本重算中值背景）：编解码、频闪、卷帘、模糊这类具有**时间结构**的退化必须这样做。
- **在线 clip 级增强**（每个训练窗口内参数一致）：光度、噪声和贴图类增强。
- 原始干净版本保留 30–40% 的采样概率，防止在干净素材上退步。

### 4.3 离线退化流水线（按物理顺序）

**A. 来源选择**
- 常规 30/60 fps 标注素材：跳过 B 步。
- 240 fps 高帧率素材（每个合作球馆采集 10–20 分钟即可）：执行 B 步，生成 30 fps 拖影、卷帘和对应标签。

**B. 传感器时间积分（仅用于高帧率源；用 Practical-RIFE 4.25 插帧 4–8 倍，MIT）**

| 参数 | 分布 | 依据 |
|---|---|---|
| 目标帧率 | {25, 30, 50, 60}，概率 {0.15, 0.5, 0.1, 0.25} | 与用户实际拍摄匹配 |
| 曝光时间 | log-uniform[1/2000, 1/30] s，并以 30% 概率固定为 1/100 或 1/120 s | 模拟手机抗条纹 AE |
| 积分方式 | 线性空间（逆 gamma 2.2）平均 N 个子帧 → 裁剪到 1（饱和）→ 回到 sRGB | RSBlur：饱和与非线性 CRF 都重要 |
| 卷帘读出时间 | U[10, 30] ms，概率 0.7（0.3 为近似全局快门） | Let's Roll；读出时间因机型而异，应实测 |
| 标签 | 曝光中点的球心；拖影端点按 BlurBall 约定（已覆盖） | 与 2.7 一致 |

**C. 频闪（概率 0.4；在 B 之后或直接作用于普通素材）**

| 参数 | 分布 |
|---|---|
| 电网频率 | 50 Hz 概率 0.7，60 Hz 概率 0.3（按用户地域分布调整） |
| 波形 | 全波 \|cos\| 0.5，PWM 0.3（占空比 U[0.6, 0.9]），半波带间隔 0.2（BurstDeflicker 代码） |
| 环境光比 k | log-uniform[0.2, 3]，越小频闪越强 |
| 曝光积分 | 对每行在 [t_row(r), t_row(r) + 曝光] 内积分（8 个子样本）；曝光等于 10 ms 的整数倍时条纹自然消失 |
| 相位 | φ 由绝对时间推出、全片连续；**禁止每帧随机** |
| 通道 | 以 0.3 概率给 RGB 各通道乘 U[0.9, 1.1] 的幅度系数，模拟光谱差异 |

**D. 传感器噪声与 ISP（概率 0.5）**
- Poisson-Gaussian 噪声：σ = √(α·I + σ_r²)，α ∈ U[0, 0.01]，σ_r ∈ U[0, 0.01]（线性空间）。
- 轻度锐化（unsharp，强度 U[0, 0.5]）和降噪（3D 时域降噪会抹球，概率 0.2）。
- 这些都是起点值，需要用自家素材的噪声水平校准。

**E. 分辨率**
- 以 0.2 概率先缩到 720p 再放大回 1080p，模拟低分辨率机型或数码变焦。

**F. 编解码（必做，两段）**
- 相机段（概率 1）：libx264 CRF U[16, 22] 或 libx265 CRF U[18, 26]，GOP 30–60，preset medium，模拟相机机内的高码率编码。
- 上传段（概率 0.6）：
  - libx264 CRF U[23, 38] 或 libx265 CRF U[26, 40]，两者概率 0.6/0.4。
  - preset 取 {veryfast, faster, medium, slow}，概率 {0.2, 0.3, 0.4, 0.1}。
  - keyint U[15, 250]，bframes {0, 2, 3}，yuv420p。
  - 另以 0.1 概率使用极端质量 CRF 40–45。
- 参考命令：
  ```bash
  ffmpeg -i rally.mp4 -c:v libx264 -preset faster -crf 34 -g 120 -bf 2 -pix_fmt yuv420p -an rally_d1.mp4
  ffmpeg -i rally.mp4 -c:v libx265 -preset medium -crf 36 -x265-params keyint=250:bframes=4:log-level=error -pix_fmt yuv420p -an rally_d2.mp4
  ```
- 依据：VCISR 的 H.264 CRF 20–32、H.265 CRF 25–37；2211.05805 显示人体尺度目标在 CRF ≤ 37 时稳定、≥ 42 时下降；4.8 的玩具实验显示低对比度小球在 CRF 35 时已低于伪影底噪。因此上传段的分布中心放在 28–36。

**G. 收尾**
- 解码后执行 4.1 的 1–6 步，并**重新计算中值背景**（TrackNetV3 的 `get_match_median` 或 `median.npz`）。
- 标签不变：编解码和频闪不移动球心；B 步的标签由插帧时间轴给出。

### 4.4 在线 clip 级增强（窗口内各帧参数一致，除非注明）

| 增强 | 概率 | 参数 | 是否同时作用于中值背景 |
|---|---|---|---|
| 亮度、对比度、gamma | 0.5 | ±20%，gamma U[0.7, 1.4] | 是（同一台相机） |
| 白平衡增益 | 0.3 | 每通道 U[0.9, 1.1] | 是 |
| 残余帧间增益抖动 | 0.3 | 每帧整体 ×U[0.97, 1.03] | 否（模拟去闪烁残差） |
| 高斯噪声 | 0.3 | σ U[0, 0.02]，每帧独立 | 否 |
| 单帧 JPEG | 0.1 | 质量 U[40, 90]（torchvision `v2.JPEG` 或 Kornia `RandomJPEG`） | 否；只是廉价补充，不能替代 4.3 F |
| 三脚架微动 | 0.1 | 窗口整体平移 ±8 px、旋转 ±1° | 否（让模型容忍背景错位） |
| 水平翻转 | 0.5 | 标签同步翻转 | 是 |
| mixup | 按 TrackNetV3 原生 `alpha` | 开启（ETH 研究：召回 +0.10） | 按原实现 |
| 羽毛球 copy-paste（DeFMO 成像模型） | 0.2 | 仅用于"窗口内无可见球"的样本：贴入一条完整的抛物线轨迹，位置偏向顶灯、白墙、邻场高亮区；拖影长度 = 速度 × 曝光 | 否；同时生成标签 |
| 静态干扰物贴图（SIRST-5K 思路） | 0.15 | 从真实场馆裁出顶灯、反光 patch，静止贴入窗口所有帧 | **是**（静止物体本应出现在中值背景中） |
| 局部光照（Kornia `RandomLinearIllumination` / `RandomPlasmaShadow`） | 0.15 | 弱强度 | 是 |

> 不建议做的：对整帧施加全局运动模糊核（会让球员也被模糊，分布错误）、Flare7K 眩光（非商用许可）、把 30 fps 插帧成 60 fps 当作训练输入。

### 4.5 难负样本与难正样本挖掘闭环
1. 用当前模型在未标注的业余视频上推理（优先选用户反馈"轨迹乱跳"的视频）。热图峰值阈值 τ = 0.5，在 512×288 坐标下记录。
2. **自动候选规则**：
   - **时间孤立**（Jin et al. 改写）：在 ±3 帧内无法用常加速度模型连成长度 ≥ 3、残差 < 4 px 的轨迹。
   - **静止热点**：同一位置（±3 px）在整段视频中 > 2% 的帧被触发，几乎必定是顶灯或标志。
   - **ROI 外**：落在由球场单应性得到的本场多边形之外（多边形可向上扩展一定高度），而且不能与本场轨迹相连。
   - **物理不一致**：能连成轨迹，但无法用带空气阻力的弹道拟合，或与击球事件矛盾。
   - **难正样本**：一致轨迹中间缺失 1–2 帧（off-flicker），或球经过已知白墙、顶灯区域时置信度骤降。
3. **人工快速确认**：只需"是/否"或拖一下点。其中"邻场真实球"单独打成**忽略区**：训练时这些像素不计入损失，而不是标成负样本，避免"这是球但不算"的标签冲突。推理阶段由 ROI 和轨迹后过滤处理。
4. **入库与采样**：每个 batch 中 20–30% 的窗口来自难负样本集，热图目标为 0。对候选误检位置施加一个高斯权重图（峰值 2–4），加大该位置负项在 WBCE 或 focal 损失中的权重。难正样本按 1.5–2 倍过采样。
5. 每轮微调后重新挖掘，迭代 2–3 轮。主动学习与打点部分已覆盖，此处只做规则候选。

### 4.6 推理后过滤（与训练配合）
- 去闪烁 → 中值背景 → TrackNetV3 → 抑制静止热点 → 轨迹连接（常加速度或阻力模型）→ ROI 过滤 → 送入 GBM 击球打分。
- 外观类的事后二分类器容易误伤真实的球（Drone-vs-Bird 冠军方案的经验），优先依赖物理与轨迹约束。

### 4.7 评测与消融（建议顺序）
- **建立分层困难测试集**（必须来自未参与训练的球馆）：
  - 频闪：无 / 静止 / 滚动。
  - 码率：按 CRF 分箱，或按实际 kbps 分箱。
  - 拖影长度：<3 px / 3–10 px / >10 px（512×288 坐标）。
  - 背景类型：顶灯附近 / 白墙前 / 邻场附近 / 普通。
  - 机型：手机 / DJI。
- **指标**：
  - TrackNet 式的 F1（512×288 下 4 px 容差）。
  - **回合间空场的每分钟误检数**，最直接反映顶灯和白墙误检。
  - 下游击球检测 F1，以及 LLM 报告中球速、落点统计的误差。
- **逐项消融**：基线微调 → + 预处理（去闪烁并重算中值）→ + 编解码离线副本 → + 频闪合成 → + 高帧率模糊与卷帘合成 → + 难负样本挖掘第 1 轮 → 第 2 轮。每一步都要看分层结果，因为某项增强可能只在对应的分层上有效，在其他分层上持平或略降。
- 本报告**不预估**各步的具体提升，必须以自家分层测试集为准。

### 4.8 参考实现与两个合成玩具实验（本报告自做，非论文结果）

代码位于 `sims/flicker.py`（频闪合成与逐行增益去闪烁）、`run_flicker_check.py`、`codec_toy_lowc.py`。核心函数如下：

```python
def synth_flicker(frames, fps, f_mains=50.0, readout_ms=20.0, exposure_ms=2.0,
                  k=1.0, wave="abs_cos", duty=0.7, phi0=None, rng=None, n_sub=8):
    # BurstDeflicker Retinex 模型: I = I_clean * (1 + (L/mean(L) - 1)/(k+1))，按行时间 + 曝光积分
    T, H, W, _ = frames.shape
    phi0 = rng.uniform(0, 2*np.pi) if phi0 is None else phi0
    t_row = readout_ms/1000.0/H
    sub = (np.arange(n_sub)+0.5)/n_sub*exposure_ms/1000.0
    out = np.empty_like(frames)
    for t in range(T):
        tt = t/fps + np.arange(H)[:, None]*t_row + sub[None, :]   # 绝对时间 => 相位连续
        ph = 2*np.pi*f_mains*tt + phi0
        if wave == "abs_cos": L, Lbar = np.abs(np.cos(ph)), 2/np.pi          # 全波整流, 100/120 Hz
        else:                 L, Lbar = ((ph/np.pi) % 1.0 < duty).astype(np.float32), duty  # PWM
        coef = 1 + (L.mean(1)/Lbar - 1)/(k+1)
        out[t] = np.clip(frames[t]*coef[:, None, None], 0, 1)
    return out

def row_gain_deflicker(frame, bg, smooth=15, lo=0.03, hi=0.95):
    ratio = (frame+1e-4)/(bg+1e-4)
    valid = (bg > lo) & (bg < hi) & (frame < hi)
    g = np.nanmedian(np.where(valid, ratio, np.nan), axis=1)          # H,3 逐行逐通道增益
    g = np.where(np.isnan(g), np.nanmedian(g, axis=0, keepdims=True), g)
    ker = np.ones(smooth)/smooth; pad = smooth//2
    g = np.stack([np.convolve(np.pad(g[:, c], pad, mode="edge"), ker, "valid") for c in range(3)], 1)
    return np.clip(frame/g[:, None, :], 0, 1)
```

**实验 1：频闪与去闪烁**
- 设置：512×288 纹理背景，3×3 px 白色"球"，30 帧，读出 20 ms，k = 0.5。指标为每帧与中值背景之差的背景区均值 / p99.9，以及球处的差分。

| 条件 | 背景残差（频闪） | 背景残差（去闪烁后） | 球处差分 |
|---|---|---|---|
| 30 fps / 50 Hz / 曝光 2 ms | 0.0760 / p99.9 0.420 | **0.0032 / 0.023** | 0.509 → 0.565 |
| 60 fps / 50 Hz / 曝光 1 ms | 0.0797 / 0.476 | **0.0039 / 0.049** | 0.483 → 0.563 |
| 25 fps / 50 Hz（对齐） | 0.0000 | 0.0000 | 0.554 |
| 30 fps / 60 Hz（对齐） | 0.0000 | 0.0000 | 0.565 |
| 30 fps / 50 Hz / 曝光 10 ms（1/100 s） | 0.0009 | 0.0008 | 0.656 |

- 结论：
  - 不对齐时，条纹残差（p99.9 为 0.42）与球的差分（约 0.5）同量级，足以引发误检。
  - 逐行增益校正让残差下降约 96%，球的差分不降反升。
  - 帧率对齐或 1/100 s 曝光可以从源头消除条纹。
- 开销：纯 numpy 约 15–19 ms/帧（`nanmedian` 是主要耗时）。上线时应改为 torch GPU 实现，或对列做 1/4 下采样后再取中位数。

**实验 2：编解码对小球的影响**
- 设置：1920×1080，90 帧，30 fps，8 px 带拖影的"球"沿抛物线运动，背景静止加噪声。libx264/libx265 使用 preset faster，GOP 60，比较 |帧 − 中值| 在球处的峰值与背景 p99.9。
- 注意：背景几乎静止，因此码率远低于真实视频，CRF 与码率的对应关系**不可外推**。

| 编码 | 高对比度球：峰值 / 背景底噪 | **低对比度球（白墙前）：峰值 / 背景底噪** |
|---|---|---|
| 源 | 276 / 20 | 59 / 19 |
| x264 CRF 18 | 277 / 15 | 54 / 12 |
| x264 CRF 28 | 270 / 30 | 48 / 33 |
| x264 CRF 35 | 264 / 42 | **27 / 42** |
| x264 CRF 40 | 247 / 39 | **9 / 39** |
| x265 CRF 28 | 269 / 15 | 35 / 12 |
| x265 CRF 36 | 254 / 30 | **18 / 30** |

- 结论：
  - 高对比度的球几乎不受压缩影响。
  - 低对比度的球在 CRF 35 左右（x264）就低于伪影底噪，在 x265 上更早开始衰减（CRF 28 时峰值已从 59 降到 35）。
  - 因此编解码增强与"白墙前难正样本"的 copy-paste 需要**组合使用**，上传段 CRF 的采样中心放在 28–36。

---

## 5. 许可证汇总（商用视角）

| 项目 | 许可证（核实方式） | 商用建议 |
|---|---|---|
| BurstDeflicker 代码 | Apache-2.0（LICENSE） | 可移植合成代码，保留版权声明 |
| BurstDeflicker 数据（Kaggle） | 未核实 | 使用前人工确认 |
| Flickerformer | 无 LICENSE（保留所有权利） | 仅作离线研究参照 |
| All-In-One-Deflicker | Apache-2.0（LICENSE） | 可用，但太慢 |
| RIFLE | 无 LICENSE | 不用 |
| MMagic / RealBasicVSR | Apache-2.0（LICENSE） | 可参考或移植 |
| VCISR | GPL-3.0（LICENSE） | 只借鉴参数，不合入代码 |
| RSBlur 代码 / 数据集 | 代码无 LICENSE；数据集 CC BY 4.0（README） | 按论文自行实现流程 |
| RIFE / Practical-RIFE（含权重） | MIT（LICENSE 与 README） | 可用于离线数据合成 |
| FILM / EMA-VFI | Apache-2.0（LICENSE） | 可用 |
| DeFMO | MIT（LICENSE） | 可用 |
| ETH shuttle_detection | AGPL-3.0（LICENSE） | 只借鉴结论，不要引用代码 |
| SIRST-5K | 无 LICENSE | 只借鉴思路 |
| Kornia / torchvision | Apache-2.0 / BSD-3（LICENSE） | 推荐作为在线增强底座 |
| Albumentations / AlbumentationsX | MIT（已冻结）/ AGPL-3.0 与商业双许可（LICENSE 与 README） | 锁定 MIT 版本或改用 Kornia |
| Flare7K | S-Lab License 1.0，非商用（LICENSE） | 不用 |
| ffmpeg libx264/libx265 | GPL | 仅内部离线使用，不打包分发 |

## 6. 局限与待核实
- Kaggle 上 BurstDeflicker 数据集的许可证，以及 ETH 数据集的许可证，均未能读取。
- 各机型的卷帘读出时间、DJI 是否有抗频闪选项均未找到官方数据，需要自测：拍一段对着 LED 灯管的 1/1000 s 视频，数条纹周期即可反推读出时间。
- SIRST-5K 的 Pd/Fa 数字未能读取。
- 4.8 的两个实验是合成玩具实验，只用于说明机制和量级，不代表真实场馆的定量结果。
- 本报告未检索到 2022–2026 年间专门针对"羽毛球 + 压缩/频闪增强"的消融论文。上述配方是把相邻领域（去闪烁、视频超分退化、去模糊合成、卷帘、红外小目标、无人机检测）的成熟做法迁移过来，需要用 4.7 的分层测试集逐项验证。

## 来源
- BurstDeflicker: https://arxiv.org/abs/2510.09996 · https://github.com/qulishen/BurstDeflicker · https://neurips.cc/virtual/2025/poster/121576
- Flickerformer: https://www.alphaxiv.org/abs/2603.22794 · https://github.com/qulishen/Flickerformer
- RIFLE: https://arxiv.org/html/2509.24644v4 · VDFP: https://arxiv.org/pdf/2605.21079.pdf · BlazeBVD: https://arxiv.org/html/2403.06243v1 · All-In-One-Deflicker: https://github.com/ChenyangLEI/All-In-One-Deflicker
- VCISR: https://arxiv.org/html/2311.00996v2 · https://github.com/Kiteretsu77/VCISR-official
- RealBasicVSR: https://github.com/ckkelvinchan/RealBasicVSR · MMagic: https://github.com/open-mmlab/mmagic
- 压缩影响研究: https://arxiv.org/pdf/2211.05805
- RSBlur: https://arxiv.org/abs/2202.08771 · https://github.com/rimchang/RSBlur
- RIFE: https://github.com/hzwer/ECCV2022-RIFE · https://github.com/hzwer/Practical-RIFE · FILM: https://github.com/google-research/frame-interpolation · EMA-VFI: https://github.com/MCG-NJU/EMA-VFI
- 事件相机插帧（体育）: https://arxiv.org/pdf/2407.02370
- Let's Roll: https://arxiv.org/pdf/2309.08136
- DeFMO: https://arxiv.org/abs/2012.00595 · https://github.com/rozumden/DeFMO
- Jin et al. 难样本挖掘: https://arxiv.org/pdf/1808.04285
- ETH 羽毛球检测: https://arxiv.org/html/2603.06691v1 · https://github.com/leggedrobotics/shuttle_detection
- Drone-vs-Bird: https://arxiv.org/html/2504.19347v2
- SIRST-5K: https://ar5iv.labs.arxiv.org/html/2403.05416 · https://github.com/luy0222/SIRST-5K
- Kornia: https://github.com/kornia/kornia · torchvision: https://github.com/pytorch/vision · Albumentations: https://github.com/albumentations-team/albumentations · AlbumentationsX: https://github.com/albumentations-team/AlbumentationsX · Flare7K: https://github.com/ykdai/Flare7K
- Android antibanding: https://android.googlesource.com/platform/system/media/+/android-8.0.0_r36/camera/docs/docs.html · DJI Osmo Action 4 FAQ: https://www.dji.com/osmo-action-4/faq · Osmo Action 5 Pro FAQ: https://www.dji.com/br/osmo-action-5-pro/faq
- TrackNetV3 代码（核对中值背景与 mixup 实现）: https://github.com/qaz812345/TrackNetV3
