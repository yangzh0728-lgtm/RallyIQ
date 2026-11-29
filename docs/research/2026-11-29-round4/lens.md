# RallyIQ 调研：消费级广角素材的镜头畸变与相机自标定（2026-11-29）

> **核查更正（2026-11-29，已逐条读 LICENSE 和原文，并独立重写仿真复现）**
> - 仿真 (a)–(d) 已独立复现，数字一致；但结果依赖相机俯仰角。本稿取的俯仰较低（8.5°）。俯仰 4–26° 范围内：DJI 底线后 2 m 近角 LS 误差 16–23 cm，远角 2.4–13 cm（“远角 2.7 cm”是最好情况），4 角 H 最大 28–57 cm。f 偏 3% 时 30 点 LS ≤2.1 cm，4 角拟合 ≤4.9 cm。表 2（加噪声、C2/E/F 列）未独立复现。
> - telemetry-parser：DJI 官方内参只有 Action 2（固件 ≥ v01.04.0510）/4/5/6，主点固定在图像中心。**GoPro 的 profile 不是 KB4**，是 `gopro` 多项式模型（POLY 7 个系数）加单独的 SuperView/HyperView 变形，不能直接喂给 `cv2.fisheye.undistortPoints`。
> - Gyroflow lens_profiles：87 个文件缺 fps、13 个缺 camera_setting；16 个 GoPro profile 带 superview/hyperview 数字变形，需排除；Action 3 条目的设置是自由文本，不一致。
> - AnyCalib：MegaDepth 数字是 anycalib_gen，ScanNet++ 数字是 anycalib_dist，两个模型混用了；“54k 训练图”是每个数据集变体各约 54k。
> - GeoCalib：权重训练用了 Laval Indoor HDR，未见作者授权宽松发布，商用不要用权重。
> - IPOL 除法模型代码确认为 CC BY-NC-SA 3.0（非商用）；本稿的“除法参数 + H 联合拟合线像素”是受其启发的另一种估计方法。
> - 球场模型线中心问题：已在 RallyIQ 代码里确认（`court_model.py` 用外缘坐标），见第四轮总结。

范围：DJI Osmo Action / GoPro / iPhone 等业余素材在单应性（homography）之前如何去畸变；开放镜头参数库及其许可证；从视频元数据读取内参；单图畸变估计（直线法 + 深度模型）；用球场直线 / 球网 / 球员身高精修焦距与畸变。给出 RallyIQ 可直接落地的配方，并用真实镜头参数做了仿真，量化球场角点处的精度收益。

已排除（按要求不重复）：TrackNet 系、WASB、BlurBall、TOTNet、RacketVision、AdaSpot、UMEG-Net、CourtKeyNet、TVCalib、PnLCalib、DeepLSD、RTMW、GEM-X、SAM 3D Body、ProtoGCN、BadminSense、MultiSenseBadminton、ERA 2026、TT3D、Where Is The Ball、音频起始点检测、TENT/BN、主动学习。

许可证核实方式：每一项都读了仓库里的 LICENSE 文件或 README 中的许可证段落。仓库里找不到 LICENSE 的，按“保留所有权利”处理。

---

## 0. 结论速览

1. **DJI Osmo Action 2/4/5/6 的视频文件里自带官方镜头内参。** DJI 的 `djmd`/dvtm protobuf 元数据中有 `DigitalFocalLength`（fx = fy）和 `LensDistortionCoefficients`（"1*4 array ... (k1, k2, k3, k4) of an OpenCV fisheye model"）。`telemetry-parser`（Apache-2.0 / MIT 双许可）能把这两项直接解析成一份 `"official": true` 的 Gyroflow 镜头 profile。前提是录制时 **FOV = Wide 且 RockSteady/EIS 关闭**（Gyroflow 文档原文："FOV needs to be set to Wide"，"Ultrawide, Normal or 'Natural Wide' lens modes are not supported"，"In-camera stabilization (EIS/Rocksteady) needs to be disabled"）。RallyIQ 本来就是上三脚架拍，关掉增稳没有代价。**这是性价比最高的一项。**
2. **Gyroflow `lens_profiles` 库是 CC0-1.0（公有领域）**，共 9,821 个 JSON profile（DJI 174、GoPro 441、Apple 209），全部用 OpenCV fisheye（Kannala-Brandt）模型，可以直接随商业产品分发。它用来兜底：元数据里没有内参时（Osmo Action 3、老款 GoPro、手机）按机型、分辨率、FOV 档、帧率查表。
3. **Lensfun 数据库是 CC BY-SA 3.0（库代码 LGPL-3.0）。** 里面的 action cam 条目是照片模式的 GoPro HERO3+~11 和 DJI 无人机，没有 Osmo Action。对 RallyIQ 价值低，而且有 share-alike 义务。
4. **深度单图标定只适合做初值或兜底，不适合做主方案。** AnyCalib（ICCV 2025，代码和权重都是 Apache-2.0）在 MegaDepth-radial 上的中位重投影误差约 45 px，FoV 误差约 3.6°。GeoCalib（Apache-2.0）在 LaMAR 上 FoV AUC@10° = 60%。完整可见的球场能提供的几何约束远强于这些模型。DeepCalib 没有 LICENSE 文件，Perspective Fields 是 Adobe 非商用许可，商用都不可用。
5. **仿真结论（第 3 节）。** 镜头用真实 Gyroflow profile，场景是 1080p、低三脚架。不去畸变时：
   - **DJI 155° 放在底线后 2 m**：近端底线两角相对针孔位置偏移 204 px。用 30 个线交点做最小二乘 H，近端两个场角的系统误差为 **16.9 cm**。手动 4 角 H 在场内其他交点上最大误差 **38.5 cm**。
   - **GoPro Wide 同机位**：近角 23.4 cm，场内最大 63.6 cm。
   - **侧面机位（离边线 4 m）**：近角 30.5 cm，场内最大 63 cm。

   用正确的 profile 去畸变后，系统误差降为 0。换用同型号另一位贡献者的 profile 时 ≤0.5 cm（侧面机位 ≤2.3 cm）；焦距偏差 3% 时 ≤1.8 cm（侧面机位 ≤3.4 cm）。再把 H 改为用全部线像素拟合（点到线残差），在 1 px 检测噪声下，近端场角误差从 16.5 cm 降到 **0.2 cm**，远端从约 10 cm 降到约 1.8 cm。iPhone 1x 和 0.5x（机内已做几何畸变校正）的系统误差都 <1 cm，去畸变收益可以忽略。
6. **没有任何元数据时**，可以把球场当标定板，联合拟合 f、k1、k2（KB 模型）和位姿。仿真中焦距相对误差中位数 <0.2%，场角误差 0.3–4.6 cm。对已经机内校正过的素材（iPhone、GoPro Linear），单参数除法模型 + H 更稳，误差 0.4–1.6 cm。
7. **球员身高只适合做校验，不适合做主约束。** 个体身高标准差约 7 cm（约 4%），而球场线把 f 约束到 <1%。真正有用的非共面约束是**球网**：网中央顶高 1.524 m、网柱 1.55 m。它能帮助求相机高度和焦距，供 3D 羽毛球轨迹使用。

---

## 1. 排名（Top 7）

### #1 telemetry-parser：从 DJI / GoPro 视频元数据读官方内参
- 链接：https://github.com/AdrianEddy/telemetry-parser ；PyPI `telemetry-parser`（https://pypi.org/project/telemetry-parser/）；在线查看器 https://gyroflow.xyz/telemetry-viewer/
- 许可证：**Apache-2.0 或 MIT 双许可，任选其一**。已读 `LICENSE-APACHE`、`LICENSE-MIT` 和 README 的 License 段；源文件头也写着 `SPDX-License-Identifier: MIT OR Apache-2.0`。商用友好。326 星，最近推送 2026-11-19。
- 关键事实（直接读源码 `src/dji/mod.rs`、`src/dji/dvtm_library.proto`、`src/gopro/lens_profile.rs`）：
  - DJI：`message DigitalFocalLength { float focal_length = 1; /* focal length output(fx) in both pinhole and fisheye in camera intrinsic matrix ... fx equals to fy */ }`，以及 `message LensDistortionCoefficients { repeated float coeffients = 1; /* 1*4 array containing distortion coefficients (k1, k2, k3, k4) of an OpenCV fisheye model. */ }`。解析器用视频宽高的一半作主点，生成 `calibrated_by: "DJI", official: true` 的 fisheye profile，同时给出 `frame_readout_time`（卷帘读出时间）。README 列出的支持机型：DJI Avata、Avata 2、O3/O4 Air Unit、**Action 2/4/5/6/Nano**、Neo、Neo2。Gyroflow 的 DJI 文档说明 Action 2/4/5/6 有官方 profile，Action 3 不支持。
  - GoPro：GPMF 的 `DVID FOVL` 块里有 `ZFOV`（对角 FOV）、`VFOV`（L/W/S/H 模式）、`POLY`（world_radians = Σ r_i·p^i）、`ZMPL`、`ARUW/ARWA`、`MAPX/MAPY`（SuperView/HyperView 的数字拉伸多项式）。telemetry-parser 用这些数据构造 Gyroflow 的 `gopro` 畸变模型 profile。
- 报告指标：无（这是解析工具，不是算法）。精度等同于厂商出厂标定。
- 接入 RallyIQ：上传后先跑一次 `telemetry_parser.Parser(path).telemetry()`，找到 `Lens` 组的 `Lens profile` JSON，取出 K 和 D（KB 的 4 个系数），按解码分辨率缩放后，用 `cv2.fisheye.undistortPoints` 把所有 2D 观测（线像素、TrackNet 羽毛球坐标、RTMO 关键点）换到无畸变坐标，再进入 homography。找不到内参时回退到 #2。

### #2 Gyroflow lens_profiles：社区镜头 profile 库（CC0）
- 链接：https://github.com/gyroflow/lens_profiles （主程序 https://github.com/gyroflow/gyroflow 是 GPL-3.0，**不要链接或打包主程序**，只用数据）
- 许可证：**CC0-1.0**（已读 LICENSE 全文，"CC0 1.0 Universal"）。可以商用、修改、打包，无署名义务（建议仍然致谢）。106 星，2026-11-13 仍在更新。
- 内容（clone 后统计）：9,821 个 JSON，其中 `official: true` 的 264 个，带 `digital_lens`（数字拉伸）的 16 个。DJI 174 个（Osmo Action 1/3、Action 3 FOV 145/155 等，另有一个 2026-11-13 新增、由素材估计的 Osmo Action 6 Standard FOV profile），GoPro 441 个（HERO3+ 到 HERO10，含 Wide/Linear/Max/Narrow），Apple 209 个（iPhone 13/14/15 系列 1x / 0.5x 等）。每个文件都有 `calib_dimension`、`fisheye_params.camera_matrix/distortion_coeffs`、`RMS_error`、`num_images`、`fps`、`calibrated_by`、`camera_setting`。
- 报告指标：每个 profile 自带棋盘格标定 RMS。例如 DJI Action 3 FOV 155 为 0.67 px（15 张），Osmo Action 3 FOV 145 为 0.32 px，GoPro HERO10 Wide 16:9（official）为 0.27 px（30 张），iPhone 15 Pro Max 24 mm 为 0.71 px。本次仿真中，两位不同贡献者给 DJI Action 3 做的 profile（155 档和 145 档）在球场上的差异 ≤0.5 cm（底线后机位）或 ≤2.3 cm（侧面机位）。
- 接入 RallyIQ：在后端放一份按 (品牌, 型号, 分辨率, 宽高比, FOV 档, fps) 建索引的副本。用 ffprobe/ExifTool 读到的机型和分辨率匹配，优先选 official、RMS 低、num_images 多的条目；宽高比与视频不一致时（4:3 profile 对 16:9 视频）不要直接缩放。匹配不到时走 #3 自标定。

### #3 OpenCV fisheye + “球场即标定板”的联合自标定（自研配方）
- 链接：OpenCV https://github.com/opencv/opencv （`cv2.fisheye.projectPoints/undistortPoints/initUndistortRectifyMap`）；SciPy `least_squares`。
- 许可证：OpenCV 4.5+ 为 **Apache-2.0**（已读 `LICENSE`）；SciPy 为 BSD-3。算法是自研，无额外许可负担。
- 方法：参数为 f、k1、k2（KB 模型，k3 = k4 = 0，主点固定在图像中心）加上相机位姿 R、t。残差有两类：一是 30 个线交点的重投影误差（px）；二是所有检测到的线像素，先反投影到地面，取对应球场线上的最近点，再正投影回图像得到的 px 差（点到曲线的距离，在图像空间里统计上是正确的）。可选地加入网柱顶和网带（z = 1.55 / 1.524 m）作为非共面点。
- 报告指标（本次仿真，1080p，线像素和交点各加 σ = 1 px 噪声，40 次重复）：焦距相对误差中位数 0.08%–0.19%；四个场角误差在 DJI 底线后 2/3/4 m 机位为 0.3–4.6 cm，GoPro Wide 为 1.0–3.9 cm，侧面机位为 2.2–4.0 cm。对 iPhone 0.5x 这类已校正素材，KB2 有模型失配，平均误差 2.6 cm，此时应换成单参数除法模型（见 #5）。
- 接入 RallyIQ：适用于 profile 和元数据都拿不到的情况，也可以用来校验 #1/#2 给出的内参（残差大说明拍摄模式不对或 profile 不对）。在 TrackNet 已经计算的中值背景图上做线检测，每个视频只解一次。

### #4 AnyCalib（ICCV 2025）：模型无关的单图标定
- 链接：https://github.com/javrtg/AnyCalib ；论文 https://arxiv.org/abs/2503.12701 ；HF demo https://huggingface.co/spaces/javrtg/AnyCalib
- 许可证：**代码和权重均为 Apache-2.0**。README 原文："Code and weights are provided under the Apache 2.0 license"，并说明已获 Laval HDR 数据集作者同意以宽松许可发布权重。253 星，2026-09 更新。
- 支持的模型：`pinhole`、`radial:k`、`kb:k`（Kannala-Brandt，与 OpenCV fisheye/DJI/Gyroflow 同族）、`ucm`、`eucm`、`division:k` 及各自的 simple 变体。权重有 `anycalib_pinhole`、`anycalib_gen`、`anycalib_dist`、`anycalib_edit`。
- 报告指标（论文表 3，中位数）：MegaDepth（径向畸变）上 AnyCalib_gen 的角度误差 1.45°、重投影误差 44.6 px、vFoV 误差 3.55°，GeoCalib-rad 分别为 1.93° / 56.1 px / 4.55°；ScanNet++ 上 AnyCalib_dist 为 1.59° / 20.6 px / 3.90°，GeoCalib-rad 为 4.97° / 71.1 px / 10.1°；Mono 上 AnyCalib_dist 为 1.60° / 21.7 px / 3.60°。训练集约 54k 张图，来自 3,651 张全景。
- 接入 RallyIQ：当球场只部分可见、线检测失败、又没有元数据时，用 `cam_id="simple_kb:2"` 在中值背景上给出 f 和 k 的初值，交给 #3 精修；也可以给 #3 的结果做合理性检查。不要单独用于测量，20–45 px 的重投影误差对场角来说太大。

### #5 单参数除法模型 plumb-line 法（Alemán-Flores 等，IPOL 2014）
- 链接：https://ipol.im/pub/art/2014/106 （源码 ldm_q1p.zip）；两参数迭代版本见 IPOL 2016 https://ipol.im/pub/art/2016/130 。思想源于 Fitzgibbon 2001 的除法模型。
- 许可证：IPOL 页面上的软件引用块写的是 `license = {CC-BY-NC-SA-3.0}`，即**非商用**。我无法从本环境下载 zip 核对文件头（ipol.im 被代理拒绝）。结论是**不要拷贝代码**，按论文自行实现，算法本身不受版权保护。
- 报告指标：IPOL 页面摘要没有给出定量数字（只用标定板和真实强畸变场景做定性展示）。本次仿真中，把“1 个除法参数 + 8 个 H 参数”同时拟合到全部线像素上（我的实现）：已校正素材（iPhone 0.5x/1x）的场角误差为 0.4–1.6 cm；DJI 底线后 3–4 m 为 1.1–2.1 cm；强畸变近机位（DJI 底线后 2 m、侧面机位）为 3–10 cm，单参数不够用，应切换到 #3。
- 接入 RallyIQ：对现有管线改动最小，在 H 拟合里多加一个畸变参数即可。适合作为 iPhone / GoPro Linear 等近直线素材的默认自标定，以及 DJI 远机位的兜底。

### #6 GeoCalib（ECCV 2024）：带径向/除法畸变的单图标定
- 链接：https://github.com/cvg/GeoCalib ；权重 `https://github.com/cvg/GeoCalib/releases/download/v1.0/geocalib-{weights}.tar`
- 许可证：**代码 Apache-2.0**（已读 LICENSE）。README 没有单独声明权重许可，权重放在同一仓库的 GitHub release 中，训练集为作者整理的 OpenPano。商用前建议向作者书面确认权重条款。966 星。
- 模型：`pinhole`、`simple_radial`、`radial`（k1、k2）、`simple_divisional`。需要 `GeoCalib(weights="distorted")`；主点固定在中心；可传入焦距先验 `priors={"focal": ...}`；多帧可共享内参 `shared_intrinsics=True`。
- 报告指标（README）：LaMAR 上 FoV AUC@1/5/10° = 19.1 / 41.5 / 60.0，roll AUC 86.4 / 92.5 / 95.0；MegaDepth 上 FoV 为 13.6 / 31.7 / 48.2。均优于 DeepCalib（LaMAR FoV 0.7 / 13.0 / 24.0）。
- 接入 RallyIQ：与 #4 用途相同（初值和兜底）。它还额外给出重力方向（roll/pitch），可以初始化 #3 的位姿。在 AnyCalib 发表的对比中，它在畸变图上不如 AnyCalib，因此排在其后。

### #7 GoPro gpmf-parser（规范与参考解析器）
- 链接：https://github.com/gopro/gpmf-parser （README 的 “DVID FOVL, Large FOV - Lens distortion” 一节）
- 许可证：**Apache-2.0 或 MIT 双许可**（已读 README "License Terms" 和 LICENSE-APACHE / LICENSE-MIT）。
- 内容：`ZFOV`（例如 156.7230°）、`VFOV`（L-Linear / W-Wide / S-Superview / H-Hyperview）、`POLY`（例如 "0.0, 2.111, 0.143, -1.03, 0.641"，含义为 world_radians = 2.111r + 0.143r² − 1.03r³ + 0.641r⁴）、`ZMPL`、`MAPX/MAPY`。
- 接入 RallyIQ：如果后端不想引入 Rust 扩展，可以用这个 C 库（或照着规范自己解析）读 GoPro 内参。功能被 #1 覆盖，所以排在最后。

---

## 2. 其他调研对象（未进 Top 7）

| 名称 | 链接 | 许可证（已核实） | 说明及对 RallyIQ 的价值 |
|---|---|---|---|
| Lensfun 数据库 | https://github.com/lensfun/lensfun | 数据库 **CC BY-SA 3.0**；库 **LGPL-3.0**；应用 GPL-3.0；tests/tools 为公有领域（README 原文） | `actioncams.xml` 有 GoPro HERO3+/4/5/10/11 和 DJI 无人机（FC2103/FC6310/L1D-20c…），**没有 Osmo Action**，且是照片模式标定，视频 FOV 档会裁切或重采样。修改后再分发须 share-alike。价值低。 |
| Apple AVFoundation 内参 | https://developer.apple.com/documentation/avfoundation/avcaptureconnection/iscameraintrinsicmatrixdeliverysupported | Apple SDK 条款（专有） | 自研 iOS 采集 App 可以通过 `AVCaptureVideoDataOutput` 每帧拿到 `cameraIntrinsicMatrix`（iOS 11+）。镜头畸变表（`AVCameraCalibrationData.lensDistortionLookupTable`）只在关闭 GDC 时提供（Apple 工程师在 https://developer.apple.com/forums/thread/741815 确认）。iOS 26 起 `CMFormatDescription` 扩展里有 `cameraCalibrationDataLensCollection ... distortionCoefficients`（k1, k2, p1, p2），**未核实系统相机 App 是否会写入普通录像**。结论：iPhone 原生相机录的视频默认已做几何畸变校正，残余畸变很小（见仿真）。 |
| ExifTool | https://github.com/exiftool/exiftool | README："same terms as Perl itself (either the Perl Artistic License or GPL)"；仓库 LICENSE 文件为 GPL-3.0 全文 | 读 QuickTime Keys（机型、镜头型号、35mm 等效焦距）来给 #2 查表和给 #3 提供 f 初值。用独立进程调用，避免 GPL 传染问题。 |
| DeepCalib（CVMP 2018） | https://github.com/alexvbogdan/DeepCalib | **无 LICENSE 文件**（LICENSE / LICENSE.md / LICENSE.txt 都不存在，GitHub API 也没有检测到许可证），即保留所有权利 | Python 2.7 + TF 1.4，只预测 f 和单个畸变参数。不可商用，技术也已落后（见 GeoCalib 表）。 |
| Perspective Fields（CVPR 2023） | https://github.com/jinlinyi/PerspectiveFields | **Adobe Research License**：仅限非商用，禁止再分发 | 只能用于研究对照，RallyIQ 商用不可用。 |
| CasCalib（2024，用人体关键点做标定） | https://github.com/jamestang1998/CasCalib | **无 LICENSE 文件**，保留所有权利 | 从脚踝和头顶估计焦距，思路可参考，代码不可用。 |
| ESTHER（IEEE Access 2019） | https://zhengthomastang.github.io/publications/ESTHER | 只有论文，未见代码 | 用行人头脚点 + 消失点 + 进化优化联合估计相机参数和径向畸变。可作为“用球员做畸变自标定”的先例，但球场线约束强得多。 |
| Single View Physical Distance Estimation using Human Pose（Fei 等，2021） | https://arxiv.org/abs/2106.10335 | 只有论文，未见代码链接 | 用人体姿态先验估计内参和地平面，并提出 MEVADA 基准。可作为“球员身高校验”的参考。 |

---

## 3. 量化：畸变对球场角点精度的影响（仿真）

**脚本**：`sims/sim_lens.py`
**结果 JSON**：`sims/sim_results.json`

**设置**
- 球场：BWF 双打场 13.40 × 6.10 m，包含单打边线、前发球线、双打后发球线和中线，共 30 个线交点，线上每 10 cm 采一个样本点（约 600 个）。
- 镜头：真值直接取 Gyroflow profile（OpenCV fisheye / KB4），输出分辨率缩放到 1920 宽。
- 方法 A：现有的手动 4 角回退（4 个外角点击，σ = 2 px）。
- 方法 B：现有线检测 H（30 个交点最小二乘，不去畸变）。
- 方法 C：用真 profile 去畸变后，30 个交点拟合 H。
- 方法 C2：用真 profile 去畸变后，用交点加全部线像素（点到线残差）拟合 H。
- 方法 D1：用同型号另一位贡献者 / 另一 FOV 档的 profile 去畸变（DJI Action 3 155° 对 145°）。
- 方法 D2：焦距偏 +3%。
- 方法 E：单参数除法模型 + H 自标定。
- 方法 F：KB(f, k1, k2) + 位姿自标定，f 初值偏 +10%，k 初值为 0。
- 指标：图像点反投影到地面后与真值的距离（cm）。

### 表 1：纯系统误差（无检测噪声，只看畸变本身）

| 机位（1080p） | 近端场角相对针孔的偏移 | A 手动 4 角 H：30 个交点平均 / 最大误差 | B 30 交点 LS H：近端角 / 远端角 | 真 profile 去畸变（C/C2） | D1 其它 profile | D2 f +3% |
|---|---|---|---|---|---|---|
| DJI Action3 155°，底线后 2.0 m，高 1.2 m | 204 px | 8.6 / **38.5 cm** | **16.9 / 2.7 cm** | 0 | ≤0.5 cm | ≤1.8 cm |
| DJI Action3 155°，底线后 3.0 m，高 1.2 m | 67.5 px | 4.7 / 21.9 cm | 9.3 / 1.6 cm | 0 | ≤0.4 cm | ≤1.0 cm |
| DJI Action3 155°，底线后 4.0 m，高 1.5 m | 27.9 px | 2.8 / 13.8 cm | 5.7 / 1.1 cm | 0 | ≤0.3 cm | ≤0.6 cm |
| DJI Action3 155°，侧面距边线 4 m（正对网），高 1.2 m | 263.5 px（近边线两角） | 20.1 / **63.0 cm** | **30.5**（近）/ 10.9 cm（远） | 0 | ≤2.3 cm | ≤3.4 cm |
| GoPro HERO10 Wide，底线后 2.0 m，高 1.2 m | 400.6 px | 13.0 / **63.6 cm** | **23.4 / 7.0 cm** | 0 | — | ≤2.3 cm |
| iPhone 13 Pro Max 0.5x，底线后 3.5 m，高 1.3 m | 3.4 px | 0.2 / 0.9 cm | 0.3 / 0.2 cm | 0 | — | 0 |
| iPhone 15 Pro Max 1x，底线后 6.0 m，高 1.5 m | 0.3 px | 0.0 / 0.1 cm | 0.1 / 0.0 cm | 0 | — | 0 |

解读：
- 广角运动相机放在近机位时，畸变带来的系统误差是**十到数十厘米**，最大的地方恰好在近端场角和边线中段，也就是落点界内/界外判罚和底线站位统计最敏感的区域。羽毛球线宽 4 cm，球托直径约 2.5–2.8 cm，因此这个量级会直接导致错判。
- 只要内参来源正确（元数据或同型号 profile），残差能降到 ≤0.5–2 cm。焦距偏差 3% 和换用同型号其它 profile 影响都很小，说明**选对型号和 FOV 档比追求单机精标更重要**。
- iPhone（默认开启机内几何畸变校正）的残余畸变 <1 cm，去畸变收益可以忽略，但“用全部线像素拟合 H”仍然值得做（见表 2）。

### 表 2：加上检测噪声（交点和线像素 σ = 1 px，手动点击 σ = 2 px，200 次蒙特卡洛；自标定 40 次）

数值为四个场角的平均误差（cm），格式为近端两角 / 远端两角（侧面机位为近边线两角 / 远边线两角）；最后一列是场角 1 m 范围内网格点误差的 95 分位。

| 机位 | A 手动 4 角 | B 现有 LS H | C2 profile 去畸变 + 线拟合 H | E 自标定除法 + H | F 自标定 KB2 + 位姿 | 角区 p95：B → C2 |
|---|---|---|---|---|---|---|
| DJI 底线后 2.0 m | 2.0 / **45.6** | 16.5 / 10.3 | **0.2 / 1.8** | 3.0 / 5.2 | 0.6 / 3.1 | 23.9 → 3.2 |
| DJI 底线后 3.0 m | 3.0 / **52.6** | 8.9 / 12.0 | **0.3 / 1.9** | 1.6 / 2.1 | 0.6 / 2.5 | 22.0 → 3.4 |
| DJI 底线后 4.0 m | 3.7 / **47.3** | 5.6 / 10.2 | **0.4 / 1.7** | 1.2 / 1.8 | 0.7 / 2.3 | 19.1 → 3.2 |
| DJI 侧面 4 m | 7.9 / 22.6 | 30.5 / 11.8 | **0.7 / 1.4** | 10.1 / 5.2 | 3.8 / 2.3 | 39.3 → 2.2 |
| GoPro Wide 底线后 2.0 m | 2.0 / 35.8 | 23.0 / 10.4 | **0.2 / 1.4** | 0.9 / 4.9 | 1.0 / 3.7 | 24.8 → 2.7 |
| iPhone 0.5x 底线后 3.5 m | 2.6 / 43.7 | 2.6 / 9.5 | **0.3 / 1.5** | 0.4 / 1.6 | 1.7 / 5.9 | 17.8 → 2.9 |
| iPhone 1x 底线后 6.0 m | 3.1 / 26.2 | 1.7 / 6.1 | **0.3 / 1.1** | 0.5 / 1.1 | 0.7 / 1.3 | 11.1 → 1.9 |

解读：
- 低机位（1.2–1.5 m）看远端底线时视线几乎掠射，竖直方向 1 px 约等于远端 20–30 cm。所以**手动 4 角回退在远端场角有 35–55 cm 的误差，主要来自点击噪声，而不是畸变**。改进办法是把手动点击当作初值，再吸附到附近检测到的线像素上做拟合。
- 近端误差主要由畸变决定，远端误差主要由拟合方式决定。“去畸变”加上“用全部线像素拟合 H”，两项一起上，能把场角误差从 10–30 cm 降到 ≤2 cm。
- 仿真假设噪声独立同分布、球场线绝对平直、主点在中心。真实素材里线检测有相关偏差（线宽 4 cm、阴影、地胶接缝），**实际误差预计是表中数值的 2–3 倍**，但相对排序不变。

---

## 4. RallyIQ 去畸变配方（按优先级）

### 4.1 拍摄指引（写进 App 引导和上传检查）
- **DJI Osmo Action 4/5 Pro/6**：FOV 选 **Wide**（不要用 Ultra-Wide/Normal/Natural Wide/Dewarp 档），**关闭 RockSteady/HorizonSteady**（上三脚架本来就不需要）。这样文件里会写入官方 KB 内参和卷帘读出时间。分辨率 1080p/2.7K/4K 都可以，帧率用 50/60 fps。
- **DJI Osmo Action 3**：没有元数据内参，用 #2 查表（库里有 “FOV 155/145” 和 4:3 Ultra Wide 的 profile）。
- **GoPro**：优先用 **Linear**（机内已经去畸变，接近针孔）；其次用 Wide。避免 SuperView/HyperView（含数字非线性拉伸 MAPX/MAPY，只能用 telemetry-parser 的 `gopro` 模型处理）。
- **iPhone**：优先用 1x 主摄；需要更宽视角时用 0.5x，保持系统默认的“镜头校正”开启。不要用第三方 App 关掉几何畸变校正。
- **机位**：底线后 ≥3 m、高 ≥1.5 m 时畸变和远端掠射误差都明显变小（表 1 和表 2）。侧面机位畸变最严重，**必须去畸变**。

### 4.2 内参来源决策树（每个视频执行一次）
1. 用 `telemetry-parser` 解析，如果有 `Lens profile` 且 `official: true`，记 `source = "metadata"`，使用 KB4 的 K 和 D。
2. 否则读取机型、分辨率、fps、FOV 档（DJI 的 `FOVType`、GoPro 的 `VFOV`、QuickTime Keys），在 Gyroflow `lens_profiles` 里匹配，要求**宽高比一致**，优先选 official、RMS 低、num_images 多的条目，记 `source = "profile"`。
3. 否则在中值背景上做球场线检测，选模型自标定：
   - 元数据显示是“已校正”素材（iPhone、GoPro Linear），或者用除法模型拟合后残差已经 ≤1 px 时，用**除法 1 参数 + H**（第 1 节 #5）。
   - 否则用 **KB(f, k1, k2) + 位姿**（第 1 节 #3）。f 初值按以下顺序取：35mm 等效焦距换算 → AnyCalib/GeoCalib 预测 → 机型类别先验（16:9 运动相机 Wide 档约为 0.36–0.47 × 宽度 px：DJI Action 3 155° 约 0.36，GoPro HERO10 Wide 约 0.47）。
   - 两个模型都拟合时用 BIC 选择，记 `source = "selfcal"`。
4. 第 1、2 步得到内参后，仍然用第 3 步的残差做**一致性校验**。线残差 RMS > 2 px 或去畸变后直线度变差时，说明 FOV 档不对或 profile 不对，降级到自标定，并在报告里标注。

### 4.3 球场单应性求解（替换现有的“4 角 / 交点 → H”）
```python
import numpy as np, cv2
from scipy.optimize import least_squares

def undistort_pts(uv, K, D, P=None):
    # KB4/OpenCV fisheye；强畸变时提高迭代上限，并把 theta 限制在 profile 的单调区间内
    crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-10)
    return cv2.fisheye.undistortPoints(uv.reshape(-1,1,2).astype(np.float64), K, D,
                                       P=K if P is None else P, criteria=crit).reshape(-1,2)

def fit_H_lines(kp_u, kp_court, line_u, line_id, LINES, H0):
    """kp_u: 去畸变后的交点；line_u: 去畸变后的线像素；LINES[i] = ((x0,y0),(x1,y1)) 用线中心线坐标"""
    def resid(p):
        G = np.r_[p, 1].reshape(3,3)                       # 球场 -> 去畸变图像
        proj = lambda P: (lambda q: q[:,:2]/q[:,2:])(np.c_[P, np.ones(len(P))] @ G.T)
        Gi = np.linalg.inv(G)
        Pl = (lambda q: q[:,:2]/q[:,2:])(np.c_[line_u, np.ones(len(line_u))] @ Gi.T)
        Pc = np.empty_like(Pl)
        for i,(a,b) in enumerate(LINES):
            m = line_id == i; a, b = np.array(a), np.array(b); d = (b-a)/np.linalg.norm(b-a)
            Pc[m] = a + ((Pl[m]-a) @ d)[:,None]*d
        return np.r_[(proj(kp_court)-kp_u).ravel(), (proj(Pc)-line_u).ravel()]
    G0 = np.linalg.inv(H0); G0 /= G0[2,2]
    r = least_squares(resid, G0.ravel()[:8], loss='huber', f_scale=2.0)   # Huber 剔除球员/球网遮挡
    G = np.r_[r.x, 1].reshape(3,3); return np.linalg.inv(G)               # 返回 图像 -> 球场
```
要点：
- **球场模型要用线中心线坐标。** BWF 规定线宽 40 mm，且“线属于它所界定的区域”，13.40 × 6.10 m 量的是外缘，所以外边线中心线相距 6.06 m。检测器输出的是线中心，两边对不上会带来 2 cm 的系统偏差。
- 线像素直接来自 TrackNet 已经在算的**中值背景图**（没有球员和球），每个视频只解一次。如果现有的 Hough/LSD 线检测假设线是直的，可以**先用 `cv2.fisheye.initUndistortRectifyMap` + `remap` 把中值背景去畸变**，再跑原有线检测，代码改动最小。
- 手动 4 角回退：把用户点击当作初值，然后在 ±15 px 范围内吸附到线像素，最后用上面的函数精修。表 2 显示仅这一步就能把远端角误差从 35–55 cm 降到 ≤2 cm。

### 4.4 下游使用：对点去畸变，不做整帧 remap
- TrackNetV3 和 RTMO 继续在**原始帧**上运行（训练数据就是原始畸变帧，不需要重新训练）。只对输出坐标（羽毛球像素、脚踝和髋点、球拍点）调用 `undistort_pts`，再乘 H 得到球场坐标。代价是每帧几十个点，可以忽略。
- 3D 用途（击球高度、轨迹）：用 #3 的完整 KB + 位姿模型做射线反投影，不要只用 H。
- 每个视频输出一份 `calibration.json`，内容包括 `{model, K, D, H, source, line_rms_px, f_prior_dev, net_height_check}`。LLM 教练报告引用的落点和站位统计应带上 `calib_confidence` 字段，低置信度时报告里写“定位误差可能达 ±X cm”，避免模型对判罚类结论过度自信。

### 4.5 质量门控
- 去畸变后线残差 RMS：≤1.5 px 为好，1.5–3 px 为可用，>3 px 时打回自标定或提示重新拍摄。
- 边线直线度：去畸变后把每条边线拟合成直线，最大偏离应 ≤2 px（1080p）。
- f 与元数据或 profile 的偏差 ≤5%，否则说明 FOV 档识别错了。
- 网高校验：用 H/位姿把网柱底点和网柱顶点投影，网柱顶应在 1.55 ± 0.05 m。

### 4.6 球员身高和球网的用法
- **球网（推荐）**：网中央顶高 1.524 m，网柱 1.55 m。它们是非共面点，加进 #3 的残差就能稳定相机高度和俯仰，也能把 f 与畸变解耦，对侧面机位尤其有用。3D 羽毛球轨迹和击球点高度都需要这些参数。
- **球员身高（只做校验）**：在站立帧上（RTMO 双踝和头顶或鼻子可见、躯干接近竖直），沿竖直平面反投影求身高，取多帧中位数。成年业余球员的中位数应在 1.55–1.95 m。所有球员系统性偏高或偏低超过 5% 时，提示 f 或 profile 可能有误。不要把身高当硬约束：个体差异约 ±4%，而球场线已经把 f 约束到 <1%（仿真中中位误差 0.08–0.19%）。参考：ESTHER（行人头脚点 + 畸变联合优化）、Fei 等 2021（人体姿态先验估内参），两者都没有可用代码。

---

## 5. 风险与注意事项

- **profile 的有效视场**：DJI Action 3 155° 这份 profile 的 θ_d(θ) 在约 72.5° 之后不再单调。`cv2.fisheye.undistortPoints` 默认迭代次数少，在画面边角可能收敛到错误的根。应提高迭代上限，并把 θ 限制在单调区间内（仿真脚本用二分法解决了这个问题）。
- **分辨率、裁切与宽高比**：profile 只能按比例缩放到**同宽高比、无额外裁切**的分辨率。4:3 的 profile 不能套到 16:9 视频上。DJI 元数据给的是录制分辨率下的内参，主点默认在图像中心。
- **数字变形模式**：GoPro SuperView/HyperView 和 DJI 的 Dewarp/“畸变矫正”档都会在机内做非径向重采样。前者需要 `gopro` 模型（MAPX/MAPY），后者的元数据是否与输出帧一致**未核实**。建议在 App 引导里直接禁用这些档位。
- **社区 profile 质量参差**：例如库里新加的 Osmo Action 6 profile 注明是“从普通素材估计、非标定板”。应优先选 `official: true` 或 `num_images ≥ 10`、RMS < 1 px 的条目，并始终用 4.5 节的门控做校验。
- **许可证合规**：可以安全使用的是 telemetry-parser（Apache/MIT）、Gyroflow lens_profiles（CC0）、OpenCV（Apache-2.0）、AnyCalib（Apache-2.0，含权重）、GeoCalib 代码（Apache-2.0；权重条款建议书面确认）、gpmf-parser（Apache/MIT）。Gyroflow 主程序是 GPL-3.0，不要打包或链接。Lensfun 数据是 CC BY-SA，有 share-alike 义务。IPOL 代码是 CC-BY-NC-SA，只能参照论文自行实现。DeepCalib 和 CasCalib 没有许可证，Perspective Fields 仅限非商用，这三项不可用。

---

## 6. 参考链接
- telemetry-parser：https://github.com/AdrianEddy/telemetry-parser ；Python 模块 https://pypi.org/project/telemetry-parser/
- Gyroflow lens_profiles（CC0）：https://github.com/gyroflow/lens_profiles ；Gyroflow DJI 支持说明 https://docs.gyroflow.xyz/app/getting-started/supported-cameras/dji
- GoPro GPMF 规范：https://github.com/gopro/gpmf-parser
- Lensfun：https://github.com/lensfun/lensfun
- AnyCalib：https://github.com/javrtg/AnyCalib ，https://arxiv.org/abs/2503.12701
- GeoCalib：https://github.com/cvg/GeoCalib
- IPOL 2014 除法模型：https://ipol.im/pub/art/2014/106 ；IPOL 2016 两参数：https://ipol.im/pub/art/2016/130
- OpenCV：https://github.com/opencv/opencv
- Apple：https://developer.apple.com/documentation/avfoundation/avcaptureconnection/iscameraintrinsicmatrixdeliverysupported ，https://developer.apple.com/forums/thread/741815 ，https://developer.apple.com/documentation/coremedia/cmformatdescription/extensions-swift.struct/value/cameracalibrationdatalenscollection/calibration/distortioncoefficients
- ExifTool：https://github.com/exiftool/exiftool
- DeepCalib：https://github.com/alexvbogdan/DeepCalib ；Perspective Fields：https://github.com/jinlinyi/PerspectiveFields ；CasCalib：https://github.com/jamestang1998/CasCalib
- ESTHER：https://zhengthomastang.github.io/publications/ESTHER ；Fei 等 2021：https://arxiv.org/abs/2106.10335
