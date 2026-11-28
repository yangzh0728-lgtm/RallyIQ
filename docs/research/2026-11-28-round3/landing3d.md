# RallyIQ 调研第三轮：单机位羽毛球落点与 3D 轨迹（2026-11-28）

> 注：原始调研稿。许可证和数字已另行逐条核查，更正见 `../2026-11-28-web-research-round3.md` 第六节和 `verification.json`；不一致时以核查为准。


范围：业余视频（手机或 DJI 运动相机，低三脚架，放在底线后或场边，30–60 fps，单打和双打）。目标是从单个相机恢复球的 3D 轨迹、落点、过网高度，并在落地帧被遮挡或出画时仍能给出“击球深度/落点”指标。

已在前几轮覆盖、本轮不再重复：TrackNet 系、WASB、BlurBall、TOTNet、RacketVision、AdaSpot、E2E-Spot、UMEG-Net、ShuttleSet、CoachAI、BST、TemPose、VideoBadminton、GTA-Link、CAMELTrack、RTMW、GEM-X、SAM 3D Body、CourtKeyNet、TVCalib、TennisExpert、MADR、BADGE、音频击球、Smashers、MonoTrack、TT4D 等。前几轮已记录的物理参数（Cohen 等 2015：终端速度约 6.7 m/s）这里直接引用。

许可证核验方法：读取仓库根目录的 LICENSE / LICENSE.md / LICENSE.txt / COPYING（main 和 master 分支都查了），并对照 GitHub 元数据。**没有许可证文件 = 保留所有权利**，代码不能拿来用，只能参考思路自己实现。

---

## 一、结论先行：Top 5（按对 RallyIQ 的价值排序）

| # | 名称 | 类型 / 年份 | 许可证（已核验） | 报告的数字 | 一句话接入方式 |
|---|---|---|---|---|---|
| 1 | **FreeTrack**：基于运动平面的逐帧 2D→3D 反投影（羽毛球） | Machine Vision and Applications 37:167，2026 | 代码仓库**无许可证文件，保留所有权利**。论文为 Springer 独占许可，需付费 | Clear 落点误差从 1.70 m 降到 **7.8 cm**（与“抛物线式”基线相比，作者自报） | 用击球者脚下的地面点和接球者（或落点）的地面点确定一个竖直运动平面，再把每帧球的像素射线和这个平面求交，得到 3D。思路自己实现，不用其代码 |
| 2 | **Monocular Badminton Speed Estimation with Air Drag and Court Geometry**（arXiv 2611.00031） | 预印本，2026-11 | 代码“将会公开”，目前没有仓库，因此没有许可证 | 加“过网平面”约束后，与带阻力的双目参考相比，速度中位绝对差从 13.3% 降到 **8.6%**；终端速度取 6.0 / 6.7 / 7.4 m/s 时分别为 21.6% / 9.3% / 5.3% | 作为 RallyIQ 的物理拟合核心：二次阻力 ODE，把状态放在网平面上参数化，用鲁棒最小二乘拟合。它的反面结论（姿态锚点反而更差）直接决定了我们怎么用姿态 |
| 3 | **Where Is The Ball**：基于规范平面点表示的 2D→3D 轨迹（网球、足球、乒乓） | CVPRW（CVsports）2025，arXiv 2506.05763 | 代码、模拟器、数据都写着 “coming soon”，**尚未发布**。arXiv 文本是 CC BY 4.0 | 网球落点误差 **0.63 m**（SynthNet 为 3.58 m）；落点准确率 87.21%，F1 0.807 | 用 RallyIQ 已有的 `strokes/synthetic.py`（二次阻力、按击球类型给出击球高度、针孔相机）生成合成数据，训练一个对机位不敏感的“高度网络”。底线后和场边两种机位共用一个模型 |
| 4 | **Uplifting Table Tennis**（WACV 2026）及其前作（CVPRW 2025 最佳论文） | 论文 + 代码 | **GPL-3.0**（两个仓库都已读 LICENSE.txt） | 前作：真实转播上转向分类准确率 92.0%，2D 重投影误差为图像对角线的 0.19%。WACV 版：半帧率条件下转向分类 100%（基线 76.5%）。**没有报告以米为单位的 3D 误差** | 借用它的设计：时间戳用 RoPE 编码，训练时模拟漏检和不同帧率，只用物理正确的合成数据训练。这正好对应 TrackNet 的断点和 30/60 fps 混用。GPL 代码不要放进分发的产品里，自己实现 |
| 5 | **TT3D**：乒乓球单目 3D 重建 | CVPRW 2025，arXiv 2504.10035 | **MIT**（已读 LICENSE，Copyright 2026 Cognitive Systems Research Group） | 球台分割 mIoU 0.92；合成数据上标定旋转误差约 3°。论文给出的“25 fps、10 m/s 时落点误差 40 cm”只是理论示例，**不是实测值** | 唯一许可证干净、可以直接改的物理拟合代码：分段多项式 DP 切分轨迹 + 阻力 ODE + CasADi/IPOPT 拟合 + 已知平面锚点。把 Magnus 项去掉，把球台反弹换成落地 z=0，就是羽毛球版本。它的姿态到世界坐标对齐（重投影 + 地面项）也可以复用 |

次优先：ball3d 足球基准（评估方法和“简单模型在单目下反而最好”的结论）、LATTE-MV（以手腕为击球锚点，用 conformal prediction 校准不确定性）、Kienzle 3DV 2024（只用 2D 标签和物理一致性训练 3D）。

**最重要的工程判断**：

1. 对业余低机位来说，**深度（沿球场长轴）几乎不可观测**，是主要误差来源，模型选择反而是次要的。按 1 像素行误差折算到地面深度：手机 1080p、机位高 1.2 m 时，远端底线约 **14.5 cm/px**；DJI 超广角 1080p 时约 **30 cm/px**（推导见 4.2）。
2. **物理模型不要做复杂**。足球基准表明，单目条件下参数最少的模型（拟合重力的抛物线加阻力）最好，加旋转反而更差。羽毛球只需要“重力 + 二次阻力”，终端速度按场次估一次，不要每拍自由拟合。
3. **姿态当先验，不当硬约束**。2611.00031 发现早期的姿态锚点反而不如自由拟合；LATTE-MV 用手部 3D 位置作为击球锚点效果很好，但它有完整的 3D 人体。RallyIQ 只有 2D 姿态，所以击球点高度只作为带方差的先验。
4. 落点要输出**带置信度的落点**和区域概率，不要只给一个点。报告里置信度低时，只说“后场/中场/前场”。

---

## 二、全部条目（15 项入选 + 未核验清单）

### 1. FreeTrack：基于环境几何不变量的稳健 3D 羽毛球轨迹重建 ★Top 1

- 论文：Kun Yu, Changlong Jiang 等，“Robust 3D shuttlecock trajectory reconstruction via environmental geometric invariants from monocular video”，*Machine Vision and Applications* 37:167（2026-10 在线发表）。https://link.springer.com/article/10.1007/s00138-026-01929-3
- 代码：https://github.com/Alexanderyk6/FreeTrack （0 星，2026-09 更新。README 里写的投稿期刊是 *The Visual Computer*，与实际发表期刊不一致）
- 许可证：仓库**没有 LICENSE 文件**（main/master 分支都查过，GitHub 元数据也为空），所以保留所有权利。论文为 Springer 独占许可，需付费。
- 方法：
  1. 2D 检测：YOLOv12 和 TrackNet 混合检测球，MMPose 检测球员。
  2. 用 XGBoost 在运动学特征上判断击球帧。
  3. 在无风条件下，每一拍的飞行轨迹位于一个**垂直于地面的竖直运动平面**内。用击球时刻球的“地面投影点”确定这个平面。
  4. 每帧做射线与平面求交，**不依赖动力学方程**。
  5. 相机标定用 6 个点：球场 4 个角加 2 个网柱顶。
- 数字：Clear 的落点误差从 170 cm 降到 **7.8 cm**（摘要中的说法，没有看到全文，真值来源不明）。作者说会发布 “Badminton3D” 数据集，但其中的 3D 轨迹是 FreeTrack 自己生成的，**不是独立真值**。
- **接入 RallyIQ**：
  - 用 `calibration/homography.py` 里已有的 `metric_error`（焦距搜索）和 `camera_height` 把单应矩阵扩展成完整相机矩阵 P，并用网柱顶（1.55 m）做校验。
  - 每一拍的平面由两点确定：击球者双脚中点（`players` 经单应变换得到）和下一拍接球者的脚点（或可见的落点）。逐帧求射线与平面的交点，就得到 3D 和过网高度，再把结果作为第 3 节阻力拟合的**初值**。
  - 退化情况：平面经过相机光心附近时会失效，也就是在底线后机位里正对或背对相机的直线球。这时要转用阻力拟合。

### 2. Monocular Badminton Speed Estimation with Air Drag and Court Geometry ★Top 2

- 论文：Diwen Huang 等，arXiv 2611.00031（2026-11-03）。https://arxiv.org/abs/2611.00031
- 代码：论文说分析代码“将会公开”，目前没有仓库，因此**没有可用许可证**。数据需向作者申请，原始视频因隐私不公开。
- 方法：
  - 用球场线标定相机。
  - 动力学模型为 `dv/dt = g − k‖v‖v`，其中 `k = g / v_T²`，`v_T` 取 6.70 m/s。作者用自由落体实测得到 6.97 ± 1.13 m/s。
  - 用鲁棒非线性最小二乘拟合观测到的 2D 点。
  - **过网平面约束**：把参考状态放在网平面上（x = 6.70 m），参数为 6 个：高度、横向位置、三个速度分量和过网时刻。过网时刻限制在观测区间外加 50 ms 以内。
- 数据：51 拍（吊球、平抽、半杀、杀球），两部 iPhone 240 fps，用拍手声做时钟同步，以双目结果作参考。
- 数字：
  - 与带阻力的双目参考相比，速度中位绝对差：自由拟合 13.3%，过网平面约束 **8.6%**，已知发球点（oracle）3.5%。只用重力不加阻力时为 36.7% / 35.2% / 7.4%。
  - 终端速度敏感性：v_T = 6.0 / 6.7 / 7.4 m/s 时分别为 21.6% / 9.3% / 5.3%。
  - 240 fps 下差一帧会让速度偏移约 −4.5% 到 +5.0%。
  - 76 拍中有 25 拍因残差超过 25 px 被剔除。
  - **姿态锚点**：早期尝试用姿态作为锚点，在第一组数据上**比自由拟合还差**。
  - 论文**没有报告**落点误差或以米为单位的 3D 误差。
- **接入 RallyIQ**：
  - 把它的模型直接作为 `strokes` 阶段新增的 `flight3d` 拟合核心（scipy `least_squares` 加 Huber 损失）。“球必须过网”是羽毛球独有的、很强的几何约束：回合还在继续，说明球一定过了网。
  - 它的敏感性结果说明 v_T 必须**按场次或按球的类型估计**。业余场地塑料球很常见，前几轮记录的气动长度为羽毛球 4.04 m、塑料球 4.48 m。
  - 它的评估方法（两部手机加拍手同步）可以直接用来搭建 RallyIQ 的小型 3D 真值集。

### 3. Where Is The Ball: 3D Ball Trajectory Estimation From 2D Monocular Tracking ★Top 3

- 论文：Ponglertnapakorn & Suwajanakorn（VISTEC），CVPRW 2025（CVsports），第 6122–6131 页。https://arxiv.org/abs/2506.05763 ；项目页：https://where-is-the-ball.github.io/
- 许可证：项目页写着代码、模拟器和数据集都是 “coming soon”，**至今没有发布**。项目页仓库本身也没有 LICENSE。arXiv 文本为 CC BY 4.0。
- 方法：
  - 把每个 2D 观测反投影成射线，用它与地面（y=0）和一个竖直面（z=0）的两个交点表示。这种“规范平面点”表示**与相机位置、朝向和焦距无关**。
  - 三个 LSTM 依次工作：轨迹结束（EoT，即击球或落地）网络、**只预测高度**的网络（保证重投影一致）、xyz 微调网络。
  - 只用 Unity PhysX 合成数据训练。
  - 前提：相机参数已知；轨迹从地面开始、在地面结束；相机较高并朝下拍。
- 数字：
  - 单次抛射合成集 NRMSE 0.03（约 0.6 cm RMSE）；对比 Mocanu 等 1.02、Shen 等 0.11。
  - **网球落点**：平均落点准确率 87.21%，F1 0.807，**落点误差 0.63 m**，SynthNet 为 3.58 m。
  - 真实数据：乒乓球动捕集 344 条序列；足球 IPL 9 段；网球 TrackNet 81 段，没有 3D 真值。
- **接入 RallyIQ**：
  - RallyIQ 的 `strokes/synthetic.py` 已经有二次阻力（v_T 6.8 m/s）、12 种击球类型各自的击球高度和落点深度范围、1.75 m 的 COCO-17 骨架和针孔相机，可以直接扩展成训练数据生成器。需要补上：随机机位（底线后 1–2.5 m 高、场边）、随机焦距和畸变残差、漏检和遮挡。
  - 训练这样一个“高度网络”后，输出逐帧高度和落点，再交给第 2 项的物理拟合精修。
  - 注意它“相机高并朝下”的前提，与业余低机位不符，必须在低机位的合成数据上重新训练。

### 4. Uplifting Table Tennis（WACV 2026）+ Towards Ball Spin and Trajectory Analysis（CVPRW 2025 最佳论文）★Top 4

- 论文：Kienzle, Ludwig, Lorenz, Satoh, Lienhart，arXiv 2511.20250（WACV 2026）；前作 arXiv 2504.19863（CVPRW 2025 CVsports，最佳论文）。
- 代码：https://github.com/KieDani/UpliftingTableTennis （**GPL-3.0**，52 星）；https://github.com/KieDani/SpinAndTrajectoryTableTennis （**GPL-3.0**）。权重和数据放在奥格斯堡大学的 mediastore，没有单独的许可证说明。TTHQ 数据集基于 YouTube 视频。
- 方法：
  - 前端：Segformer++ 球检测和 13 个球台关键点检测，用两个模型交叉过滤误检。
  - 后端：Transformer 把 2D 轨迹和球台关键点提升为 3D 轨迹和初始旋转。时间戳用**自定义 RoPE** 编码，因此能处理**不同帧率和漏检**。
  - 后端只用约 14 万条 MuJoCo 物理正确的合成轨迹训练，训练时模拟漏检和关键点丢失。
- 数字：
  - 前作：真实转播 50 条轨迹，上旋/下旋分类 92.0%，2D 重投影误差为对角线的 0.19%。
  - WACV 版：球检测 ACC@5px 87.1%（18 FPS，V100）。半帧率条件下转向分类 100%，基线 76.5%。
  - **没有以米为单位的 3D 误差**，因为真实数据没有 3D 真值。
- **接入 RallyIQ**：
  - 第 3 项高度网络的时间编码改用这种 RoPE：输入是 TrackNetV3 逐帧点加可见性标记加真实时间戳（毫秒），天然兼容 30/60 fps 和遮挡造成的断点。
  - 前端的“双模型交叉过滤”可以用在 TrackNet 和 YOLO 的误检剔除上。
  - GPL-3.0：只在服务器上内部运行不分发时，义务较轻；但 Mac 离线版需要分发，所以**一律自行重写**，不复制代码。

### 5. TT3D: Table Tennis 3D Reconstruction ★Top 5

- 论文：Gossard, Ziegler, Zell（图宾根大学，Sony AI 资助），CVPRW 2025，arXiv 2504.10035。项目页：https://cogsys-tuebingen.github.io/tt3d/
- 代码：https://github.com/cogsys-tuebingen/tt3d （**MIT**，54 星，已读 LICENSE）。依赖 RTMPose、MotionBERT 和 BlurBall。
- 方法：
  - 标定：U-Net++ 分割球台，从 4 个角点用 PnP 求解，焦距未知，从 f=1500 开始按重投影误差优化。
  - 切分：对 2D 检测做分段二次多项式拟合，用动态规划求解，代价里加入运动模糊项。
  - 物理：二次阻力 + Magnus + 重力的 ODE；反弹用库仑摩擦模型。
  - **深度消歧**：反弹点就是像素射线与已知台面的交点，以此固定 3D 位置。再用 CasADi/IPOPT 优化反弹前的速度和旋转，使重投影误差最小。
  - 人体：RTMPose 2D + MotionBERT 3D，再用重投影误差加地面约束对齐到世界坐标。README 承认 MotionBERT 不能捕捉沿相机深度方向的运动，所以在脚着地时重新计算球员位置。
- 数字：球台分割 mIoU 0.92（70 fps）；合成数据上标定旋转误差约 3°，XY 相对误差约 5%。重建误差的数字没有拿到（第 7.2 节未能读取）。
- **接入 RallyIQ**：
  - MIT 许可，可以直接拿 `tt3d/rally/` 的拟合框架改：去掉 Magnus，反弹锚点改成“落地 z=0 + 单应矩阵给出的地面点”；回合中间的拍没有反弹，就改用第 2 项的过网约束。
  - 分段 DP 可以作为 `events/hits.py` 击球候选的几何复核。
  - 用“脚着地时重算位置”的办法，可以给击球者的地面点（第 1 项运动平面的起点）降噪。

### 6. Physics-Based 3D Ball Trajectory Reconstruction from Monocular Soccer Video: A Multi-Model Benchmark

- 论文：Grad, Czajkowski, Varashylau（华沙大学 / ReSpo.Vision），CVPRW 2026，第 9940–9948 页。项目页：https://lukaszgrad.github.io/soccer-ball3d/
- 代码：https://github.com/lukaszgrad/ball3d （**CC BY-NC-SA 4.0**，已读 LICENSE，**禁止商用**）。附带两个带三角化 3D 真值的足球数据集。
- 方法：在接触事件处把轨迹切段，每段对 7 种物理模型（从纯抛物线到 MuJoCo 椭球流体模型）做前向仿真，并按重投影目标优化。
- 数字（单目，平均 3D 误差，单位 m）：

  | 模型 | 机位 | 全部 | 直线段 | 弧线段 |
  |---|---|---|---|---|
  | fitg | 固定机位 | 0.93 | 0.74 | 1.44 |
  | fitg | 转播 | 1.24 | 0.85 | 2.59 |
  | angular | 固定机位 | 0.89 | 0.67 | 1.48 |
  | angular | 转播 | 1.20 | 0.80 | 2.62 |

  **单目条件下，所有足球评测设置里都是 fitg（拟合重力的简单模型）最好**，用多视角 3D 拟合时则是带旋转的模型最好。作者的解释是：瓶颈在观测噪声和单视角的几何歧义，不在模型表达力。
- **接入 RallyIQ**：
  - 只借用方法和结论，不用代码（NC 许可）。
  - 羽毛球物理模型只保留“重力 + 二次阻力”，v_T 按场次共享，并给强先验。
  - 评估时按“高弧（高远、挑、吊）/ 平直（杀、抽、推）”分开报告误差，并采用它的按距离阈值的 mAP 指标。

### 7. LATTE-MV: Learning to Anticipate Table Tennis Hits from Monocular Videos

- 论文：Etaat 等（UC Berkeley），CVPR 2025，arXiv 2503.20936。
- 代码：https://github.com/sastry-group/LATTE-MV （**MIT**，58 星，已读 LICENSE）。
- 依赖：人体部分用 PHALP + **SMPL**（SMPL 为非商用许可，前几轮已确认）。数据集在 HuggingFace（`ember-lab-berkeley/LATTE-MV`），**许可证未能核验**（HF 无法访问，论文中也没有写）。
- 方法：
  - 标定：球台 6 个关键点 + 2 个投影到地面的角点，共 10 个点。
  - 锚点：击球点**锚定在持拍手的 3D 位置**，反弹点锚定在台面高度。
  - 锚点之间用带 **Stokes 线性阻力**的抛体模型，阻力系数按重投影误差优化。
  - 预测：5 个 Transformer 的集成给出均值和方差，再用 **conformal prediction** 校准覆盖率。
- 数字：
  - 球台中心附近约 1.41 cm/px；球位置平均误差约 **8.9 cm**；SMPL 关节约 28 cm。
  - 预测的 x 轴覆盖率为 0.885（目标 0.90）。
  - 7.3 万次来回、26.7 小时。机器人回球成功率 59.0%，不做预判时 49.9%。
- **接入 RallyIQ**：
  - 击球点高度先验取“持拍手腕高度 + 拍长”（这里只有 2D 姿态，见第 4 节食谱）。
  - 用 conformal prediction 校准落点区域的概率：在有可见落点的回合上，计算预测概率的覆盖率，使报告里“80% 置信”真的接近 80%。
  - 不要引入 SMPL / PHALP。

### 8. Towards Learning Monocular 3D Object Localization From 2D Labels Using the Physical Laws of Motion

- 论文：Kienzle, Ludwig, Lorenz, Lienhart，3DV 2024，arXiv 2310.17462。
- 代码：https://github.com/KieDani/Towards_3D_Object_Localization （**GPL-3.0**，已读 LICENSE.txt）。
- 方法：网络输出 2D 热图和深度图。用 Neural ODE（Dormand–Prince 求解器）按运动方程向前预测，把预测位置投影回 2D，与后续帧的 2D 标签比较。**训练时只需要 2D 标签**；推理时只用单帧，不需要物理模块。
- 数字：真实数据（ZED 2i 双目真值）平均误差 6–7 cm；合成数据 11–22 cm。场景为室内小范围抛球。
- **接入 RallyIQ**：给第 3 项的高度网络加一个**自监督微调**。RallyIQ 有大量真实 2D 轨迹（TrackNetV3 输出和人工修正），但没有 3D 标签。用“预测的 3D 按阻力 ODE 外推后，投影回去要对上后续 2D 点”作为损失，可以缩小合成到真实的差距。只借思路，不用 GPL 代码。

### 9. SynthNet: Leveraging Synthetic Data for 3D Trajectory Estimation from Monocular Video

- 论文：Ertner, Konglevoll, Ibh, Graßhof（ITU 哥本哈根），ACM MMSports 2024，DOI 10.1145/3689061.3689073（CC BY 4.0 开放获取）。
- 代码：https://github.com/Mhertner/TennisTrajectoryReconstruction （硕士论文用的 Kaggle 笔记本，**没有许可证文件，保留所有权利**）。
- 方法：GRU 检测击球和落地并切段；全连接网络从合成数据回归初始条件，损失直接定义在初始条件上，避开欧拉积分和投影带来的训练不稳定。
- 数字：机构页没有给出数字。按 Where Is The Ball 的对比，SynthNet 的网球落点误差为 **3.58 m**。
- **接入 RallyIQ**：作为基线和反面例子：直接回归初始条件、不做重投影一致性，落点误差会达到米级。第 3 项的“只预测高度”设计就是针对这个问题。

### 10. Future Prediction of Shuttlecock Trajectory in Badminton Using Player's Information（含 VISAPP 2023 短版）

- 论文：Nokihara, Hachiuma, Hori, Saito（庆应大学），*Journal of Imaging* 9(5):99，2023（**CC BY 4.0**）；短版 VISAPP 2023 “Prediction of Shuttle Trajectory in Badminton Using Player's Position”。
- 代码：没有公开。
- 方法：输入过去 4 帧的球 2D 坐标、两名球员的框中心和 17 个关键点，用 3 层 LSTM 预测未来 12 帧的 2D 位置。数据来自 TrackNet 数据集的 26 场职业单打，1280×720，30 fps。
- 数字（像素，2D）：ADE 41.4 px（只用球 47.6 px，球加位置 45.2 px），FDE 70.4 px（81.5 / 76.1 px）。没有落点误差，也没有米制结果。
- **接入 RallyIQ**：证明“击球者姿态对后续轨迹有预测力”（ADE 降低约 13%）。这支持落点兜底分类器（第 4 节 R7(d)）加入击球者姿态特征，例如击球帧的手腕高度、躯干朝向和站位。不用它的模型。

### 11. LoveAlltennis/reconstruction：单目网球 3D 轨迹（以落地点为锚）

- 代码：https://github.com/LoveAlltennis/reconstruction （0 星，2026-07 更新，**没有许可证文件，保留所有权利**）。
- 方法：17 点球场关键点经 DLT 得到投影矩阵 P；用 hit 事件切段；**以 bounce 为深度锚点**（触地时 z=0，2D 点反投影到地面就是已知深度的 3D 点，锚点权重 128）；再做重力加空气阻力拟合；最后合并被切断的飞行段、补全缺失的弧线。
- 数字（作者自报，10 个基准片段）：重投影约 1.4 px；**落点误差约 0.2 m**；物理合理率约 100%。作者也承认，换成事件模型预测的事件后，实际准确度要低很多。
- **接入 RallyIQ**：
  - README 对“底线后机位沿长轴深度盲”的分析，正是 RallyIQ 底线后机位的主要问题。
  - 落点可见时，把“落地帧 z=0、地面点由单应矩阵给出”作为高权重锚点。
  - “缺弧补全”的流程和我们落点出画时的外推一致。只参考思路。

### 12. badminton-hawkeye-lab：低成本双目羽毛球鹰眼

- 代码：https://github.com/xiacy111111/badminton-hawkeye-lab （**Apache-2.0**，已读 LICENSE。0 星，2026-11 新建，本科生项目，上游为 Apache-2.0 的 Good-Badminton。YOLO 权重是 AGPL，没有包含在仓库里）。
- 方法：双目（基线约 13.4 m，全局快门工业相机）三角化；RK4 积分的**线性加二次混合阻力**，并做非对称阻力建模；多种轨迹预测方法融合（交叉评分、贝叶斯后验、Bootstrap），输出**带置信度的界内/界外判罚**。
- 数字：**只有合成数据**：完整轨迹落点预测误差中位约 13–22 mm，位置 RMSE 约 5–8 mm。误差传播公式 σ_3D = Z²/(fB)·σ_pixel。
- **接入 RallyIQ**：
  - Apache-2.0 许可，可以直接复用它的 RK4 阻力积分器和 Bootstrap 概率判罚代码，用于第 4 节 R6 的落点不确定度传播和 `contracts/geometry.py::in_bounds` 的概率版本。
  - 它是双目方案，精度数字**不能**搬到单目。

### 13. ShuttleVision（Kevin08Zhao/badminton_3d_construction）

- 代码：https://github.com/Kevin08Zhao/badminton_3d_construction （1 星，2026-10 更新，**没有许可证文件，保留所有权利**）。
- 方法：TrackNetV3 做 2D 检测，YOLOv8-pose 加 ByteTrack 跟踪球员，GRU 的 HitNet 识别击球；**6 点球场标定**后做物理轨迹优化；FastAPI 加 React 网页，导出 3D 轨迹 CSV 和热图。
- 数字：没有。
- **接入 RallyIQ**：它的流程和 RallyIQ 几乎一样，可以当作竞品或产品参考：业余用户在网页上点 6 个标定点（4 个角加 2 个网柱顶），说明这种手动兜底标定在产品里可行。代码不能用。

### 14. PingSight：乒乓球单目 3D、落点分区与物理审计

- 仓库：https://github.com/auraCodesKM/PingSight （只有结果和文档，**实现在私有仓库**，没有许可证）。
- 方法：在 Kienzle WACV 2026 的基础上，每段弧线用重力抛物线描述高度，X/Y 由每帧射线与高度为 Z(t) 的平面求交得到；学习到的提升模型提供高度先验；对台面做 18 宫格分区。还有**物理审计**：落点在台内、相邻落点在两侧交替、过网时球在网上方、球不低于台面；以及一道相机几何闸门（标定不合格就不输出 3D）。
- 数字：519 个片段中 518 个跑完；物理拟合后重投影误差中位 3.25 px；事件识别 18/18 正确（人工标注的回归测试）。
- **接入 RallyIQ**：
  - 把它的物理审计改写成羽毛球的 QA 规则：落点不能在球网同侧、回合继续时过网高度必须超过 1.524 m、相邻两拍击球方交替、球速不超过合理上限。
  - 增加“相机几何闸门”：P 矩阵残差或机位高度不合理时，只输出 2D 指标。
  - 落点分区用 3×3（前/中/后 × 左/中/右），与 `contracts/memory.py` 的前场/中场/后场命名对齐。

### 15. Volley3D: Unified 3D Full-Sequence Reconstruction from Monocular Broadcasts（排球）

- 论文：Boussouf, Maglo, Chaouch, Saito，arXiv 2610.38358（2026-10-28）。项目页：http://noambsf.github.io/Volley3D
- 代码：https://github.com/Noambsf/Volley3D （仓库存在，但 main/master 分支上既没有 README 也没有 LICENSE，**保留所有权利**，目前看不到代码）。
- 方法（只读到摘要）：
  - **不需要 3D 监督**。
  - 球员定位：地面投影在起跳时会漂移，用“起跳检测 + 牛顿插值”修正。
  - 球：子轨迹切分加碰撞匹配，物理方程**锚定在重建出的 3D 手部顶点**上，把含噪声的 2D 球检测提升到 3D。
- 数字：摘要没有给出米制数字，只说与 2D 重投影基线相比显著减少了 3D 漂移。
- **接入 RallyIQ**：它指出了 R3 第 4 条的一个坑：**跳杀时脚不着地**，用脚点经单应矩阵得到的击球者地面位置会偏向远处。应该改用起跳前最后一次脚着地的位置，并按抛体运动插值，而不是直接用击球帧的脚点。手部锚点的思路与 LATTE-MV 一致。

### 未入选或未能核验

| 项目 | 原因 |
|---|---|
| Hit-Guided Monocular 3D Shuttlecock Trajectory Reconstruction via 3D-Oriented Robust 2D Tracking and Multi-Constraint Modeling（*Int. J. on AI Tools*，2026，DOI 10.1142/S0218213026500272） | 题目非常相关（羽毛球、以击球为引导、多约束），但出版社页面无法抓取，方法、数字和代码**都未能核验** |
| Learning coordinated badminton skills for legged manipulators（ETH，arXiv 2505.22974，DOI 前缀显示为 Science Robotics） | 用机器人自带相机预测球的轨迹，摘要没有给出阻力模型和误差；全文没有取到，**细节未核验**；而且是双目或机载相机 |
| Mushroom-cat/badminton_landing_pred | 双目三角化 + 球拍关键点 → Transformer 预测落点，MC-Dropout 估计不确定度。没有许可证，README 中没有误差数字 |
| A Real-Time, Vision-Based System for Badminton Smash Speed Estimation on Mobile Devices（arXiv 2509.05334） | 纯 2D 比例尺测速，峰值速度与雷达相比 MAE 66.41 km/h（作者自报；按其表格重算约 69.4 km/h，与自报不一致）。只能作为反面例子：不做 3D 和阻力时误差很大 |
| goodminton（PenguinPush） | 依赖 iPhone LiDAR，丢失时的“重力”项是写死的像素启发式，不适用 |
| 专利 US 11,045,705 B2 “Methods and systems for 3D ball trajectory reconstruction”、US 12,478,848 “Methods and systems for object trajectory reconstruction” | 检索到了，但**权利人和权利要求未能核验**。商用前需要做 FTO（自由实施）检索 |

---

## 三、RallyIQ 现状对照

- `strokes/features.py::_landing` 目前取“图像上球不再移动的第一个点”作为落点，只能在落地帧可见、球静止时工作。`flight_ms` 到落点为止。
- `strokes/features.py` 已有 `hitter_depth_m` 和 `receiver_depth_m`，接球者站位深度可以作为中间拍的“落点代理”。
- `perception/calibration/homography.py` 已经能从单应矩阵搜索焦距（`metric_error`）并推算机位高度（`camera_height`），离完整的相机矩阵 P 只差一步分解。
- `strokes/synthetic.py` 已有带二次阻力（v_T = 6.8 m/s）的 3D 物理、按击球类型给出的击球高度和落点深度范围，以及针孔相机。这是训练高度网络和设定击球高度先验最便宜的数据来源。
- `contracts/geometry.py::in_bounds` 只做确定性判断，可以扩展成概率版本。

---

## 四、实用食谱：落点被挡或出画时怎么算“击球深度/落点”

### R1. 从单应矩阵得到完整相机矩阵（前置条件）

1. 用 `metric_error` 得到焦距 f（假设方形像素、主点在图像中心），按 Zhang 方法分解 `K⁻¹H = [r1 r2 t]`，`r3 = r1 × r2`，得到 R 和 t。`camera_height` 里已有同样的计算。
2. 用**网柱顶**（地面上 1.55 m）和网带中点（1.524 m）做校验和精修：把这些已知高度的点投影，检查重投影残差。手动标定的界面可以借鉴 ShuttleVision 和 FreeTrack 的 6 点法（4 个角加 2 个网柱顶），一次性把焦距和俯仰角都确定下来。
3. DJI 超广角必须先去畸变，否则远端的深度误差会成倍放大。
4. **几何闸门**（借鉴 PingSight）：网柱顶重投影误差超过约 8 px，或者机位高度不在 0.6–4 m 之间时，本段视频不输出 3D 和米制落点，只输出 2D 指标。

### R2. 先算误差预算：底线后低机位的深度灵敏度

地面上距离相机 D、相机高 h 的点，图像上每差 1 个像素行，对应的深度误差约为 `ΔD ≈ (D² + h²) / (f·h)`。相机放在底线后 2 m 时：

| 设备（去畸变后） | 机位高 | 网下（D≈8.7 m） | 远端底线（D≈15.4 m） |
|---|---|---|---|
| 手机主摄 1080p，水平视场约 70°，f≈1371 px | 1.2 m | 4.7 cm/px | **14.5 cm/px** |
| 手机主摄 1080p | 2.0 m | 2.9 cm/px | 8.8 cm/px |
| 手机 4K | 1.2 m | 2.3 cm/px | 7.3 cm/px |
| DJI 超广角 1080p，水平视场约 110°，f≈672 px | 1.2 m | 9.6 cm/px | **29.6 cm/px** |
| DJI 超广角 1080p | 2.0 m | 5.9 cm/px | 17.9 cm/px |

推论：

- TrackNet 的典型误差有几个像素，所以远端底线附近的落点深度误差天然在 0.5–1.5 m。
- 给用户的拍摄建议：机位尽量高（2 m 以上）、用 4K、不用超广角。这比换模型更有效。
- 报告中远场的“深度”要附带 ±σ。

### R3. 切段与锚点

用已有的击球事件（`events/hits.py`）把回合切成逐拍的飞行段。每段可用的锚点按强度排序：

1. **可见落地帧**：z = 0，地面点直接用单应矩阵求出。这是最强的锚点，LoveAlltennis 和 TT3D 的核心都是它。
2. **过网约束**：回合继续时，球在网平面（y = 6.70 m）处的高度一定超过 1.524 m（中间）到 1.55 m（网柱）。过网时刻是一个连续参数，限制在观测区间外加 50 ms 以内（2611.00031 的做法）。
3. **下一拍接触点**：下一拍击球帧里，球应该在接球者附近（地面距离小于 1.5 m），高度在合理范围（按下一拍类型，用 `synthetic.py` 的 SPEC 设定先验区间）。
4. **击球点先验**：击球帧里，球的地面投影在击球者双脚中点附近（持拍侧偏 0.3–0.8 m）。高度先验由击球类型给出（例如杀球 2.6–2.9 m、挑球 0.4–0.9 m，与 `synthetic.py` 一致），或者由手腕高度推算：手腕像素射线与“经过击球者脚点、平行于成像平面的竖直面”求交，加上约 0.5 m 拍长。**只作为带方差的先验（σ_z 约 0.3–0.5 m），不作为硬约束**，因为 2611.00031 发现姿态锚点反而更差。跳杀时脚离地，击球帧的脚点经单应矩阵会偏向远处，所以要改用起跳前最后一次着地的位置（Volley3D 的做法）。

### R4. 逐拍物理拟合（核心）

- 状态：击球时刻 t₀（亚帧连续参数）、位置 p₀、速度 v₀。也可以参照 2611.00031，把状态改为在网平面上参数化，数值更稳定。
- 动力学：`dv/dt = g − (g / v_T²)·‖v‖·v`，用 RK4 积分，步长 2 ms。v_T 按场次共享，先验 N(6.7, 0.4²) m/s；塑料球的先验中心可以设得高一些。
- 损失：鲁棒重投影误差（Huber，δ 约 3 px，按 TrackNet 置信度加权），加上 R3 的锚点项和先验项，用 scipy `least_squares` 求解。
- 初值：用 FreeTrack 式的运动平面反投影（第 1 项）得到粗略 3D，再拟合出初始速度。或者用第 3 项高度网络的输出作初值。
- 剔除：残差中位数超过约 6 px、v_T 拟合值偏离先验太多，或者违反物理审计（R9）时，本拍降级为 R7 的兜底方法。
- 每场的 v_T 估计：取高远球和挑球的末段下降。这时球接近竖直地以终端速度下落，地面点几乎不变（落点可见时由单应矩阵给出），把竖直方向的像素速度换算成米每秒，就直接得到 v_T。

### R5. 运动平面反投影（快速路径和初值）

如果一拍的起点地面点（击球者）和终点地面点（接球者或可见落点）都已知，就可以确定竖直平面 Π。逐帧把像素射线与 Π 求交，得到 3D 点，不需要任何动力学方程（FreeTrack）。

- 优点：没有关于阻力和击球类型的假设，计算量极小，可以作为 R4 的初值，也可以在 R4 失败时兜底。
- 退化情况：射线与 Π 的夹角小于约 15° 时（底线后机位拍正对或背对相机的直线球），深度误差会爆炸。这时标记为不可靠，只用 R4。

### R6. 落点出画或被遮挡：外推加不确定度

1. 把 R4 拟合出的轨迹继续积分到 z = 0，得到落点 `landing_court_m`。
2. 不确定度：用 `(JᵀJ)⁻¹` 做拉普拉斯近似，或者做蒙特卡洛：对 v_T、击球高度和检测噪声重采样 200 次，可以复用 badminton-hawkeye-lab 的 Bootstrap 思路。得到落点云后，输出协方差椭圆 `landing_sigma_m` 和各区域的概率。
3. 羽毛球特有的便利：高远球和吊球在末段接近竖直地以终端速度下落，球出画后剩下的水平位移约为 `z_last × (v_h / v_z)`，通常很小。所以即使最后 1–2 m 高度没有拍到，外推误差也有限。杀球和平抽的末段平直，外推误差大，要老实给出更大的 σ。
4. 用 conformal 方法校准（借鉴 LATTE-MV）：在落点可见的回合上，人为截掉最后 N 帧再外推，统计真实落点落进预测 80% 区域的比例，据此校准 σ 的缩放系数。

### R7. 落点指标的兜底顺序（每拍都写明 `landing_source`）

| 优先级 | 情况 | 方法 | 典型误差 |
|---|---|---|---|
| (a) | 落地帧可见 | 单应矩阵，z = 0 | 见 R2 的每像素误差（近场 cm 级，远场 0.1–0.3 m/px） |
| (b) | 中间拍（有下一拍） | “落点”定义为接球者的接触点，即接球者脚点（已有 `receiver_depth_m`）加 R4 的 3D 接触点 | 0.3–0.6 m（受站位与击球点偏移影响） |
| (c) | 回合最后一拍，落点出画或被挡 | R4 拟合后外推（R6） | 高弧 0.3–0.8 m；平直球大于 1 m（估计值，需用自建真值验证） |
| (d) | 观测点太少（少于 5 个）或 R4 被剔除 | GBM 区域分类器：特征为最后可见点的图像位置和速度、击球类型、击球者站位和姿态（Nokihara 的结论支持加姿态）。在可见落点样本上训练，训练时人为截断轨迹做增强 | 只输出前/中/后场和左/中/右的概率，不输出米 |

注意：(d) 的训练集只包含“落点可见”的样本，有选择偏差（例如远端底线附近的球更容易被挡）。要按区域重新加权。

### R8. 过网高度

- **场边机位**：网平面在图像中接近一条竖线，过网帧容易确定。直接把该帧像素射线与网平面（y = 6.70 m）求交，就得到过网高度，**不需要拟合**，误差约为“1 px × 网处每像素米数”。
- **底线后机位**：过网时刻在图像上有歧义，只能用 R4 拟合结果在 y = 6.70 m 处的 z。σ_z 小于 0.2 m 时才报告米制数值，否则只报告“贴网（< 1.8 m）/中/高”三档，并结合击球类型。
- 报告中给教练的用法：“网前球过网高度中位数 1.72 m”这类数字，只在场边机位或 σ 足够小时才写进去。

### R9. 物理审计和 QA（借鉴 PingSight 和 TT4D 的思路）

每拍检查以下几条，任一失败就降级到 R7 的下一级，并打上 `qa_flags`：

- 回合继续时，过网高度必须超过 1.524 m。
- 落点不能在击球者一侧（发球失误另行处理）。
- 相邻两拍击球方交替（双打按队伍判断）。
- 初速度不超过约 120 m/s（业余场景更低），v_T 在 5.5–8 m/s 之间。
- 重投影残差的中位数不超过阈值。

### R10. 验证集怎么建（低成本）

1. 两部手机同时拍（一部在底线后，一部在场边或另一角），用拍手声同步时钟（2611.00031 的做法），用双目三角化得到 3D 参考，用来评估单目的落点和过网高度误差。
2. 落点专用：在场地上贴已知坐标的标记，把球抛到或打到标记附近，标注落点帧，用来测 R2 的实际像素误差。
3. 指标：落点误差的中位数和 P90（米），按“近场/远场”和“高弧/平直”分开（参照 ball3d 的弧线段/直线段拆分）；区域准确率；过网高度误差；R6 的覆盖率（标称 80% 时的实际值）。

### R11. 写进教练报告的规则（knowledge/coaching 与 LLM）

- 结构化统计中每个落点都带上 `landing_source` 和 `landing_sigma_m`。LLM 提示词里要规定：σ 大于 0.75 m 的落点**只用区域描述**，不报米数；来源为 (d) 的落点不能用来下“底线控制差”这类结论。
- 推荐的深度指标：
  - 高远球和挑球“落点距底线不超过 1 m 的比例”（用 (a) 和 (c)，且 σ 不超过 0.5 m）。
  - 吊球和网前球“落点距网不超过 1.5 m 的比例”。
  - 杀球“落点在对方中后场的比例”。
  - 以上每项都标注样本量和置信度。

---

## 五、建议的落地顺序

1. **一周内**：完成 R1（P 矩阵加几何闸门）、R2 误差预算、R3 和 R7(a)(b)（只用现有数据），在 `StrokeFeatures` 中加入 `landing_court_m`、`landing_sigma_m`、`landing_source`、`net_clearance_m`、`qa_flags`。
2. **两周内**：完成 R4、R5、R6（scipy 实现；可参考 TT3D 的 MIT 代码结构；RK4 积分和 Bootstrap 可参考 hawkeye-lab 的 Apache 代码），以及按场次估计 v_T。
3. **一个月内**：完成 R10 的双手机真值集（约 100 拍），评估 R4 与 R5。
4. **之后**：扩展 `synthetic.py` 的机位和噪声，训练一个 Where-Is-The-Ball 式的高度网络（时间编码用 RoPE），再按 Kienzle 3DV 2024 的思路在真实 2D 轨迹上做物理一致性自监督微调。第 3 步的真值集证明它优于 R4 后，再替换 R4 的初值。

---

## 六、来源

- FreeTrack 论文：https://link.springer.com/article/10.1007/s00138-026-01929-3 ；代码：https://github.com/Alexanderyk6/FreeTrack
- Monocular Badminton Speed Estimation with Air Drag and Court Geometry：https://arxiv.org/abs/2611.00031
- Where Is The Ball：https://arxiv.org/abs/2506.05763 ；https://where-is-the-ball.github.io/
- Uplifting Table Tennis：https://arxiv.org/abs/2511.20250 ；https://github.com/KieDani/UpliftingTableTennis ；前作：https://arxiv.org/abs/2504.19863 ；https://github.com/KieDani/SpinAndTrajectoryTableTennis
- TT3D：https://arxiv.org/abs/2504.10035 ；https://github.com/cogsys-tuebingen/tt3d ；https://cogsys-tuebingen.github.io/tt3d/
- ball3d（足球基准）：https://github.com/lukaszgrad/ball3d ；https://lukaszgrad.github.io/soccer-ball3d/
- LATTE-MV：https://arxiv.org/abs/2503.20936 ；https://github.com/sastry-group/LATTE-MV
- Kienzle 3DV 2024：https://arxiv.org/abs/2310.17462 ；https://github.com/KieDani/Towards_3D_Object_Localization
- SynthNet：https://dl.acm.org/doi/10.1145/3689061.3689073 ；https://github.com/Mhertner/TennisTrajectoryReconstruction
- Nokihara 等 2023：https://pmc.ncbi.nlm.nih.gov/articles/PMC10219238 （DOI 10.3390/jimaging9050099）
- LoveAlltennis/reconstruction：https://github.com/LoveAlltennis/reconstruction
- badminton-hawkeye-lab：https://github.com/xiacy111111/badminton-hawkeye-lab
- ShuttleVision：https://github.com/Kevin08Zhao/badminton_3d_construction
- PingSight：https://github.com/auraCodesKM/PingSight
- Volley3D：https://arxiv.org/abs/2610.38358 ；https://github.com/Noambsf/Volley3D
- 未核验：https://www.worldscientific.com/doi/abs/10.1142/S0218213026500272 ；https://arxiv.org/abs/2505.22974 ；https://arxiv.org/abs/2509.05334 ；https://patents.google.com/patent/US11045705

说明：本轮 WebFetch 配额多次耗尽，CVF、出版社和 arXiv 的 PDF 都无法用 curl 下载。因此 FreeTrack 只核验了摘要级数字，TT3D 的重建误差没有拿到，Volley3D 只读到摘要，Hit-Guided（IJAIT 2026）没有核验。
