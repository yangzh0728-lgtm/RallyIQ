# RallyIQ 技术反馈调研：基于 2D/3D 姿态的动作质量评估与技能水平估计（2023–2026）

> **核查更正（2026-11-29，已逐条读 LICENSE 和原文）**
> - Sports2D（BSD-3）：`distortions` 参数在代码里**不起作用**（只写 D=[0,0,0,0]），要自己去畸变；默认 RTMPose body7 权重的训练数据含研究用途限定的数据集，商用不要用这些权重。“动态任务需 ≥60 fps”是作者从 Pose2Sim 推断的，不是测量。
> - CaddieSet：流程是 SwingNet 先在视频帧上找 8 个事件，再在事件帧上跑 HRNet，关键点不进 SwingNet。图像 CNN 也很有竞争力（ResNet18 方向准确率 0.903 高于 NAM 0.816），NAM 只在 AUC 和可解释性上占优。“反馈后改善”只有 1 名球员前后各 10 杆，无统计检验。
> - CoachMe：花滑上两系统“差”的比例相同（29.7%），提升只是从“中性”移到“好”。
> - Gan 2025 是单一作者；评分者是乒乓球运动员和分析员，不是教练；加权 κ 0.01–0.39 是两名观察者之间。
> - Poze：287 个视频并未说明由教练标注，只有属性是教练建议的；摘要给出相对提升（比 GPT-4V 高 70%、比 LLaVA 高 196%）。
> - ExpertAF：6 类里 Jump 是动作不是身体部位；对最强微调基线优势很小（BLEU-4 44.9 vs 43.6）。Ego-Exo4D 需签协议。
> - Huang 2025 是正手后场高远球、对比“有经验者”，用 17 个 IMU；许可证 CC BY-NC-ND，只引事实。
> - 第 3、4 节里的负面结果和 2D 角度误差数字（SkillFormer、BASKET、AthleticsPose、Fukushima、CalTennis 等）来自调研稿，**未逐条独立核查**。

> 调研日期：2026-11-29。范围：球拍类及相近项目（网球发球、羽毛球击球、高尔夫挥杆等）的动作质量评估（AQA）与技能水平估计，重点是"拿用户动作和参考技术比"的方法、与专业教练的一致性数据、单目 2D 姿态测关节角的陷阱。
> 已排除（前几轮已覆盖）：TrackNet 系列、WASB、BlurBall、TOTNet、RacketVision、AdaSpot、UMEG-Net、CourtKeyNet、TVCalib、PnLCalib、DeepLSD、RTMW、GEM-X、SAM 3D Body、ProtoGCN、BadminSense、MultiSenseBadminton、ERA 2026 可解释羽毛球 AQA、TT3D、Where Is The Ball、音频起始点检测、TENT/BN 重估计、动作定位主动学习。
> 许可核查方式：GitHub 仓库许可一律读取 `LICENSE` 原文（raw.githubusercontent.com）并用 GitHub 元数据交叉核对；论文许可读取出版页。仓库没有 LICENSE 文件的，按"保留所有权利"处理。没读到的条款写"未核查"，不做推测。

---

## 0. 结论速览

**一句话结论**：用 RTMO COCO-17、30–60 fps、单机位业余视频，RallyIQ 现在就能有把握地发布的是：**少量与机位相关、以击球帧为锚点的"检查点"指标**（击球点高度、非持拍手引导、手臂伸展、侧身程度、步幅和回位，其中步法类借助已有的球场单应性换算成米），对多拍取中位数，并给每条指标标上**机位有效性 × 关键点质量 × 人物像素尺寸 × 帧率**四项置信度。**不要**发布全局"技能等级"标签，也**不要**发布单拍的精确关节角度数。参考对比优先用"同机位参考包络 + DTW + 逐特征 z 分数"（Poze 思路），以及"与用户自己历史最佳/最稳定击球对比"。每个检查点只有在"系统与教练一致性 ≥ 教练之间一致性"之后才上线。

### Top 7 排名

| # | 名称 | 类型 | 许可（已核查） | 接入 RallyIQ 的方式 |
|---|---|---|---|---|
| 1 | **Sports2D**（Pagnon，JOSS 2024，持续更新至 2026-11） | 开源库 | **BSD-3-Clause**（读过 LICENSE） | 作为 2D 关节角/节段角的参考实现：角度约定、Hampel 去异常值、插值、可选滤波器、地面倾角补偿、畸变系数参数，以及"仅平面运动才可信"的门控规则。可以直接把 RTMO 关键点转成 TRC 喂给它，也可以照着重写。 |
| 2 | **CaddieSet**（CVPRW 2025，高尔夫） | 数据集 + 方法范式 | **MIT**（读过 LICENSE；仓库自称官方数据集） | 照搬它的范式：事件分相 → 专家定义的 2D 关节特征（COCO-17 HRNet）→ 可解释模型（NAM）预测击球结果。RallyIQ 把"球飞行数据"换成 TrackNet + 单应性得到的球速、落点深度、得失分，用 GBM+SHAP 或 EBM 学出"哪个检查点影响你的结果"。 |
| 3 | **CoachMe / MotionExpert**（ACL 2025） | 论文 + 代码 + 数据 | 代码仓库 **Apache-2.0**（读过 LICENSE，数据在同仓库 `./dataset`）；网站 CC BY-SA 4.0；预训练权重依赖 HumanML3D，商用前需另行核查 | "学员 vs 参考"对比的完整流程：CARL 帧嵌入 + DTW 对齐，定位错误片段（准确率 76.14%），再由骨架 GCN 生成教练指令，并有教练评价数据。RallyIQ 可借用"对齐 → 找出差异最大的片段 → 只针对这一段生成文字"的结构，文字生成仍交给现有 LLM 报告。 |
| 4 | **Wood 等 2023《The Expert Eye?》**（J Sports Sci，网球发球）+ **Gan 等 2025**（乒乓球主观评价信度） | 验证方法与基准 | Wood：期刊论文，版权页未能读取（仅引用方法）；Gan：**CC BY 4.0** | 提供"教练间一致性"上下限：2 名教练看 2D 视频给发球 13 项打分，Krippendorff α 0.69–1.00；比赛情境下乒乓球观察者间加权 κ 只有 0.01–0.39。RallyIQ 每个检查点上线前都按这个协议标定。 |
| 5 | **Poze**（arXiv 2411.05734，板球） | 方法（无代码） | 无代码仓库；论文仅作方法参考 | 最容易落地的参考对比方案：约 30 个理想样本建"参考包络"，DTW 对齐后计算逐关节 z 分数，超过阈值的关节数决定好/坏，并且优于 GPT-4V/LLaVA 的 VQA 方案。RallyIQ 按"击球类型 × 机位 × 帧率"分别建包络。 |
| 6 | **ExpertAF**（CVPR 2025） | 论文 + 代码 | 代码 **Apache-2.0**（读过 LICENSE）；训练数据来自 Ego-Exo4D，需签 Ego-Exo4D 许可协议（条款未读，不得假设可商用） | 借用它的弱监督标注流程：LLM 把教练自由文本评语解析成"身体部位 × 正确/需改进/未提及"标签；学员和专家片段按 PA-MPJPE 对齐配对。RallyIQ 收集教练评语后，可以这样低成本地生成检查点训练标签。 |
| 7 | **Li 等 2023 羽毛球正手杀球新手 vs 熟练者**（Applied Sciences，Vicon 3D） | 生物力学先验 | **CC BY 3.0** | 为羽毛球规则检查点提供依据和方向：熟练者 X-factor 43.4° vs 新手 24.7°，肘屈伸 ROM 83.5° vs 48.9°，击球时拍面角约 61° vs 108°，"躯干→肩内旋→伸肘→屈腕"鞭打顺序。注意这些是 3D 数值，**不能**直接用作 2D 阈值，只能指示方向。 |

---

## 1. RallyIQ 的约束（决定哪些东西能用）

- **姿态**：RTMO，COCO-17。没有手指、脚尖、脚跟和球拍关键点，所以**腕屈伸、前臂旋前、拍面角、握拍、踝背屈都测不了**。
- **帧率**：30–60 fps。杀球最后加速阶段只有几十毫秒量级，30 fps 下只采到 1–2 帧；挥拍手臂在击球附近有严重运动模糊。
- **机位**：低三脚架放在底线后或侧面，手机或 DJI Osmo Action 广角，**没有做畸变校正**。底线后机位里近端球员大、背对镜头，远端球员小、正对镜头；双打还有搭档遮挡。
- **已有资产**：击球帧（GBM 击球打分器）、羽毛球轨迹（TrackNetV3）、球场单应性（脚踝落在地面上，可以换算成米），以及基于结构化统计生成 LLM 报告的流程。

---

## 2. 重点条目（深度）

### 2.1 Sports2D —— 2D 关节角参考实现（排名 #1）

- **链接**：<https://github.com/davidpagnon/Sports2D> ｜ JOSS 论文 <https://joss.theoj.org/papers/10.21105/joss.06849>
- **许可**：BSD-3-Clause（LICENSE 原文："BSD 3-Clause License, Copyright (c) 2022, perfanalytics"）。默认姿态模型通过 RTMLib 从 HF 下载 RTMPose ONNX（body7 / halpe26 训练），**权重许可需另行核查**。RallyIQ 用自己的 RTMO 关键点，不受这一点影响。
- **能做什么**：从单个视频计算 2D 关键点轨迹、关节角（踝、膝、髋、肩、肘）和节段角（躯干、肩线、骨盆、上臂、前臂等）。流水线是：插值缺失值 → Hampel 去异常值 → 滤波（默认 6 Hz 四阶 Butterworth，另有 Kalman、one-euro、GCV 样条等）→ 补偿相机水平倾角和透视。参数里有 `distortions`（k1,k2,p1,p2,k3），可选 OpenSim 逆运动学。
- **作者自己写明的限制**（README "Validation studies" 一节）：
  - "只有当人在 2D 平面（矢状面或冠状面）内运动时结果才可接受，相机需尽可能平行于运动平面"。
  - 已有验证研究"普遍缺乏、质量有限"。静态铰链关节（肘、膝、颈、躯干）一致性最好，踝最差，而且系统偏差最大。步行误差 1–10°，不同研究结论互相矛盾。镜头一侧的肢体比被遮挡一侧准。
  - 根据 Pose2Sim 的验证推断，动态任务需要 **≥60 fps**。压缩、分辨率、人脸模糊影响不大。
  - 髋、膝角超过 135° 时视为不精确（`large_hip_knee_angles`）。
- **接入 RallyIQ**：
  1. 直接采用它的角度约定（膝屈 0° = 大腿与小腿共线；肘屈 0° = 前臂与上臂共线；节段角从水平方向逆时针量），保证报告里的数字口径一致。
  2. 照搬"平面运动门控"思路：用球场单应性算出相机方位，再用球员朝向（肩线/髋线方向或移动方向）得到"运动平面与像平面夹角"，超过阈值的指标不报告（见第 5 节的有效性矩阵）。
  3. **滤波要按部位分别设定**：默认 6 Hz 会削平挥拍手臂在击球附近的峰值，持拍臂应提高截止频率或改用 one-euro，下肢可以保持 6 Hz。
  4. 先在**关键点**上做 `cv2.undistortPoints`，再算角度（只处理关键点，计算量很小），弥补"尚无畸变校正"的缺口。DJI 广角画面边缘的肢体弯曲会直接污染角度。

### 2.2 CaddieSet —— "分相 + 专家特征 + 可解释模型 → 结果"的范式（排名 #2）

- **链接**：论文 <https://arxiv.org/abs/2508.20491> ｜ CVPRW 2025 <https://openaccess.thecvf.com/content/CVPR2025W/CVSPORTS/html/Jung_CaddieSet_A_Golf_Swing_Dataset_with_Human_Joint_Features_and_CVPRW_2025_paper.html> ｜ 数据 <https://github.com/damilab/CaddieSet>
- **许可**：仓库 LICENSE 为 **MIT**（"Copyright (c) 2024 damilab"），README 称其为论文官方数据集。仓库描述的是特征和球飞行数据，没有看到原始视频。
- **数据与方法**：8 名不同水平的球员，用相机式发射监测器采集 1,757 杆（正面 924 杆，沿线 833 杆）。Faster R-CNN + HRNet 提取 **17 个关键点（与 COCO-17 同格式）**，按 bbox 宽度归一化。SwingNet（在 GolfDB 和 CaddieSet 上微调）切分 8 个事件，8 事件准确率 78.0%，去掉 Address/Finish 后为 94.1%。在高尔夫专家指导下定义 15 类指标（肩角、头部位移、站位比、髋转动、左右臂角等），在 8 个事件上展开成 40 个特征。
- **结果**：739 杆训练 / 185 杆测试。NAM 的 DirectionAngle AUC 为 0.8757，SpinAxis AUC 为 0.7851；随机森林的 BallSpeed MSE 为 8.80。基于特征的模型普遍好于直接用图像的 ViT-B/16。案例：1 名业余球员按 NAM 的建议调整前后各打 10 杆，HEAD-LOC 从 -1.07 变为 -0.9，SHOULDER-ANGLE 从 27.07 变为 23.55，落点更集中。这只是单人案例，不能当作效果证据。
- **接入 RallyIQ**：这是最贴合 RallyIQ 现有资产的范式。
  - **事件**：击球帧（已有）+ 引拍极值帧（持拍腕在击球前窗口内的最高点或最后方）+ 回位帧（击球后脚踝速度回落）。
  - **特征**：只取机位有效的 2D 特征（见第 5 节），以躯干长度归一化。
  - **结果变量**：用自己的数据替代"球飞行数据"，包括出球速度（TrackNet 轨迹 + 单应性）、落点深度/离边线距离、该拍是否直接得分或失误。
  - **模型**：已有 GBM 的话就用单调约束 + SHAP。想要 NAM 那样的形状函数，可以用 InterpretML 的 EBM（GitHub `interpretml/interpret`，**MIT**，已读 LICENSE）。这样报告里能写"你的击球点高度每提高 X，平均出球速度变化 Y"，而且 Y 有数据支撑。
  - **风险**：CaddieSet 只有 8 人，特征和结果的相关性偏弱（如 STANCE-RATIO 与球速相关约 0.32）。RallyIQ 必须**按球员划分**训练和测试集。

### 2.3 CoachMe / MotionExpert —— 基于参考的教练指令生成（排名 #3）

- **链接**：<https://arxiv.org/abs/2509.11698> ｜ ACL 2025 <https://aclanthology.org/2025.acl-long.1413> ｜ 代码与数据 <https://github.com/MotionXperts/MotionExpert> ｜ 项目页 <https://motionxperts.github.io>
- **许可**：仓库 LICENSE 为 **Apache-2.0**（已读原文）；数据集以 pkl 形式放在仓库 `./dataset`（22 关节 3D 坐标，由 HybrIK 提取）。网站是 CC BY-SA 4.0。**注意**：模型先在 HumanML3D 上预训练，而 HumanML3D 源自 AMASS，后者的许可是否允许商用需要单独核查。HybrIK 的权重许可也未核查。
- **方法**：学员视频和参考视频 → HybrIK 3D 姿态 → 冻结的 CARL 帧嵌入 + DTW 对齐 → Transformer 定位错误片段（准确率 76.14%）→ GCN 编码关节坐标和朝向 → T5（223M，按项目 LoRA）生成指令。
- **数据**：花样滑冰 4 种跳跃，1 名教练标注，177/40 个视频；拳击直拳/后手直拳，3 名教练标注，163/41 个视频。
- **数字**：G-Eval 上比 GPT-4o 高 31.6%（花滑 1.83 vs 1.39）和 58.3%（拳击 2.20 vs 1.39）。教练评价：花滑 "Good" 26.6%（GPT-4o 20.3%），但 43.8% 为中性、29.7% 为 Bad，和 GPT-4o 持平；拳击 Good 56.0% / Bad 22.0%（GPT-4o 46.3% / 36.6%）。教练反馈"简洁的建议更适合初学者"。
- **接入 RallyIQ**：不直接用它的 T5 生成器（数据量小、3D 输入、项目不同），而是借鉴它的结构：**先对齐，再定位差异最大的时间段，最后只对那一段说话**。RallyIQ 用击球帧作硬锚点，DTW 只在 [-0.8 s, +0.4 s] 窗口内对齐；把"偏差最大的 1–2 个特征 × 所在阶段"写进结构化统计交给 LLM。CARL 代码（<https://github.com/minghchen/CARL_code>，**MIT**，已读 LICENSE）可以在数据量足够时替代原始角度 DTW。

### 2.4 教练一致性基准：Wood 2023（网球发球）+ Gan 2025（乒乓球）（排名 #4）

- **Wood, Reid, Elliott, Alderson, Mian (2023)**，*The expert eye? An inter-rater comparison of elite tennis serve kinematics and performance*，J Sports Sci 41(19):1779–1786，<https://doi.org/10.1080/02640414.2023.2298102>（摘要读自 UWA 机构库 <https://research-repository.uwa.edu.au/en/publications/the-expert-eye-an-inter-rater-comparison-of-elite-tennis-serve-ki/>）。
  - 设计：2 名高水平教练看 **2D 视频回放**（两个机位），给 150 名男子和 150 名女子球员（三个年龄组）的发球在 13 个变量上打 1–7 分，共 7,800 个评分。
  - Krippendorff α：总体发球评分 0.727–0.924，力量/速度 0.720–0.907，节奏 0.744–0.944，躯干动作质量 0.775–1.000，腿部蹬伸 0.731–0.959，背部受伤可能性 0.703–0.934；**肩内旋速度最难评，只有 0.688–0.717**。
  - 许可：期刊论文，版权页未能读取，这里只引用其方法和数字。
- **Gan 等 (2025)**，*Reliability of subjective evaluation in assessing elite table tennis players' performance*，Front. Psychol. 16:1432711，<https://www.frontiersin.org/articles/10.3389/fpsyg.2025.1432711/full>，**CC BY 4.0**。
  - 比赛片段（WTT 2022），5 分制评击球质量、战术行为、竞技姿态。观察者自身重测信度 r = 0.61–0.86，但**观察者之间加权 κ 只有 0.01–0.39**。组内 Kendall's W 为 0.57–0.84，专家组最高；遮住击球结果后一致性下降。
- **接入 RallyIQ**：
  1. **验证协议**：每个检查点请 2–3 名教练，在孤立的击球片段上打 7 分制分数。先算教练之间的 α，再算系统与教练共识的一致性（二次加权 κ 或 α）。**只有当系统-教练一致性不低于教练间一致性的下限，才上线这个检查点。**
  2. **检查点要窄、可观察**：Wood 的教练对"躯干动作、腿部蹬伸"这类可见的宏观动作一致性高，对"肩内旋速度"这类快速、细微的旋转一致性低，这和 2D 姿态能测与不能测的范围几乎重合。Gan 说明"质量/战术"这类宽泛的评价在比赛情境下几乎没有一致性，所以 RallyIQ 不应让 LLM 给"技术质量"打总分。

### 2.5 Poze —— 参考包络 + DTW + 逐关节 z 分数（排名 #5）

- **链接**：<https://arxiv.org/abs/2411.05734>（2024，板球击球）
- **许可**：没有代码仓库。论文只作方法参考，按描述自行实现即可，不涉及代码许可。
- **方法**：MotionBERT 把视频提升为 17 关节 3D 姿态 → 按身体比例归一化 → DTW 时间对齐。用教练或职业球员的视频建"理想参考"，每种技术约 30 个样本，记录每个关节 DTW 对齐距离的均值和方差。新视频算出逐关节 z 分数，低于阈值的关节足够多就判"好"，否则判"坏"。
- **数据和数字**：287 个标注视频，4 类技术，教练给出 4 个属性。论文称在每个属性上平均都优于 IG-VLM（GPT-4V、LLaVA-v1.6-7b 作骨干），但具体准确率只在图里，正文没有给数值。只做二分类。
- **接入 RallyIQ**：这是**第一版"与参考对比"最该做的方案**。
  - 不做 3D 提升，直接用 2D 有效特征。
  - 按"击球类型 × 机位（底线后近端/远端/侧面）× 帧率档"建参考包络，参考由教练或高水平球员**用同样的设备和机位**录制。
  - 输出"偏离参考包络最多的 1–2 个特征 + 所在阶段 + z 值"，z 值进入置信度计算，**不输出好/坏标签**。
  - 第二种参考是**用户自己的历史**：取最稳定或结果最好的击球（按 CaddieSet 式的结果变量）作个人包络。同一用户的机位较稳定，系统误差大部分会互相抵消。
  - MotionBERT 代码为 **Apache-2.0**（已读 LICENSE），但官方权重在 H36M 等数据集上训练，商用前需核查权重的数据许可；而且 AthleticsPose 显示 H36M 训练的 lifter 在真实运动中误差很大（见 4.2）。

### 2.6 ExpertAF —— 从教练评语弱监督生成可执行反馈（排名 #6）

- **链接**：<https://arxiv.org/abs/2408.00672> ｜ 项目页 <https://vision.cs.utexas.edu/projects/ExpertAF/> ｜ 代码 <https://github.com/thechargedneutron/ExpertAF>
- **许可**：代码 **Apache-2.0**（已读 LICENSE）。训练/测试数据放在 Google Drive，派生自 **Ego-Exo4D**。Ego-Exo4D 文档（<https://docs.ego-exo4d-data.org/getting-started/>）要求先在 lab22.ai 签署许可协议，称协议"涵盖研究用途与商业用途，并有再分发等限制"。协议正文未读，**不要假设派生数据可以直接商用**。
- **方法**：输入学员视频 + 3D 姿态（17 关节，与 COCO 一致）。Llama3-70B 把 Ego-Exo4D 的专家评语总结并解析成"6 个身体区域 × 需改进/正确/未提及"。同一身体区域在一条片段里被标为错误、在另一条里被标为正确，就配成一对；按 PA-MPJPE 最小做时间对齐，保留 top-k 对。基于 LLaVA 架构，用 `<pose1>/<pose2>` 分别输入学员和专家特征，输出评语、检索专家示范或生成纠正后的姿态。活动：足球、篮球、攀岩。
- **数字**：摘要称在已有指标和人类偏好研究上都优于强视觉-语言模型，人评中最多高出现成视频模型约 3 倍。具体表格数值未能抓取。另有人工核验的金标准测试集。
- **接入 RallyIQ**：不用它的模型，借用它的**标注生产线**。RallyIQ 一旦请教练对片段写自由评语，就用 LLM 把评语映射到固定的"检查点 × 正确/需改进/未提及"标签，用来训练每个检查点的 GBM 判别器，并构造"同一检查点一对一错"的对比样本，用于参考检索。这样比让教练逐项打分便宜得多，但必须保留一个人工核验子集。

### 2.7 羽毛球生物力学先验：Li 2023（杀球，Vicon）+ Huang 2025（高远球，IMU）（排名 #7）

- **Li, Li, Zhang, Shan (2023)**，*Applied Sciences* 13(22):12488，<https://www.mdpi.com/2076-3417/13/22/12488>，**CC BY 3.0**。
  - 14 名熟练者 vs 10 名新手；Vicon 10 台相机、200 fps、59 个标记点（含拍和球）。
  - 熟练者对新手：球最大速度 +60.2%；击球时拍面角约 61° vs 约 108°；X-factor 43.4° vs 24.7°；肩屈伸 ROM 69.7° vs 25.3°；肩外展/内收 ROM 27.2° vs 8.2°；肩旋转 ROM 185.4° vs 65.7°；肘屈伸 ROM 83.5° vs 48.9°；腕屈伸 ROM 140.4° vs 94.4°。熟练者呈现"躯干内旋 → 肩内旋 → 伸肘 → 屈腕"的四节段鞭打顺序。
- **Huang 等 (2025)**，*BMC Sports Sci Med Rehabil* 17:118，<https://doi.org/10.1186/s13102-025-01163-w>，**CC BY-NC-ND 4.0**。
  - 正手后场高远球，22 名新手 vs 23 名有经验者，17 个 IMU，100 Hz。新手在髋、大腿、小腿、肩的 ROM 和加速度极值反而更大，说明动作"多余、不经济"；有经验者前臂峰值加速度更高。
- **接入 RallyIQ**：这些数据告诉我们**往哪个方向看**，不提供 2D 阈值。
  - "侧身/转体充分"（X-factor 的 2D 代理：肩线投影宽度比）
  - "伸肘到位"（手臂伸展比）
  - "动作经济性"（下肢多余的垂直振荡）
  - 3D ROM 数值在 2D 投影下会被系统性压缩或放大，**必须在 RallyIQ 自己的机位上用参考包络重新标定**。

### 2.8 TAGS —— 从 3D 关键点直接用 LLM 生成网球指导（补充）

- **链接**：ICCV 2025 Workshop <https://openaccess.thecvf.com/content/ICCV2025W/AMFG/papers/Wang_Generating_Tennis_Action_Instruction_Based_on_a_Large_Language_Model_ICCVW_2025_paper.pdf>
- **许可**：论文没有给出代码或数据链接，也没有声明许可。
- **方法和数据**：STC-Former 提取 3D 关键点 → 每 5 帧取 1 帧、保留 4 位小数，转成文本 → Qwen2.5-7B LoRA 微调，从稳定性、协调性、发力、技术执行、节奏 5 个维度输出点评。约 3,000 个"视频-问题-反馈"三元组，由 DeepSeek 起草，20 名教练修改，10 名资深教练终审。
- **数字**：10 名教练看 20 个片段打 5 分制，准确性 4.62（人类参考 4.70），专业性 4.75（4.85），可读性 4.80（4.65）。偏好研究中教练选 TAGS 56.0%，ChatGPT-4o 26.5%。作者承认偶有幻觉，训练建议不够具体。
- **对 RallyIQ 的意义**：说明"LLM 读姿态序列写评语"在主观评分上能接近教练，但准确性仍是短板。RallyIQ 现有的"LLM 只读结构化统计"路线更稳妥，**不要把原始关键点序列直接交给 LLM**。

---

## 3. 反证与负面结果：为什么不要发布"技能等级"标签

| 研究 | 设置 | 结果 | 对 RallyIQ 的含义 |
|---|---|---|---|
| **Player-Disjoint Multi-Task Tennis Stroke Analysis**（arXiv 2606.15992，2026） | MediaPipe 13 个动力链关键点，Transformer 多任务，**按球员留一交叉验证**（21 折） | 击球类型 balanced acc 65.4%；方向 37.8%；**姿态质量 balanced acc 50.56%（约等于随机）**；好/坏姿态的运动学差异只有 \|d\| = 0.341。标签来自单一标注者，反馈规则自己标注为 "heuristic_unvalidated"。代码"发表后公开"，无许可。 | 用单目姿态直接做"好/坏"二分类，在按人划分的测试集上接近随机。RallyIQ 应该输出具体检查点，而不是质量标签。 |
| **SkillFormer**（arXiv 2505.08665，Ego-Exo4D 熟练度） | 4 级（新手 → 后期专家），多视角视频 | 总体 47.5%（多数类 31.1%）；篮球 77.9%，但舞蹈在所有配置下都低于多数类 | 即使多视角、实验室级数据，4 级技能估计也不到一半准确，而且随项目波动很大。 |
| **BASKET**（arXiv 2503.20781，篮球） | 3.2 万名球员，20 项技能 × 5 级 | 最佳模型 28.5%（随机 20%）；简化 3 级人类实验中模型 41%，专家 66%（最高 72%）；跨联赛泛化下降超过 4%。仓库 <https://github.com/yulupan00/BASKET> **没有 LICENSE 文件，保留所有权利**。 | 技能等级本身就难判，专家之间也只有中等一致。 |
| **Tennis SDTW**（IJACSA 2024，<https://thesai.org/Downloads/Volume15No11/Paper_19-Tennis_Action_Evaluation_Model.pdf>） | OpenPose 2D + 13 个肢体旋转角 + 分段 DTW，与模板视频比 | 报告 97.6% 准确率，但"好/中/差"由**相似度分数区间**定义，**没有任何与教练评分的对比**；无代码 | 典型的循环论证。RallyIQ 的 DTW 分数必须用教练标签做外部验证。 |
| **多视角高尔夫挥杆分析与纠正**（The Visual Computer 2026，<https://link.springer.com/article/10.1007/s00371-026-04818-y>） | 双机位 MediaPipe + DLT + SVM 分相 + 规则纠错 | 与 2 名 PGA 教练的纠错一致率 85.3%，κ = 0.79；但只有 **15 杆**，并报告 MPJPE 8.77 mm（对 MediaPipe 双目重建来说**不太可信**），无代码 | 规则检查点可以和教练高度一致，但样本太小、数字可疑，只能作为"规则路线可行"的弱证据。 |
| **ChainBMD**（<https://github.com/fangluoning/ChainBMD>，**MIT**，已读 LICENSE） | MultiSenseBadminton 传感器数据，链式 GCN + Transformer + LRP | 默认**按样本随机划分** 70/20/10，准确率 0.8777。仓库提供 `--subject-split`，但默认数字不是按人划分得到的 | 提醒：同一球员的拍在训练集和测试集里同时出现会严重高估效果。RallyIQ 所有检查点模型都必须按球员划分。 |
| **Li 等 2026 羽毛球动作识别与质量评估**（Intelligent Data Analysis，<https://journals.sagepub.com/doi/10.1177/1088467X251353444>） | 姿态跟踪 + SlowFast 孪生网络打质量分 | 摘要只报识别和跟踪指标（识别 Top-1 83.08%），**没有与专家评分的相关性**；付费墙、无代码 | 质量分没有外部效度证据，不能参考。 |

**结论**：RallyIQ 可以发布"相对你自己"和"相对参考包络"的**具体检查点**和"**稳定性**"（同类击球的检查点离散度）。不要发布"你是中级水平"这类判断。如果确实想给一个等级，用**结果数据**（出球速度、落点深度分布、主动失误率）来给，并明确说明它基于结果而不是技术。

---

## 4. 单目 2D 姿态测关节角的陷阱（定量）

### 4.1 外部证据

1. **多视角三角化也有约 9° 误差**：Fukushima 等 2024（Sports Engineering 27:19，<https://link.springer.com/article/10.1007/s12283-024-00460-w>，**CC BY 4.0**）用 OpenPose 2D 加 12 台相机三角化，对比 Vicon。关节角 MAE：运动类动作 9.0 ± 3.3°，田径类 9.7 ± 4.7°；**肘误差最大**，网球反手左肘 18.2°，站立时右肘 18.5°。肘、腕常被躯干遮挡。**单目只会更差**。
2. **侧面明显优于正面/背面，小目标更差**：AthleticsPose（MMSports@ACMMM 2025，<https://arxiv.org/abs/2507.12905>）以 Theia3D 为真值，在田径动作上：支撑腿膝角 RMSE 侧面约 4.8°，正面/背面约 7.2°；MPJPE 侧面 31.4 mm、正背面 36.3 mm，人物从"大"变"小"时 33.3 → 42.6 mm。**投掷类动作的上肢误差很大**，受试者之间的膝角差异被压缩，**两名受试者被误判为显著不同**；H36M 训练的 lifter 在这里 MPJPE 约 149 mm。仓库 <https://github.com/SZucchini/AthleticsPose> 的 GitHub 许可显示为 NOASSERTION，README 待办里"Add license for codes"仍未完成，**按许可不明处理**。
3. **网球场景的单目 3D 不一致**：CalTennis（arXiv 2606.20542，2026，Caltech）有 40 名球员、51 小时、2–6 台 iPhone、60 Hz，用多视角互相不一致的程度作为单目误差的下界。最佳 PA-MPJPE 约 84 mm（PromptHMR），全局平移误差约 0.94 m；各模型都难以处理深度、足部接触和体型。数据集 <https://huggingface.co/datasets/demalenk/caltennis> 标注为 **CC BY-NC 4.0**（非商用，可用于内部评测，**不能用于商用训练**）。
4. **Sports2D 作者的总结**：验证研究少且结论矛盾，踝最差，被遮挡一侧更差，动态任务需要 ≥60 fps，只有平面运动可信。
5. **教练评分本身也有上限**（见 2.4）：肩内旋这类快速旋转，教练看 2D 视频的一致性也只有 α ≈ 0.69–0.72。

### 4.2 RallyIQ 特有的误差来源（按影响排序）

| 来源 | 机制 | 量级估计 | 缓解办法 |
|---|---|---|---|
| **出平面运动（投影压缩）** | 2D 角是 3D 角在像平面上的投影。底线后机位里，杀球的"向前伸肘"、弓步的"屈膝"、躯干前倾都沿深度方向，被严重压缩；侧面机位里转体（X-factor）沿深度方向 | 可能达到几十度，取决于夹角；同一动作换个机位可能得到相反结论 | **按指标 × 机位 × 球员朝向做门控**（第 5 节）；投影后的肢体长度明显短于该球员自身最大值时（例如前臂投影 / 前臂最大投影 < 0.7）判为出平面，降低置信度 |
| **小目标像素噪声** | 节段方向误差约为 √2·σ/L（σ 为关键点噪声的像素数，L 为节段像素长度） | 远端球员身高约 150 px 时前臂约 22 px，σ = 3 px 时单节段约 11°，关节角约 15°；近端球员身高约 400 px 时前臂约 58 px，约 4°/6° | 远端球员默认只报告位置/步法类指标；角度类按 bbox 高度分档设置置信度 |
| **帧率与运动模糊** | 杀球最后加速只有几十毫秒；30 fps 采样间隔 33 ms，60 fps 为 16.7 ms；室内自动曝光下持拍臂严重模糊，击球附近的腕关键点置信度骤降 | 30 fps 下"峰值伸肘时刻/动力链时序"基本无法测；60 fps 下勉强 | 时序类指标（动力链顺序、峰值时刻差）**不报告**；击球附近持拍臂关键点用前后帧插值并标为低置信度；建议用户用 60 fps，手机尽量提高快门速度 |
| **广角畸变（未校正）** | DJI Osmo Action 等广角画面边缘桶形畸变，直线肢体被弯曲；单应性在边缘也会失真 | 边缘区域的角度与步幅系统性偏差，大小取决于镜头和模式 | 按机型/模式标定一次内参，**只对关键点和球场线点做去畸变**（成本很低）；Sports2D 也有 `distortions` 参数 |
| **COCO-17 缺手、脚、球拍** | 没有手指、脚尖/脚跟、球拍关键点 | 腕屈伸、前臂旋前、拍面角、握拍、踝角**根本无法测** | 报告中明确列出"本系统不评估：握拍、手腕、拍面"；将来可加 halpe26（body_with_feet）或球拍关键点模型 |
| **左右互换 / 遮挡** | 背对镜头时左右容易混淆；双打搭档遮挡；身体遮挡持拍臂 | 单帧角度跳变数十度 | 时间一致性检查 + Hampel 去异常值；以持拍手（由击球帧时离球最近的腕确定）为锚做左右一致化 |
| **滤波削峰** | 6 Hz Butterworth 会削平持拍臂峰值；数值微分会放大抖动（网球 2026 论文中加入加速度特征反而变差） | 峰值角度/速度系统性偏低 | 持拍臂用 one-euro 或更高截止频率；不报告加速度类指标 |
| **3D 提升不是解药** | H36M 训练的 lifter 在真实运动中 MPJPE 约 116–149 mm（AthleticsPose）；网球场景中各单目 3D 模型跨视角不一致（CalTennis） | 转体角等 3D 量误差大，受试者之间的差异被压缩 | 3D 提升只用于**定性**判断（例如是否明显侧身），不输出度数 |

---

## 5. 方法对比：DTW 关节角 vs 对比学习嵌入 vs 规则检查点

| 方法 | 代表 | 优点 | 缺点 | RallyIQ 建议 |
|---|---|---|---|---|
| **DTW + 关节角/归一化坐标** | Poze、Tennis SDTW、CoachMe 的对齐步骤 | 不需要训练，可解释，能指出偏差在哪一段、哪个特征 | 对机位、体型、噪声敏感；DTW 会把节奏差异"吃掉"；需要同机位参考 | **第一版主力**。以击球帧为锚点，加 Sakoe-Chiba 带宽约束（约 10% 窗长）；低置信关节做掩码；输出逐特征 z 分数 |
| **对比学习帧嵌入** | CARL（CVPR 2022，**MIT**）；Collins 2023 轻量对比对齐（<https://arxiv.org/abs/2303.04244>，Penn Action Kendall's τ 0.944，无代码）；VIFSS 2025 视角不变表示（<https://arxiv.org/abs/2508.10281>，花滑 F1@50 > 92%，无代码） | 对噪声和视角更稳健，适合大规模检索相似击球 | 嵌入距离难以直接解释成"哪里错了"；需要大量数据 | **第二阶段**：击球数达到上万后，用于"找和你最像的参考击球"和对齐，解释仍回到可测特征 |
| **规则检查点** | CaddieSet 的专家特征、高尔夫多视角规则模块、Sports2D 的角度 | 可解释，可以逐条与教练对标，便于做置信度门控 | 阈值要靠标定；覆盖面有限 | **与 DTW 并用**：检查点决定"说什么"，DTW/参考包络决定"偏差多大" |
| **端到端 AQA / LLM 读关键点** | TAGS、ExpertAF、SkillFormer | 文字流畅，覆盖面广 | 幻觉，缺少外部效度，许可复杂 | **不用作判断来源**；LLM 只负责把结构化结果写成文字 |

---

## 6. RallyIQ 可发布的"技术反馈"规格（建议）

### 6.1 检查点清单与机位有效性矩阵（羽毛球）

图例：✅ 可报告（中高置信度）；⚠️ 仅定性或低置信度；❌ 不报告。"底线后近端"指背对镜头的近端球员，"底线后远端"指面向镜头的小目标球员。

| 检查点（2D 代理） | 计算 | 底线后近端 | 底线后远端 | 侧面 | 最低 fps | 依据 |
|---|---|---|---|---|---|---|
| **击球点高度**（高远/吊/杀） | 击球帧时持拍腕高于头顶的距离 / 躯干长度；可与 TrackNet 击球点交叉验证 | ✅ | ⚠️ | ✅ | 30 | 垂直方向投影稳定；Li 2023 熟练者击球点更高更靠前 |
| **非持拍手引导** | 引拍窗口内非持拍腕是否高过肩，持续多少帧 | ✅ | ⚠️ | ✅ | 30 | 垂直方向，宏观动作 |
| **手臂伸展**（击球时） | 肩-腕距离 / 该球员上臂+前臂投影长度的最大值 | ⚠️（伸肘沿深度方向） | ❌ | ✅ | 60 | Li 2023 肘 ROM 差异；Fukushima 肘误差最大 |
| **侧身/转体程度**（X-factor 代理） | 引拍时肩线投影宽度 / 该球员正面肩宽；侧面机位反之 | ✅（定性：侧身/未侧身） | ⚠️ | ⚠️ | 30 | Li 2023 X-factor 差异；只给定性结论 |
| **弓步步幅/深度** | 脚踝 → 单应性 → 米；步幅 / 腿长 | ✅（需去畸变） | ✅（需去畸变） | ✅ | 30 | 脚在地面上，单应性有效，与角度无关 |
| **弓步膝屈角** | 髋-膝-踝 2D 角 | ❌（沿深度方向） | ❌ | ✅（矢状面） | 30 | AthleticsPose：侧面膝角约 4.8° RMSE |
| **回位时间/路线** | 击球后脚踝中点回到中心区域的时间（单应性坐标） | ✅ | ✅ | ✅ | 30 | 纯位置类指标，最稳健 |
| **启动/垫步时机** | 对手击球帧前后髋部垂直振荡的相位 | ⚠️ | ⚠️ | ⚠️ | 60 | 时序精度受帧率限制 |
| **动作经济性** | 同类击球中下肢垂直振荡、多余步数 | ✅ | ⚠️ | ✅ | 30 | Huang 2025：新手下肢 ROM 和加速度反而更大 |
| **稳定性** | 同类击球各检查点的四分位距 | ✅ | ✅ | ✅ | 30 | 与机位无关的相对量 |
| 腕/前臂旋前/拍面/握拍 | — | ❌ | ❌ | ❌ | — | COCO-17 没有手部和球拍关键点 |
| 动力链时序（毫秒级） | — | ❌ | ❌ | ❌ | ≥120 | 30–60 fps 不足；教练评肩内旋的一致性也低 |

**机位判定**：用球场单应性反推相机位置（底线后或侧面、高度、距离）；用肩线/髋线方向和移动方向估计球员朝向；两者合起来得到"运动平面与像平面的夹角"，套用上表的门控规则。

### 6.2 置信度（每条指标、每份报告都要带）

```
conf = V(指标, 机位, 朝向) × Q(RTMO 关键点均分, 涉及关节, 窗口帧) × S(人物 bbox 高度像素) × F(fps, 指标所需 fps) × N(聚合击球数)
- V：查 6.1 表，✅ = 1.0，⚠️ = 0.5，❌ = 0（直接不报告）
- S：< 120 px → 0.3；120–250 px → 0.7；> 250 px → 1.0（阈值需用自有数据标定）
- N：< 5 拍不报告；5–10 拍 → 0.7；≥ 10 拍 → 1.0
- 输出三档：可靠（≥0.6）/ 仅供参考（0.3–0.6）/ 不报告（<0.3），并附 bootstrap 区间（跨拍重采样）
```

### 6.3 交给 LLM 的结构化统计（示例）

```json
{
  "stroke_type": "forehand_clear",
  "camera": {"view": "behind_baseline", "player_side": "near", "fps": 30, "undistorted": true},
  "n_strokes": 14,
  "checkpoints": [
    {"id": "contact_height", "value_median": 0.42, "unit": "torso_len", "iqr": [0.31, 0.55],
     "ref_envelope": {"source": "coach_ref_behind_near_30fps", "z": -1.8},
     "self_best": 0.61, "confidence": "reliable", "evidence": "Li2023 direction; coach-validated α=…"},
    {"id": "elbow_extension", "confidence": "not_reported",
     "reason": "out_of_plane_for_this_view", "suggest": "side_camera"}
  ],
  "not_assessed": ["grip", "wrist", "racket_face", "kinetic_chain_timing"]
}
```

LLM 写作规则：
- 只对 `reliable` 的检查点给具体建议；`reference` 档只能用"可能 / 建议观察"这类措辞。
- `not_reported` 的检查点要说明原因，并给出改善办法（换侧面机位、用 60 fps）。
- 不输出单拍角度数字，也不输出技能等级。
- 每份报告最多给 1–2 条重点建议（CoachMe 的教练反馈：简洁更适合初学者）。

### 6.4 验证路线（上线前）

1. **录参考库**：请教练或高水平球员按 RallyIQ 的设备和机位（底线后/侧面 × 30/60 fps × 手机/DJI）录制每种击球 ≥30 拍（Poze 的规模），建参考包络。
2. **标定一致性**：每个检查点抽 100–300 拍，请 2–3 名教练在孤立片段上打 7 分制分数，计算 Krippendorff α（Wood 2023 的目标约 0.7–0.9）。
3. **系统 vs 教练**：系统分数与教练共识之间的二次加权 κ 或 Spearman 相关，**不低于教练间 α 的下限**才上线；**按球员划分**交叉验证（吸取 ChainBMD 默认划分和网球 2026 论文的教训）。
4. **弱监督扩展**：收集教练自由评语，用 ExpertAF 式的 LLM 解析生成检查点标签，人工核验其中 10–20%。
5. **结果关联**：参考 CaddieSet，用 EBM/GBM + SHAP 验证每个检查点和结果变量（出球速度、落点深度、失误率）是否相关。与结果无关的检查点，即使教练认可，在报告里也要降低优先级。

---

## 7. 许可汇总

| 条目 | 链接 | 许可 | 核查方式 / 备注 |
|---|---|---|---|
| Sports2D | github.com/davidpagnon/Sports2D | BSD-3-Clause | 读过 LICENSE；默认 RTMPose 权重许可另查 |
| CaddieSet | github.com/damilab/CaddieSet | MIT | 读过 LICENSE；仓库即数据集 |
| CoachMe / MotionExpert | github.com/MotionXperts/MotionExpert | Apache-2.0 | 读过 LICENSE；HumanML3D/AMASS 预训练与 HybrIK 的许可另查；网站 CC BY-SA 4.0 |
| CARL | github.com/minghchen/CARL_code | MIT | 读过 LICENSE |
| ExpertAF | github.com/thechargedneutron/ExpertAF | 代码 Apache-2.0 | 读过 LICENSE；数据派生自 Ego-Exo4D，需签协议（正文未读） |
| Ego-Exo4D（SkillFormer、TechCoach、ExpertAF 的数据源） | docs.ego-exo4d-data.org | 自定义许可协议（lab22.ai 签署） | 文档称涵盖研究和商用，并有再分发限制；协议正文未读 |
| MotionBERT | github.com/Walter0807/MotionBERT | 代码 Apache-2.0 | 读过 LICENSE；权重训练数据许可另查 |
| InterpretML（EBM） | github.com/interpretml/interpret | MIT | 读过 LICENSE |
| ChainBMD | github.com/fangluoning/ChainBMD | MIT | 读过 LICENSE；依赖 MultiSenseBadminton 数据 |
| AthleticsPose | github.com/SZucchini/AthleticsPose | 不明（GitHub 显示 NOASSERTION，README 待办"Add license for codes"未完成） | 商用前需联系作者 |
| CalTennis | huggingface.co/datasets/demalenk/caltennis | CC BY-NC 4.0 | HF 元数据标签；非商用 |
| BASKET | github.com/yulupan00/BASKET | 无 LICENSE 文件，保留所有权利 | 已确认 LICENSE 为 404 |
| Poze / TAGS / Tennis 2026 / SkillFormer / TechCoach / Collins 2023 / VIFSS | 见正文 | 无代码或未给出许可 | 仅作方法参考 |
| Li 2023（Appl Sci） | mdpi.com/2076-3417/13/22/12488 | CC BY 3.0 | 出版页 |
| Huang 2025（BMC SSMR） | doi.org/10.1186/s13102-025-01163-w | CC BY-NC-ND 4.0 | 出版页 |
| Fukushima 2024（Sports Eng） | doi.org/10.1007/s12283-024-00460-w | CC BY 4.0 | 出版页 |
| Gan 2025（Front Psychol） | doi.org/10.3389/fpsyg.2025.1432711 | CC BY 4.0 | 出版页 |
| Wood 2023（J Sports Sci） | doi.org/10.1080/02640414.2023.2298102 | 未核查（出版页无法访问） | 只引用摘要数字 |

---

## 8. 其他看过但价值较低的条目

- **TechCoach**（AAAI 2026，<https://arxiv.org/abs/2411.17130>）：EE4D-DescCoach 数据集（4,843 段，篮球/足球/攀岩）。**不使用姿态**；评分 Spearman ρ 72.46；数据和代码"将公开"。对 RallyIQ 价值有限，可以参考它的"技术要点 × 身体部位"标注维度。
- **Tennis doubles 分析（NUS 本科论文，arXiv 2507.02906）**：仅姿态的 GCN 判断正反手，AUC 约 0.68–0.70，低于基于图像裁剪的 CNN。说明缺少球拍和球的信息时，姿态的判别力有限。
- **BST**（arXiv 2502.21085）：羽毛球击球类型识别（骨架 + 羽毛球轨迹 + 球场），属于动作识别，不是质量评估。

---

## 参考链接（按出现顺序）

- Sports2D: https://github.com/davidpagnon/Sports2D ; https://joss.theoj.org/papers/10.21105/joss.06849
- CaddieSet: https://arxiv.org/abs/2508.20491 ; https://github.com/damilab/CaddieSet
- CoachMe: https://arxiv.org/abs/2509.11698 ; https://github.com/MotionXperts/MotionExpert ; https://motionxperts.github.io
- CARL: https://github.com/minghchen/CARL_code
- Wood 2023: https://doi.org/10.1080/02640414.2023.2298102 ; https://research-repository.uwa.edu.au/en/publications/the-expert-eye-an-inter-rater-comparison-of-elite-tennis-serve-ki/
- Gan 2025: https://www.frontiersin.org/articles/10.3389/fpsyg.2025.1432711/full
- Poze: https://arxiv.org/abs/2411.05734
- ExpertAF: https://arxiv.org/abs/2408.00672 ; https://vision.cs.utexas.edu/projects/ExpertAF/ ; https://github.com/thechargedneutron/ExpertAF
- Ego-Exo4D 许可流程: https://docs.ego-exo4d-data.org/getting-started/
- Li 2023: https://www.mdpi.com/2076-3417/13/22/12488
- Huang 2025: https://doi.org/10.1186/s13102-025-01163-w
- TAGS: https://openaccess.thecvf.com/content/ICCV2025W/AMFG/papers/Wang_Generating_Tennis_Action_Instruction_Based_on_a_Large_Language_Model_ICCVW_2025_paper.pdf
- Tennis player-disjoint 2026: https://arxiv.org/abs/2606.15992
- SkillFormer: https://arxiv.org/abs/2505.08665
- BASKET: https://arxiv.org/abs/2503.20781 ; https://github.com/yulupan00/BASKET
- Tennis SDTW: https://thesai.org/Downloads/Volume15No11/Paper_19-Tennis_Action_Evaluation_Model.pdf
- Golf multi-view 2026: https://link.springer.com/article/10.1007/s00371-026-04818-y
- ChainBMD: https://github.com/fangluoning/ChainBMD
- 羽毛球 IDA 2026: https://journals.sagepub.com/doi/10.1177/1088467X251353444
- Fukushima 2024: https://link.springer.com/article/10.1007/s12283-024-00460-w
- AthleticsPose: https://arxiv.org/abs/2507.12905 ; https://github.com/SZucchini/AthleticsPose
- CalTennis: https://arxiv.org/abs/2606.20542 ; https://huggingface.co/datasets/demalenk/caltennis
- MotionBERT: https://github.com/Walter0807/MotionBERT
- InterpretML: https://github.com/interpretml/interpret
- Collins 2023: https://arxiv.org/abs/2303.04244 ; VIFSS: https://arxiv.org/abs/2508.10281
- TechCoach: https://arxiv.org/abs/2411.17130
