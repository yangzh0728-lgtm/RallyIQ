# 按训练线程整理的可执行建议（2026-11-28 网上调研）

基于 RallyIQ main 503aea2 的代码核查。详细依据见 `../2026-11-28-web-research.md` 和 `code-mapping.md`。许可证红线：GPL/AGPL/非商用/无许可证的代码和权重只借思路或仅内部评测。

## 击球检测（Keep adding training data and improve hit detection）
1. 最大杠杆（PLAN 步骤 B 已点名）：`events/learned.py:89-92` 的 dir_in/out_x/y 是图像单位向量。改成相对击球人或相对球网方向（不需要 H），或者用 H 投到球场平面（`ShuttleObs.court_xy` 目前从未填充）。依据：Beyond the Premier（CVPRW 2024）——转播训练的事件检测在单机位非职业画面上紧 mAP 61.8→19.6；相机无关的射线特征（Where Is The Ball，CVPRW 2025）能泛化。
2. 挥拍证据：Hsu 等（Sensors 2024）规则“一个挥拍段最多一个击球、没挥拍不算击球”，精度 0.588→0.897，F1 0.723→0.905（召回 0.936→0.913）。RallyIQ 的 `pose_hits.swing_curve` 已有但默认关闭且只补漏。建议把腕速 / p_swing 作为打分器特征（软约束，远端球员 DJI 上约 23% 帧缺失），并在 `hits.py:177-188` 按挥拍段合并。
3. 后处理：先对每个候选打分，再高斯平滑（σ≈3）+ 峰值检测（lRomul，SoccerNet BAS 2023 冠军，MIT），需在贪心合并之前打分。
4. 第二个业余测试集：GitHub kwyoke/Badminton-hit-detection，业余单打 + 业余双打、底线机位、击球帧标注（Google Drive）。无许可证，仅内部评测。
5. 以后的大项：AdaSpot（CVPR 2026，MIT，HF 权重）或 E2E-Spot（BSD-3）训练“击球”单类 RGB 检测作第二候选源；或按论文复现 UMEG-Net（AAAI 2026，姿态+球+场角图网络，ShuttleSet 小样本事件 F1 49.2 vs E2E-Spot 42.7，仓库无许可证）。不要用 T-DEED（GPL-3.0）。

## 羽毛球跟踪（Train shuttle tracking model）
1. 标注规则（零成本）：点拖影的中点，不点前沿。BlurBall（CVPRW 2026，MIT）只改这一点，TrackNetV3 F1 93.74→95.93（乒乓球数据）。现在 `label_tool.py` 和 `shuttle-finetune-guide.md` 写的是“点在球上”。
2. 微调加遮挡增强（TOTNet，CVIU 2026，MIT）：随机用人体/球拍块遮住球；完全遮挡帧准确率 0.63→0.80。接入 `training.py:386-396`。按可见性加权的损失需要先在 `evaluation/schema.py` 里把 visible 从 bool 扩成 可见/遮挡/出画。
3. 代码里发现的小不一致：训练每段标注 clip 取一个中值背景（`training.py:137`），推理按机位片段取。应对齐。
4. 伪标签：WASB（nttcom/WASB-SBDT，BMVC 2023，MIT，Drive 上有羽毛球权重，F1 93.1）是结构不同的第二检测器，只在它与 TrackNetV3 一致时采纳自动标签。现在 auto_label 比较的是同一网络的两个版本，错误相关。
5. RacketVision（AAAI 2026）：中值背景 + 4 帧 + 多项目联合训练让 TrackNetV3 羽毛球 mAP@50 57.8→83.1；其球拍框可用于屏蔽手臂/球拍误检。代码 MIT，HF 权重无许可证，仅内部评估。
不采用：TrackNetV5（两个版本均无许可证或专有，比 V3 提升不到 1 个点）；ETH shuttle_detection（AGPL）。

## 球员跟踪与击球人（Train player tracking and hitter ID）
1. 球拍关键点：RacketVision（OrcustD/RacketVision，代码 MIT）羽毛球拍 5 点姿态 PCK@0.2 88.5（多项目模型，单项目 82.1）。击球人以拍头为主、手腕为辅；现在 `events/players.py:81-100` 的拍头是 腕+0.7×(腕−肘) 猜的。HF 权重无许可证、训练画面是 YouTube 转播 → 先内部评估，上线前用自家帧重训。
2. 离线 tracklet 拆分/合并：GTA-Link（sjc042/gta-link，MIT），SportsMOT IDF1 79.8→86.5。加我们的先验：ID 不过网、每侧最多 2 人。接入 `perception/players/runner.py:174-177`。现在缺：段内拆分、搭档互换（P1↔P3）修复；外观只有 HSV 直方图。它默认的 ReID 权重（Deep-EIoU 的）无许可证，需要自己的或别的嵌入模型。
3. 同色球衣时的平局打破：只用姿态的“运动学指纹”（骨长比、持拍手、站宽）。网球发球数据（CC BY 4.0）在 14 人闭集上 99.2%，当作特征，不当识别器。
4. 用关键点参与关联的 tracker：CAMELTrack（Apache-2.0，HF 权重 Apache-2.0），SportsMOT HOTA 80.4，需在双打片段上训练。
注意：双打论文 Bridging the Gap（arXiv 2508.13507）常被引用的 0.6686 其实是“是否击球”帧准确率，不是击球人准确率；仓库无许可证。球场 ROI 过滤路人 RallyIQ 已做。

## 姿态与步法（Train player pose and footwork）
1. 远端球员精修：`perception/players/pose.py:266-267` 的远端二次推理只“补漏人”，已检到但关键点差的不会被改善。对远端/小框做 top-down RTMW-x 384×288（mmpose，Apache-2.0，直接下 .pth），133 点全身含脚跟、大脚趾、小脚趾（COCO-WholeBody 足部 AP 79.6），split-step 离地/落地和触地点不再靠“脚踝 + 框高偏移”。备选 ViTPose++（HF transformers，权重 Apache-2.0）。
2. split-step 参照：顶级男单在对手击球后约 0.24–0.25 s 离地（30fps 约 7–8 帧），站宽约身高 0.5 倍（PMC 2024–25，3 人）。只作展示参照，不作硬阈值。
3. 如果要做 3D 技术分析：GEM-X（NVlabs，代码 Apache-2.0，权重 NVIDIA Open Model License 可商用）或 SAM 3D Body（SAM License，可用 2D 关键点作提示）。不要 SMPL 系（WHAM/GVHMR/PromptHMR/SMPLer-X 非商用）和 Sapiens（v1 非商用，v2 禁止生物特征处理）。评估看关节角和时相，不看 MPJPE；单目角速度不可靠。
4. 触地时序真值：MultiSenseBadminton（Sci Data 2024）有足底压力鞋垫 + 视频，数据许可证未核实。

## 击球类型（Train stroke type classifier）
1. 便宜修正：学习模型在回合中间预测出“发球”时，标记为“可能是合并的回合”（PLAN 步骤 C 的已知问题），而不只是屏蔽。接入 `strokes/classify.py:76-84`；规则后端已禁止中间发球。
2. 前后拍上下文：TemPose-TF-ASF（arXiv 2605.02558）ShuttleSet 31 类 0.835→0.854。`strokes/README.md:151` 记录 RallyIQ 试过一次（60.9% vs 63.6%），未记录是否 out-of-fold。值得在 v3 上用严格 OOF 重试一次。
3. 机位无关：`strokes/context.py:52-56` 的 out_vx/out_vy/in_vy 是图像方向特征，与击球检测同一问题，改成相对击球人或球场平面方向。
4. 区分同一位置出手的吊/杀/高远的视频分支：冻结 V-JEPA 2（代码和权重 MIT）或 VideoMAE V2（权重已公开，Apache-2.0）提击球前后 16 帧特征，接注意力探针，与 GBM 融合。V-JEPA 2 ViT-L 冻结探针在 Diving-48 上 89.0%。
5. 数据：VideoBadminton（qilimk，18 类，7,822 段，底线后 4.5 m 高机位）最接近我们的机位，但无许可证，仅研究/评测。BadminSense（业余、专家质量评分）CC BY-NC-ND，仅内部评测。保留 BST 的话，骨架分支可试 ProtoGCN（CVPR 2025，MIT）。

## 球场检测（Train automatic court line detection）
1. 代码里发现的快速修正：网页手动四角路径（`api/app.py:476`）调用 homography_from_corners，跳过了 `calibrate_from_points(..., image=frame)` 的线吸附精修，改为走后者。
2. CourtKeyNet（adithyanraj03/CourtKeyNet，代码 MIT；HF Cracked-ANJ/CourtKeyNet 权重 MIT）是可学习的羽毛球四角检测器，输出三种置信度：热图峰值、熵、四边形几何合法性。与直线法互为候选；两者不一致或置信度低时主动请用户手动标四角（现在只能用户自己触发）。99.99% PCK 是自报、偏俯视画面，要在我们的侧机位上实测。数据衍生自 Roboflow CC BY 4.0，需署名。
3. 镜头畸变（calibration README 已记未校正）：TVCalib（WACV 2023，MIT）优化线段重投影误差，可选畸变项；DeepLSD（MIT）在低对比场线上比 Hough 好。PnLCalib/NBJW 的点+线精修是 GPL，只借思路。
4. 训练数据：Roboflow BadmintonC（CC BY 4.0），最新版 2,536 张，标注可能是框不是角点。Good-Badminton（Apache-2.0）2026-06 加了球场模板匹配，可在我们的侧角度帧上作对照基线。

---

# 第二轮补充（音频、回合切分、少标注、战术、数据）

详见 `../2026-11-28-web-research-round2.md`。

## 击球检测（补充）
6. 音频候选（无需训练，librosa ISC + scipy BSD）：零相位带通 1.5–10 kHz → 10 ms 能量 / SuperFlux → 分块“中位数 + k×MAD”阈值 → 120–250 ms 不应期。每个视频用高置信视觉击球自动估计音画偏移（含声速延迟 d/343），然后把“最近音频起始点的时间差 / 是否匹配 / 信噪比”作为打分器特征。依据：Huang 等 AVSP 2011 网球双打，视频 F 67.6–70.6 → 融合 77.0–84.2，主要提升精度。串音：回合间歇期的起始点作负例，自监督训练“本场 vs 其他”分类器（PANNs 代码 MIT、权重 CC BY 4.0）。
7. 只靠姿态的击球时刻：腕/肘/肩速度峰值按 0.5/0.3/0.2 加权（arXiv 2606.15992，网球底线机位，±100 ms F1 85.65%），可对照现有 `pose_hits.swing_curve`。
8. 主动学习：按片段计算击球分数熵，先把最不确定的回合给 sam 看（足球上 16% 数据达到全量 90%，随机要 45%）。
9. 已确认 `hits.py:_alternating_subset` 已做 MonoTrack 式交替 DP；MonoTrack 另有“D 秒回合约 D 拍”的先验，可考虑加入。

## 羽毛球跟踪（补充）
6. 测试时自适应：每个新视频重估 TrackNetV3 的 BatchNorm 统计量（TENT 最简版，MIT，零标注），在侧机位视频上 A/B。
7. 自动标签物理过滤（TT4D 思路）：重投影误差、符合带阻力的抛物轨迹、事件顺序合法，三者都过才收为训练标签。羽毛球参数：气动长度约 4.6 m（羽毛片 4.04 m，塑料 4.48 m），Cd 0.65–0.68，终端速度约 6.7 m/s（Cohen 等 2015）。

## 击球类型（补充）
6. 发球站位锚定（移植 Smashers 规则逻辑，MIT，不带它的 AGPL YOLO）：发球人在发球区内静止、接发人在对角区 ≥0.4 s → 发球锚点；长回合内出现发球站位就切开；锚点后第一拍强制为发球。BadmintonStudio 实测：回合内两拍间隔 p99 3.25 s，回合之间通常 ≥4 s。这条同样适合击球检测线程（回合切分在 `events/rallies.py`，现在只看球是否在动）。

## 姿态与步法（补充）
5. 报告里可加的步法指标（BadmintonVision，MIT）：路径效率、回中时间、中场占有率、变向次数。

## 球员跟踪与击球人（补充）
5. 双打基准：DShuttleNet（58 场 BWF 双打，击球人 + 4 人坐标，CC BY-NC-SA）只能内部评测击球人判定。RacketDB（HF 标 CC BY 4.0，22,682 帧球拍框，无人机后视）可用于训练球拍检测。

---

# 第三轮补充（落点与 3D、部署提速、双打站位、教练知识）

详见 `../2026-11-28-web-research-round3.md`。

## 羽毛球跟踪 / 击球类型（落点与 3D）
- 每拍物理拟合：dv/dt = g − (g/v_T²)|v|v，scipy 鲁棒最小二乘，状态参数化在球网平面，回合继续时过网高度 ≥1.524 m，v_T 每场拟合一次。依据 arXiv 2611.00031：过网约束让速度中位误差 13.3%→8.6%；v_T 偏 0.7 m/s 误差就从 9% 变 22%。在现有 `strokes/synthetic.py`（已有二次阻力、v_T 6.8）上扩展；可参考 TT3D（MIT）的分段 DP + 阻力 ODE 拟合代码。
- 落点被遮挡或出画时用拟合轨迹外推；用“落点可见”的回合做共形校准，报告给落点区域而不是精确米数。杀球速度只报相对水平（视频 30 fps 会明显低估初速）。

## 部署提速（适合任何在跑全流程的线程）
- 视频只解码一次分发给各阶段（现在羽毛球阶段 + 取中值 + 姿态阶段各解码一遍）。Mac 用 PyAV + VideoToolbox，服务器用 torchcodec / PyNvVideoCodec（BSD-3 / MIT）。
- TrackNet 导出 Core ML：固定 288×512、mlprogram、FP16、CPU_AND_NE，与 FP32 峰值差 <1 px 才切换（FP32 上不了神经引擎；Ultralytics 在 M4 上 FP16 13.6→1.8 ms，精度不变）。
- RTMO 在检测头截断导出静态图，NMS 放 numpy，转 FP16，用 ProfileComputePlan 看落到神经引擎的算子。
- 稀疏姿态：死球不跑，回合内约每 6 帧一次，击球候选 ±0.25 s 每帧都跑。
- 不做 INT8（小目标证据：极小目标 AP 相对 −35%）。

## 球员跟踪与击球人（双打站位）
- 每拍判前后站位/左右站位；轮转 = {前, 后} 或 {左, 右} 角色置换，HMM 去抖，≥2 拍才算；通道进攻率、防守同步平移相关性。依据 BWF 教练手册一级 p.148、p.170（版权所有，只转述 + 页码）。
- 覆盖空当：对方击球时按到达时间划分本方半场控制区（0.1 m 网格），得空当面积、最大空当位置、中缝宽度。floodlight（MIT）有现成模型。
- 发球–接发转移矩阵（6 区）。

## 姿态与步法（教练参照）
- 新指标“启动反应时间”：对手击球帧 → 第一次脚踝离地；精英参照约 0.25 s（Shishido & Nishijima 2025，CC BY，30 fps 转播测得，只分析 3 人）。
- 弓步次数和弓步质量（膝脚方向、比赛后段弓步变浅）作风险提示，依据 Lam 等 2020（CC BY）。
- 跑动距离只比你和对手的相对值（Guo 等 2025：赢局者每局少跑约 135 m；只引数字）。

---

# 第四轮补充（镜头畸变与标定、拍摄条件差时的羽毛球检测、技术反馈）

详见 `../2026-11-29-web-research-round4.md`。

## 球场标定
- 手动 4 角：在 worker 里（`pipeline/runner.py:123-126`）对手动标定段取一帧调 `calibrate_from_points` 吸附精修，存真实残差和置信度。现在 `api/app.py:484-485` 写死 0.0 px / 1.0。低三脚架时远端 1 px ≈ 25 cm，点击误差 2 px 就让远端角错 36–52 cm（仿真已复现）。
- 球场模型改用线中心坐标（`court_model.py:19-62`、`contracts/geometry.py:12-34` 用的是外缘，除中线外每条线偏 2 cm，近端 3–7 px）；`refine` 的中心估计改为取半峰宽中点；测试渲染器按外缘画线。
- 镜头畸变：DJI Action 2/4/5/6 用 telemetry-parser（MIT/Apache）读元数据里的官方鱼眼内参（需 FOV=Wide、RockSteady 关）；其他机型查 Gyroflow lens_profiles（CC0）；只对输出点去畸变，网络不动。DJI 底线后 2 m 时近端场角误差 16–23 cm → 去畸变后 ≈0（已复现）。
- `homography.py:421` 的 RANSAC 点对点拟合改为按法向距离的 Huber IRLS；`residual_rms`（`:510`）只算内点，读数偏乐观。

## 羽毛球跟踪
- **Bug（双打）**：`perception/target_court.py:353`、`:405` 只认 P1/P2，双打里靠近 P3/P4 的轨迹拿不到球员支持，模糊轨迹可能被丢（`tracker.py:349-351`）。改成所有已分配槽位。
- 训练/推理中值背景不一致：训练只用标注片段（`shuttle/training.py:137`），推理用整段均匀 120 帧（`detector.py:171-184`）。抽成共用预处理模块。
- 频闪：先写诊断（几段连续 2 s 帧的逐行亮度时间频谱），在自家视频上确认有条纹再做逐行增益去闪烁；整段取样的中值背景会把条纹平均掉，所以每帧都带条纹。
- 压缩增强：训练片段现在是 CRF 16 剪出（`evaluation/tools/extract_clips.py:67-69`），给训练集生成 x264/x265 CRF 23–40 的副本，重算中值，核对帧数。
- 在线增强（现只有翻转 + 亮度对比度）：gamma、白平衡、噪声、单帧 JPEG、±1–3 px 微抖、mixup、把球贴到顶灯附近。用 Kornia/torchvision，不用 AlbumentationsX（AGPL）。
- 难负样本：tracker 记录丢弃原因；`scripts/auto_label.py:121-126` 把弱/孤立峰的帧标成 ignore，难负样本没进训练；新增挖掘脚本出待确认草稿；邻场真球标为忽略区（需标注格式加 ignore 区域）。

## 姿态与技术反馈（报告）
- 新增 `report/technique.py`：以击球帧为锚、多拍汇总的检查点（击球点高度、非持拍手引导、手臂伸展、侧身、弓步步幅米数、回位时间、稳定性），按机位门控并带置信度；填进 `report/html.py:476-509` 已有但没有数据的“脚步”区块（`Pn.footwork.*`）。原料在 `strokes/features.py:224-236`、`strokes/context.py:93-110`、`events/pose_hits.py:126-152`、`strokes/detail.py:89-145`。
- 提示词加规则：不出技能等级、不出单拍关节角；`coach/advice.py:273` 不再把 level 标签发给 LLM；grounding 拦截等级词和“关节 + 度数”。

## 上传页 / 拍摄指引
- `web/src/pages/Home.tsx:104` 现在写“不限机位和帧率”。建议改为：底线后 ≥3 m、高 ≥1.5 m；DJI Wide + 关 RockSteady；GoPro Linear；iPhone 1x；帧率对齐电网（50 Hz 地区 25/50 fps）；最高码率。`probe.py` 读码率，`ingest/quality.py` 加频闪和码率检查。

---

# 第五轮补充（教练报告核查与评测、小样本评测）

详见 `../2026-11-29-web-research-round5.md`。

## 教练报告（LLM coach）
- **Bug**：`report/coach/grounding.py:65` 的“分数写成百分比”分支对计数 1 也生效，引用含计数 1 的分布时 94–106 的任何数字都通过。只对非整数、(0,1] 的 Metric 值启用。
- **Bug**：`grounding.py:32` 的 `_LABEL_TOKENS` 会剥掉右括号前、比较号后的数字（“30%（n=99），…”不被查）。列表编号锚定到行首或句首。
- **Bug**：`coach/__init__.py:69` 的 summary 原样照抄不核查，`ground_training` 也不查 why 里的数字；契约注释（`contracts/models.py:841-842`）说每条都核查。
- **Bug**：`prompt.py:39-41,146-149` 通过 style_card 发给 LLM 的战术成功率、推荐占比、习惯百分比不在任何证据 key 里，正确引用也会被标“含未核实数字”。
- 新检查（纯正则加查表，按顺序）：数字绑定球员/单位/分母 → 取消 ≤3 跳过并加入派生计数 → 中文数词 → 量词阈值表 → 比较方向和差值 → 技术词门控 → 保留措辞和 n → 因果措辞降级 → 球员字段一致。之后再改契约加 denominator、改 schema 让 LLM 声明数字来源。
- 离线评测：先做第 0 层（对正确报告做变异，测每类检出率和正确句误报率），建 `evaluation/coach/`；判官与生成模型不同家族；缓存原始生成并加 PROMPT_VERSION。

## 击球检测 / 评测（所有在比版本的训练线程）
- DJI_0009 已用来调参，改称开发集；先凑 6 个视频片段、每段约 60 拍作第一版测试集（能检测 10 个点 F1 差异）。5 个点差异需要 9–20 段。标注分散到更多视频，每段短。
- `EventStats` 按回合输出计数行；比较版本时视频 <6 用回合级符号翻转，只能说“在这几段上更好”；视频 ≥6 用视频级检验。每个 F1 都附 n_hits、n_videos 和区间。
- **Bug/偏差**：`scripts/learn_hits.py:379-383` 在同一批 OOF 预测上选超参和阈值，再把最好值标为 “out-of-fold”（`:400,419`），学习版被高估。
- **Bug**：`scripts/events_tune.py:63-64`、`scripts/hits_ablation.py:72-73` 调 `segment_events` 没传 `off_court`，调参用的流水线和线上不同（线上默认屏蔽非球场画面，转播片段回合 F1 55.0→82.1%）。
- `events_tune.py:172` 的两半划分按排序交替，同一场比赛的多局会跨两边；改为按比赛分。
- `evaluation/metrics.py:226-242` 贪心匹配换成 `linear_sum_assignment`；容差改成毫秒（现在 3 帧在 60 fps 只有 ±50 ms）；`metrics.py:75-79` 无预测时 F1 应为 0 不是 None。
- `scripts/finetune_shuttle.py:56-59` 的 `split_by_time` 在 frac=1.0 时 IndexError（`shuttle_loop --val-frac 0`）。
- `shuttle_loop.decide`（`:152-171`）的采纳规则改为“簇 bootstrap 的 ΔF1 下界 >0”，阈值和 epoch 不要在同一批验证帧上选完再比。
- 标签审计：盲复核 1 个回合算 PSA；预标里植入 4–6 处已知错误估计残余错误率；`cleanlab>=2.8.0`（Apache-2.0）排最可疑的标签给 sam。
