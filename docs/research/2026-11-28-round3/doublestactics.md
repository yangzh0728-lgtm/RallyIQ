# RallyIQ 调研（第 3 轮）：羽毛球双打战术与站位分析

> 注：原始调研稿。许可证和数字已另行逐条核查，更正见 `../2026-11-28-web-research-round3.md` 第六节和 `verification.json`；不一致时以核查为准。


> 范围：双打阵型（进攻前后站位 / 防守左右站位）识别、轮转分析、覆盖空当、搭档协同指标、双打发接发模式；论文、教练资料（含量化定义）、数据集（注明许可），以及如何用"4 人单应坐标 + 击球事件"计算这些指标。
> 已在前几轮覆盖的条目（TrackNet 系、ShuttleSet、CoachAI、DShuttleNet、TemPose、MonoTrack 等）本文不再重复。
> 许可规则：以仓库 LICENSE 文件或官方条款页为准；**没有 LICENSE 文件 = 保留所有权利（all rights reserved）**；README 中的口头声明单独注明。
> 调研日期：2026-11-28。说明：本轮 WebFetch 配额在中途耗尽，部分条目只能依据已读取的原文（PDF/README/arXiv 摘要页）陈述；凡未读到原文的，均在第五节标为"未核实"。

---

## 0. 结论速览（Top 5）

| 排名 | 条目 | 类型 | 许可 | 对 RallyIQ 的核心价值 |
|---|---|---|---|---|
| 1 | **BWF 教练员教育《Coaches' Manual Level 1》第 8/9 章（双打 / 混双战术）** | 官方教练资料 | © BWF，保留所有权利（禁止未经许可复制分发） | 给出阵型、"通道进攻（channel attack）"、防守整体平移、轮转触发条件、发球后分工的**权威定性规则**，可直接翻译成可计算的检查项写入 knowledge/coaching（须转述，不得原文照搬） |
| 2 | **Ding et al. 2023，双打控制区估计 + 无人机双打数据集（Drone_BD_ControlArea）** | 论文 + 数据集 + 代码 | 仓库无 LICENSE → 保留所有权利；数据在 Google Drive，无许可声明 | 唯一同时具备"4 人场地坐标 + 击球/落地事件 + 学习式覆盖区"的公开双打工作；控制区宽度/占比与得分显著相关（ρ 最高 0.618），可作为"覆盖空当"指标的学术依据与离线验证集 |
| 3 | **floodlight（Python，体育追踪数据分析库）+ LaurieOnTracking（Spearman 控制模型实现）** | 开源代码 | 均为 **MIT**（已读 LICENSE） | 现成实现：团队质心/伸展指数、最近队友距离、凸包面积、带到达时间模型的离散 Voronoi、Spearman 到达时间概率模型 → 直接做"搭档间距/协同"和"覆盖空当"，可商用 |
| 4 | **JAS-2v2（NeurIPS 2026 数据集）羽毛球双打子集** | 数据集 + 代码 | 自定义发布声明：**仅限非商业研究与评测** | 15 场职业双打、857 个回合、21,107 个动作，带"击球者场区象限 + 发球方输赢"，可用于发接发模式与回合结局先验、离线基准（不能进商业训练集） |
| 5 | **Zhu et al. 2023《Where to serve and return in Badminton Men's Double?》** | 论文（arXiv） | arXiv 页面未显示许可，未核实 → 按保留所有权利处理 | 20 场男双，用广义 logit 模型从"发球特征 + 接发站位/握拍/步法"预测接发落区；结论（发球多落中线附近、接发多回到发球方交叉区域）可直接作为 RallyIQ 发接发统计的对照基线 |

次优（6–8）：SoccerCPD（阵型/角色变点检测 → 轮转识别方法）、BFMD（7 场男双击球真值，用于双打击球检测评测）、Le Mansec et al. 2023（欧锦赛双打搭档分区与击球分配，按男双/女双/混双区分）。

---

## 1. 教练资料怎么定义这些指标（含链接）

### 1.1 BWF《Coaches' Manual Level 1》（第 2 版，2017）——双打战术（第 8 章，p.148 起）与混双战术（第 9 章，p.170 起）

- 官方教练教育入口：<https://development.bwfbadminton.com/coaches/level-2>（BWF Development 站点；Level 1/2 课程与手册在此发布）
- Level 1 手册 PDF（镜像，内容与 BWF 原版一致，版权页为 BWF）：<https://badminton.lv/faili/bwf_coach_education_coaches_manual_l1-2nd-edition-midres.pdf>；GitHub 镜像 <https://github.com/wxcuop/bwf_training>
- 许可：版权页写明 "© Badminton World Federation … All rights reserved. No part of this publication may be reproduced, distributed, or transmitted without the prior written permission of the BWF." → **只能转述规则并注明出处，不能把原文段落放进 knowledge 文件夹或 LLM 报告。**

手册中可直接转成算法检查项的规则（以下为转述）：

| 手册规则（转述） | RallyIQ 可计算的检查项 |
|---|---|
| 男双、女双都以**前后站位为进攻阵型、左右站位为防守阵型**；男双更具爆发性、高远球少，发接发至关重要；女双回合最长 | 阵型分类器的两个主类；按项目（MD/WD/XD）分别统计阵型占比与回合长度 |
| 进攻时后场球员负责中后场、耐心等待机会；常用陡峭吊球、打两人中路、杀向直线球员或中路以制造被动回球 | 后场击球的落点分类（中路 / 直线球员身体 / 斜线），"打中路比例" |
| **通道进攻（channel attack）**：球被挑到后场时，前场球员应在**与球同侧**的中场位置；进攻打向直线球员或中路时最有效，可形成 2 打 1 | 对方挑球后：前场球员横向坐标符号是否与后场击球点同侧 → "通道站位命中率" |
| 搭档吊球时，前场球员上网封网；对方挑高时稍后撤 | 本方吊球后 Δt 内前场球员深度变化（向网前为负） |
| **轮转触发**：后场球员有机会跟进自己的进攻；或前场球员读懂局面、主动向中线/另一半场移动覆盖 | 轮转事件需带触发标签："后场跟进型"（后场者杀/吊后前插）vs "前场让位型"（前场者先横移到中线） |
| 防守时两人**左右站位**；球被挑到一侧时**两人一起向球的同侧平移**，以应对最常见的直线和中路回球 | 防守时搭档质心横向位移与对方击球点横向位置的相关性 → "防守平移一致性" |
| 对方后场受压时，两人可整体前压；**斜线位置的防守者站得更靠前**（斜线球飞行时间更长，并可预判中路吊球） | 左右站位时，"斜线防守者深度 < 直线防守者深度"的帧比例 |
| 防守转攻：用挡网/平抽打空当，出手者前压封网逼对方起高球；斜线挡网时，有时应由搭档上前 | 防守方挡/抽后的谁上网、是否成功逼出对方起球 |
| 挑球选择：对直线进攻挑斜线、对斜线进攻挑直线，可调动进攻方 | 挑球方向与来球方向的交叉比例 |
| **发球**：女双发球者站在接近"T"（前发球线与中线交点）处，搭档居中站中场；低发球一般发**中线**以压缩回球角度，偶尔发边线（风险更高，易被直线打空当）| 发球落点分区（中线 / 追身 / 外角），发球者到 T 点距离，发球方搭档深度 |
| 发低球后**发球者负责网前回球**并预判推球（通常选一侧），**发球者搭档负责中后场** | 第 3 拍由谁击球 vs 接发落点深度 → "第三拍分工正确率" |
| 接发若放网，应控网并扑杀；直线推中/后场后要拦截直线回球；接发质量差时退到左右站位 | 第 4 拍站位与接发落点的一致性 |
| 训练中对"第 3 拍得分（发球方）/第 4 拍得分（接发方）"给双倍分 | 直接定义 **第 3 拍得分率、第 4 拍得分率** 作为发接发 KPI |
| **混双**：女方主控前场/中场，男方主控中后场；进攻偏好前后站位（男后女前）；防守偏好左右站位且**女方位于球的斜线侧**；被迫起球时女方一般挑斜线；男方发球时女方站网前略偏左；女方发球时男方站中央 | 混双专用检查：进攻时"女前男后"的比例、防守时女方是否在斜线侧、女方挑球方向分布 |

### 1.2 BWF《Coaches' Manual Level 2》

- 官方 PDF：<https://development.bwfbadminton.com/wp-content/uploads/2016/08/BWF_Coach_Manual_Level_2_English.pdf>（本环境代理拦截 BWF 域名，内容经 GitHub 镜像 <https://github.com/wxcuop/bwf_training> 读取）
- 许可：© BWF，保留所有权利。
- 可用内容：
  - 第 7 模块（战术）给出**双打发球/接发分析模板**：按"左场区/右场区 × 球员 1/2"分别记录发球与接发的估计落点（打点法）——这正是 RallyIQ 可以自动生成的"发接发落点热图"，且版式教练熟悉。
  - 球员发展目标中有"能描述两种双打阵型并在开局套路中运用""正反手平高发球（flick serve）落在双打发球线一拍范围内"等可观测目标，可作为业余用户成长路径的里程碑。

### 1.3 其他国家协会资料

- **Badminton England**：本轮未能找到公开的、带量化定义的双打战术文档（其教练资格课程材料在会员/课程体系内，未公开下载）。建议 RallyIQ 以 BWF 手册为主依据。Badminton Europe 也有教练教育入口（<https://development.badmintoneurope.com/cms/?cmsid=341&pageid=5514>），但本轮未读取，未核实其内容及与 BWF 课程的关系。
- 社区教练网站（Badminton Bible 的 doubles positions 页面、剑桥 Graduates 俱乐部双打站位讲义等）有更细的几何描述，但本轮未能读取正文，见第五节"未核实"。

---

## 2. 条目详情

### 条目 1 ★Top1｜BWF Coaches' Manual Level 1（双打 / 混双战术章节）
- 链接：见 1.1。
- 许可：© BWF，All rights reserved（已读版权页）。
- 报告数字 / 数据：教练手册，无实验数字；提供定性规则（见 1.1 表）。
- 如何接入 RallyIQ：把 1.1 表中的每条规则写成 `knowledge/coaching/doubles_*.md` 中的**转述版规则 + 出处页码**，并为每条规则绑定一个结构化统计字段（如 `channel_attack_rate`、`defence_shift_corr`、`third_shot_win_rate`）；LLM 报告只在对应字段越过阈值时引用该规则，避免空泛建议。

### 条目 2｜BWF Coaches' Manual Level 2（发接发分析模板）
- 链接：见 1.2。
- 许可：© BWF，保留所有权利。
- 报告数字 / 数据：无实验数字；给出发接发打点模板与可观测发展目标。
- 如何接入：按模板版式输出"每名球员 × 左/右发球区"的发球落点与接发落点散点图，作为 PDF/网页报告中的固定版块，教练可直接对照。

### 条目 3 ★Top2｜Ding et al.，*Estimation of control area in badminton doubles with pose information from top and back view drone videos*（Multimedia Tools and Applications, 2023）
- 链接：arXiv <https://arxiv.org/abs/2305.04247>；DOI <https://doi.org/10.1007/s11042-023-16362-1>；代码/数据 <https://github.com/Ning-D/Drone_BD_ControlArea>
- 许可：GitHub 仓库**无 LICENSE 文件 → 保留所有权利**（gh 元数据 license=null，6 star，最后推送 2023-12）；数据与预训练权重在 Google Drive，README 未给许可，仅称"数据集将完整发布"。研究用途需联系作者授权，商用不可直接使用。
- 数据集：大学社团男双，2 架 DJI Air 2S（俯视 + 后视），4K/30fps；39 局、14 对、11 名球员、1,347 个回合；训练样本 12,658 个击球 + 796 个落地；标注含 4 人框、羽毛球位置与状态（Hit/Fault/Drop 等），用 ByteTrack + TrackNet + 单应变换 + 人工修正生成。
- 方法：双流网络（俯视流：接球方位置的高斯混合图 + X/Y 速度；后视流：姿态图卷积）→ 3 层 U-Net 输出 112×56 控制概率图；目标为击球点/落地点；Focal + 空间连续性 L1 损失。
- 报告数字：完整模型 L1 分类损失 Hit 0.085 / Drop 0.238 / All 0.094（去姿态 0.110，去速度 0.125）。与得分的 Spearman 相关：主区控制面积 ρ=0.397（按局，p<0.05）/0.534（按对）；控制面积占比 ρ=0.434/0.613；控制区宽度 ρ=0.249/0.618；全场面积与长度无显著相关。还给出"最优站位"推荐：取控制概率 ≥0.75 或 ≥0.95 的最近 5 个格点做层次聚类，取最大簇均值。
- 如何接入：(1) 用其"控制区宽度/占比与得分相关"的结论支撑 RallyIQ 的**覆盖空当指标**；(2) 先用解析式到达时间模型（条目 8）实现覆盖图，再用该数据集（获授权后）离线验证"空当面积 ↔ 失分"的相关性；(3) 其"推荐站位"算法可在报告中给出"此拍你们应站在哪里"的示意。

### 条目 4 ★Top5｜Zhu, Sun, Zeng, Xu，*Where to serve and return in Badminton Men's Double?*（arXiv:2310.18572，2023）
- 链接：<https://arxiv.org/abs/2310.18572>
- 许可：arXiv 摘要页抓取中未显示许可，未核实 → 按保留所有权利处理（只引用结论）。
- 数据：20 场男双比赛提取的数据（来源与回合数在摘要页未给出）。
- 方法：广义 logit 模型，以发球特征和接发回合特征预测接发落区。
- 报告结论（定性）：发球大多落在中线附近；接发多落在发球方的交叉区域；发球方向以及接发者的步法与握拍可以提示接发意图落区；发球者依据发球站位在特定区域拦截。
- 如何接入：RallyIQ 的发接发版块输出"发球落点 → 接发落区"转移矩阵（3×3 或 6 区），并用多项 logit（或现有 GBM）以"发球落点、接发者站位、接发者姿态（RTMO 握拍侧/身体朝向）"预测接发落区；与该文结论对照，给业余用户"你的接发是否过于可预测"的反馈。

### 条目 5｜Le Mansec, Boiveau, Doron, Jubeau，*European singles and doubles badminton matches analysis with specific focus on pair doubles*（International Journal of Racket Sports Science, 5(1):14–22, 2023）
- 链接：<https://revistaseug.ugr.es/index.php/IJRSS/article/view/33244>；DOI <https://doi.org/10.30827/ijrss.33244>
- 许可：开放获取期刊；抓取页面未显示具体 CC 条款，未核实。
- 数据：2016 欧锦赛，男单、女单、男双、女双、混双各 7 场。
- 报告数字：男双与混双相比单打和女双，回合时长约短 45%、回合间休息约长 18%、击球频率约高 24%；单打跳跃约多 40%、弓步约多 250%。第二部分把半场分为 4 个区域，比较搭档间的区域与击球分配，结论是分配高度依赖双打类型（具体数字未在摘要页给出）。
- 如何接入：RallyIQ 计算"搭档击球占比"和"每人在 4 区的出现/击球比例"，按 MD/WD/XD 分开给参照；击球频率（拍/秒）作为节奏指标。注意：该文为精英样本，业余基线需要 RallyIQ 自己积累。

### 条目 6 ★Top4｜JAS-2v2：*Beyond Score: A Dataset for Joint Action and Score Predictions in 2v2 Sports*（NeurIPS 2026 Datasets & Benchmarks）
- 链接：<https://github.com/AngeIine/JAS_2v2>；海报页 <https://neurips.cc/virtual/2026/poster/138978>
- 许可：仓库 `LICENSE.txt` 为自定义"发布声明"：标注包**用于非商业研究与评测**（除非将来被正式公开许可取代）；再分发须保留声明；原始视频版权归原所有者。gh 元数据 license=NOASSERTION。→ **RallyIQ 商用训练不可用，仅可内部评测/研究。**
- 数据：四个 2v2 项目；**羽毛球双打 11/4 场（训练/测试）、628/229 个回合序列、15,478/5,629 个动作、14 类**；标注含动作起止、动作类别、**击球者场区位置**、发球方该回合输赢。实际读取的样例 `data/badminton/ff_fc1.csv`：字段为 `name,start,end,position,first,score`，position 取值为 tl/tr/bl/br（四象限），921 行动作。
- 物理描述子：球速 BV、球员速度 PV、目标距离 TD（落点到下一位击球者的距离）、球员位移 PD。
- 如何接入：(1) "TD = 落点到下一位击球者距离"可直接在 RallyIQ 中由击球事件 + 4 人坐标计算，用作"被调动程度/覆盖压力"指标；(2) 用其序列做发球方胜率与前 N 拍模式的研究基线（非商业）。

### 条目 7｜BFMD：*A Full-Match Badminton Dense Dataset for Dense Shot Captioning*（CVSports @ CVPR 2026）及 BadmintonQA（MMSports 2026）
- 链接：<https://github.com/Ning-D/BFMD>；数据页 <https://ning-d.github.io/BFMD-Dataset/>；BadmintonQA <https://github.com/Ning-D/BadmintonQA>
- 许可：BFMD 仓库**无 LICENSE 文件 → 保留所有权利**；README 只要求引用；视频版权归 BWF TV，不再分发。BadmintonQA README 写明"标注与代码供研究使用"，同样无 LICENSE 文件。
- 数据：论文口径 19 场转播比赛、20+ 小时、1,687 回合、16,751 次击球；发布包为 12 场男单 + **7 场男双（2023–2024）**，合计 1,058 回合、11,301 拍；双打部分提供 `hits_doubles/` 击球时刻真值（无球种标签），另有逐秒球场角点。
- 如何接入：只用于**双打击球检测（GBM hit scorer）在转播视角下的回归测试**；双打 4 人位置未标注，不适合阵型监督。不可进入商业训练集。

### 条目 8 ★Top3｜floodlight + LaurieOnTracking（团队运动空间指标的开源实现）
- 链接：floodlight <https://github.com/floodlight-sports/floodlight>；LaurieOnTracking <https://github.com/Friends-of-Tracking-Data-FoTD/LaurieOnTracking>
- 许可：两者均为 **MIT**（已读 LICENSE 原文；floodlight 135 star、2026-05 仍在更新；LaurieOnTracking 366 star、2022-11 后未更新）。
- 内容（已读源码确认）：floodlight `models/geometry.py` 提供 `CentroidModel`（质心、到质心距离、`stretch_index`）、`NearestMateModel`（最近队友距离、`team_spread`）、`NearestOpponentModel`、`ConvexHullModel`；`models/space.py` 提供 `DiscreteVoronoiModel`，带 Taki–Hasegawa 与 Fujimura–Sugihara 两种**到达时间**模型。LaurieOnTracking 的 `Metrica_PitchControl.py` 实现 Spearman(2018) 控制概率模型：反应时间内沿当前速度外推，再以最大速度到达，`time_to_intercept = reaction_time + 距离/vmax`，用 sigmoid（tti_sigma）给出到达概率并积分。
- 报告数字：库本身无基准数字；足球默认参数（vmax=5 m/s、反应 0.7 s、tti_sigma=0.45 s）**不适用于羽毛球**，须用 RallyIQ 自有数据重标定。
- 如何接入：把场地尺寸改为半场 6.10×6.70 m，网格 0.1 m；对每个"对方击球时刻"计算本方两人的到达时间场与控制概率场，得到**覆盖空当面积、最大空当位置、中路模糊带宽度**；搭档协同直接用 `stretch_index`/`team_spread`。MIT 可商用，适合做 Mac/服务器两端统一的纯 Python 模块。

### 条目 9｜SoccerCPD：*Formation and Role Change-Point Detection in Soccer Matches Using Spatiotemporal Tracking Data*（Kim et al., KDD 2022）
- 链接：代码 <https://github.com/hyunsungkim-ds/soccercpd>；论文 <https://arxiv.org/abs/2206.10926>
- 许可：仓库**无 LICENSE 文件 → 保留所有权利**（另需 R 包 gSeg；README 注明 Apple M1 上 rpy2 API 模式会报内存错误）。
- 方法（README 原文转述）：基于 Bialkowski et al.(2014) 的角色表示逐帧分配角色，再做两步非参数变点检测：基于角色邻接矩阵序列的阵型变点（FormCPD）和基于角色置换序列的角色变点（RoleCPD），用以区分"有意的阵型/角色变化"与临时变化。
- 如何接入：羽毛球双打的"轮转"本质就是两人在 {前, 后}（或 {左, 右}）角色上的**置换变化**。RallyIQ 不必复用其代码（无许可且依赖 R），只需借鉴思路：逐帧按深度/横向排序给角色 → 用 HMM/滞回去抖 → 角色置换事件即轮转；区分"持续 ≥ 2 拍的有意轮转"和"一拍内的临时补位"。

### 条目 10｜DoublesEval：*Diagnosing Multi-Agent Tactical Reasoning in Vision-Language Models via Professional Doubles Badminton*（Cheng & Li，arXiv:2608.24439，2026-08）
- 链接：<https://arxiv.org/abs/2608.24439>；代码 <https://github.com/Chengjt1999/DoublesEval>
- 许可：仓库 gh 元数据为 **Apache-2.0**，但 README 写明"代码即将发布"，目前无可用代码/数据。
- 数据与数字：60 个精选职业双打回合，约 9.6K 结构化实例；四级诊断（原子识别、片段内组合理解、跨片段因果推理、高层战术抽象）；4 个开源 VLM 零样本在各层级都较弱，尤其是**空间状态、交互绑定、终局证据**；提出 TacticCheck（测试时一致性重排序）带来一致增益。摘要页未给具体准确率。
- 如何接入：佐证 RallyIQ 当前路线——**不要让 LLM/VLM 直接看视频判断双打战术**，而是先用几何算法产出阵型/轮转/空当结构化统计，再让 LLM 基于统计写报告；其 TacticCheck"用低层预测校验高层结论"的思路可用于报告生成后的自检。

### 条目 11｜Baek & Yun，*Bridging the Gap: Doubles Badminton Analysis with Singles-Trained Models*（arXiv:2508.13507，2025）
- 链接：<https://arxiv.org/abs/2508.13507>
- 许可：arXiv 页未显示；无代码链接。
- 数据与数字：ViTPose 关键点 + 基于 ST-GCN 的对比学习嵌入 + 自定义多目标跟踪器（处理 ID 切换）+ Transformer 击球检测；训练用 ShuttleSet 单打；摘要页**未报告数值**。
- 如何接入：说明"单打训练的姿态/击球模型迁移到双打"可行，但**双打的 ID 切换是主要难点**。RallyIQ 的阵型指标设计应尽量**对同队两人的身份置换不变**（见 3.2），只有轮转和个人统计才依赖稳定 ID。

### 条目 12｜Badminton Formation Tool（双打阵型绘图 Web 工具）
- 链接：<https://github.com/alexshung/badminton-formation>；在线版 <https://alexshung.github.io/badminton-formation/>
- 许可：README 末尾写 "License: MIT"，但仓库**没有 LICENSE 文件**（gh license=null）→ 按规则视为未正式授权；如需复用代码，请先请作者补 LICENSE。
- 内容：纯前端（HTML/CSS/JS），可拖放 A1/A2/B1/B2、画球路（吊/抽/杀/高远/挑/发）、绘制每人覆盖多边形并自动标出重叠、逐帧动画、导出 PNG/WebM、URL 分享状态。
- 如何接入：作为 RallyIQ 报告中"关键回合站位复盘图"的**交互形式参考**（覆盖多边形 + 重叠阴影正好对应空当/重叠指标）；建议自行实现同类 SVG 组件，而不是直接拷贝代码。

### 条目 13｜Shot2Tactic-Caption（ACM MMSports 2025）
- 链接：<https://github.com/Ning-D/Shot2Tactic-Caption>；arXiv <https://arxiv.org/abs/2510.14617>
- 许可：仓库无 LICENSE 文件 → 保留所有权利；README 称数据集"仅供研究"。
- 内容：多尺度（单拍 → 战术）羽毛球视频描述，含"战术模板与状态转移"定义（`tactic_templates.json`）。本轮未读到论文正文，无法确认是否含双打及具体数字。
- 如何接入：其"战术单元 = 状态转移模板"的表示可参考，用于把 RallyIQ 的阵型序列（SBS→FB→轮转→…）组织成可被 LLM 引用的"战术片段"。优先级低。

---

## 3. 用 4 人单应坐标 + 击球事件计算双打指标（实现方案）

> 以下阈值均为**建议初值**（非文献数字），须在 RallyIQ 自有业余视频上用少量人工标注校准。

### 3.1 坐标系与预处理
- 场地（BWF 规则）：全长 13.40 m、双打宽 6.10 m；网到前发球线 1.98 m；双打后发球线距端线 0.76 m（即距网 5.94 m）。
- 每队半场坐标：`d` = 到网的距离（0–6.70 m），`x` = 相对中线的横向坐标（−3.05 到 +3.05 m，以该队视角"右手侧"为正）。
- 球员落点用 RTMO 的双踝中点（遮挡时退回到框底中点）做单应投影；1€ 滤波或常速 Kalman 平滑；按网的哪一侧分队（球网投影线）。
- 低机位后场拍摄时，远端两人的深度误差远大于横向误差：按到相机距离给每个点一个协方差，阈值判断时使用"置信带"。

### 3.2 阵型分类（对同队身份置换不变）
- 对每队每帧：`Δd = |d1 − d2|`，`Δx = |x1 − x2|`，`θ = atan2(Δd, Δx)`（0° = 完全并排，90° = 完全前后）。
- 规则初值：`θ ≥ 60° 且 Δd ≥ 1.5 m` → 前后（FB）；`θ ≤ 30° 且 Δx ≥ 1.5 m` → 左右（SBS）；其余 → 过渡/斜线（DIAG）。两人距离 < 1.0 m 另记为"挤在一起"（重叠风险）。
- 去抖：三状态 HMM 或滞回阈值，最短驻留 200 ms。
- **在哪些时刻评估**：主要在"对方击球瞬间"（此刻站位决定能否接到）和"本方击球后 300–500 ms"（就位速度）。
- 弱监督：BWF 规则意味着"本方挑高后应转 SBS，对方挑高后应转 FB"。用 TrackNet 轨迹判断是否为挑球/高远（落点深、弧顶高），即可在无人工标注的情况下自动生成大量"期望阵型"标签，用来训练/校准一个小 GBM（特征：Δd、Δx、θ、质心深度、来球类型、上一拍球种）。

### 3.3 阵型—局面一致性与转换速度
- `formation_consistency` = 对方击球时刻，本方阵型与"期望阵型"一致的比例（期望阵型由上一拍是谁起高球决定）。
- `transition_latency_ms` = 本方起高球击球时刻 → 首次稳定达到 SBS 的时间；对方起高球 → 本方首次稳定 FB 的时间。若在对方下一次击球前仍未达到，记为"未就位"。
- `channel_attack_rate`（BWF"通道进攻"）：FB 且本方后场击球时，前场球员 `sign(x_front) == sign(x_hit)` 的比例；同时记录前场球员深度（应在前发球线后的中场区域）。
- `defence_shift_corr`（BWF"防守整体平移"）：SBS 时，本方质心横向坐标与对方击球点横向坐标（换算到本方视角）的相关系数；以及"斜线防守者更靠前"的比例。

### 3.4 轮转检测
- 在 FB 片段中按 `d` 排序给出 {front, back} 角色；在 SBS 片段中按 `x` 给出 {left, right}。
- 轮转事件 = 角色置换（A 由后变前且 B 由前变后），在 ≤ 1.5 拍窗口内完成；去除一拍内回到原角色的"临时补位"（SoccerCPD 的"有意 vs 临时变化"思路）。
- 触发类型（对应 BWF 两种触发）：
  - 后场跟进型：后场者的击球为杀球/吊球，随后其深度显著减小并越过搭档；
  - 前场让位型：前场者先横移到中线/另一半场，后场者再前插。
- 输出：每回合轮转次数、两种类型占比、轮转后 1 拍内的失分率（衡量轮转质量）。需要稳定的同队 ID（用外观 ReID + 搭档相对位置约束）。

### 3.5 覆盖空当
- 在"对方击球时刻 t0"对本方半场网格（0.1 m）计算每名球员的到达时间：`τ_i(c) = t_react + max(0, |c − p_i − v_i·t_react| − reach)/v_max`（reach 为持拍可及半径，初值约 1.0 m；t_react、v_max 用自有数据标定；floodlight 的 Taki–Hasegawa 模型可替代）。
- 本队到达时间 `τ_T(c) = min(τ_1, τ_2)`；羽毛球飞到 c 的时间 `t_f(c)` 用 TrackNet 轨迹按球种（杀/吊/推/挡）× 距离经验拟合。
- `gap_area` = `τ_T(c) > t_f(c)` 的面积；`max_gap_location`；`seam_width` = `|τ_1 − τ_2| < 0.1 s` 的"中路模糊带"面积（BWF 指出进攻方会刻意打两人中路）。
- 失分归因：回合以落地结束时，若落点在空当内 → "覆盖空当失分"；若落点在模糊带内且两人都未动或都冲 → "中路沟通失误"。
- 学术对照：Ding et al.(条目 3) 发现控制区宽度与占比和得分显著相关，可用同一方法在 RallyIQ 数据上复验。

### 3.6 搭档协同
- 间距：`D(t) = |p1 − p2|`，按阵型分别统计均值/方差（floodlight `team_spread`、`stretch_index`）。
- 横向联动：SBS 时 `corr(dx1/dt, dx2/dt)`（应为正，"两人一起向球的同侧平移"）；也可用 Hilbert 变换求横向相对相位，接近 0° 为同相。
- 冲突/漏接事件：对方击球后 400 ms 内两人都以 > 2 m/s 朝同一落点移动且最小间距 < 1 m → "抢球"；回合以落地结束且两人到落点距离都 > reach + 0.5 m → "两人都没去"。
- 击球分配：按击球时刻最近球员归属，计算每人击球占比、前场/后场击球占比（对照 Le Mansec et al. 2023 的按项目差异）；混双额外统计"女前男后"进攻比例与"女方在斜线侧"的防守比例。

### 3.7 发接发
- 每回合首拍：发球者到 T 点距离、发球方搭档深度、接发者到前发球线距离；发球类型（低发/平高）由轨迹弧顶和落点深度判定；发球落点分为中线/追身/外角（BWF：低发球以中线为主，外角风险更高）。
- 接发落区：6 区或 3×3 网格；输出"发球落点 → 接发落区"转移矩阵（对照 Zhu et al.：发球多落中线附近，接发多回到发球方交叉区域）。
- 第 3 拍分工：接发落在前场时，应由发球者处理；落在中后场时，应由发球方搭档处理（BWF）。统计 `third_shot_role_ok` 比例。
- KPI：`third_shot_win_rate`、`fourth_shot_win_rate`、前 5 拍内结束的回合占比、按发球区（左/右）× 发球者拆分（对应 BWF L2 模板）。

### 3.8 输出给 LLM 报告的结构化字段（示例）
```json
{
  "doubles": {
    "formation_share": {"FB": 0.41, "SBS": 0.37, "DIAG": 0.22},
    "formation_consistency": 0.68,
    "transition_latency_ms": {"to_SBS_p50": 620, "to_FB_p50": 540},
    "channel_attack_rate": 0.55,
    "defence_shift_corr": 0.31,
    "rotations_per_rally": 0.8,
    "gap_loss_points": 7, "seam_loss_points": 4,
    "serve": {"low_center_rate": 0.62, "third_shot_win_rate": 0.18}
  }
}
```
（数字仅为格式示例。）每个字段在 knowledge/coaching 中对应一条转述自 BWF 手册的规则和页码；LLM 只能引用字段与规则，不得编造数字。

### 3.9 业余视频的注意事项
- 低三脚架后场机位：远端两人常被近端两人遮挡 → 阵型判断以"近端队伍"为主，远端队伍只在置信度高时输出；侧面机位则横向误差大、深度好，两种机位的阈值要分开标定。
- 业余双打阵型远不如职业清晰：报告应展示分布与趋势（"对方起高球后你们 45% 的情况下还在左右站位"），而不是逐拍判对错。
- ID 切换：阵型、空当、间距指标对同队身份置换不变，可以先上线；轮转和个人统计等 ID 稳定后再开。

---

## 4. 许可风险汇总

| 条目 | 许可（已核实来源） | 商用可行性 |
|---|---|---|
| BWF Coaches' Manual L1/L2 | © BWF，保留所有权利（版权页） | 只能转述 + 引用，不可复制原文/图 |
| Drone_BD_ControlArea（Ding et al.） | 无 LICENSE → 保留所有权利 | 需作者书面授权 |
| floodlight | MIT（LICENSE 原文） | 可以 |
| LaurieOnTracking | MIT（LICENSE 原文） | 可以 |
| JAS-2v2 | 自定义声明：非商业研究与评测 | 不可用于商业训练 |
| BFMD / BadmintonQA | 无 LICENSE；README 称研究用途；视频版权 BWF TV | 不可 |
| SoccerCPD | 无 LICENSE → 保留所有权利 | 仅借鉴思路 |
| DoublesEval | Apache-2.0（gh 元数据），但尚无代码 | 待发布后再评估 |
| Badminton Formation Tool | README 写 MIT，但无 LICENSE 文件 | 先请作者补 LICENSE |
| Shot2Tactic-Caption | 无 LICENSE；README 称仅供研究 | 不可 |
| arXiv 论文（Zhu et al.、Baek & Yun） | 页面未显示，未核实 | 只引用结论 |
| IJRSS 论文（Le Mansec et al.） | 开放获取，CC 条款未核实 | 只引用结论 |

---

## 5. 未核实 / 待查（本轮 WebFetch 配额耗尽或站点被代理拦截）

- Badminton Bible "Doubles positions"：<https://badmintonbible.com/tactics/doubles/positions>（社区教练网站，含更细几何描述；正文与条款未读）。
- 剑桥 Graduates Badminton Club《Court Positioning in Badminton Doubles》：<https://www.robinson.cam.ac.uk/iar1/badminton/Graduates_Badminton_Club_Doubles_Court_Positioning.pdf>（未读）。
- BWF Coaching Framework（2025）：<https://development.bwfbadminton.com/wp-content/uploads/2025/04/BWF-Coaching-Framework.pdf>（未读）。
- *Tracking Players in a Badminton Court by Two Cameras*（arXiv:2308.04872）：可能涉及双打 4 人跟踪的遮挡问题，未读。
- arXiv:2603.25533（搜索结果显示与羽毛球相关，标题与内容未读）。
- Le Mansec et al. 2023 第二部分的分区数字、同组作者《Double Analysis During High-Level Badminton Matches: Different Activities Within The Pair?》（<https://digibug.ugr.es/handle/10481/91128>，被 Anubis 拦截）。
- Ning Ding 博士论文（名古屋大学，<https://nagoya.repo.nii.ac.jp/record/2010037/files/k14808_thesis.pdf>），可能汇总了双打控制区与球员评估工作，未读。

## 来源

- BWF Coach Education Level 2 页面：<https://development.bwfbadminton.com/coaches/level-2>
- BWF Coaches' Manual Level 2 PDF：<https://development.bwfbadminton.com/wp-content/uploads/2016/08/BWF_Coach_Manual_Level_2_English.pdf>
- BWF Coaches' Manual Level 1 镜像：<https://badminton.lv/faili/bwf_coach_education_coaches_manual_l1-2nd-edition-midres.pdf>，<https://github.com/wxcuop/bwf_training>
- Ding et al. 2023：<https://arxiv.org/abs/2305.04247>，<https://github.com/Ning-D/Drone_BD_ControlArea>
- Zhu et al. 2023：<https://arxiv.org/abs/2310.18572>
- Le Mansec et al. 2023：<https://revistaseug.ugr.es/index.php/IJRSS/article/view/33244>
- JAS-2v2：<https://github.com/AngeIine/JAS_2v2>，<https://neurips.cc/virtual/2026/poster/138978>
- BFMD：<https://github.com/Ning-D/BFMD>；BadmintonQA：<https://github.com/Ning-D/BadmintonQA>
- floodlight：<https://github.com/floodlight-sports/floodlight>；LaurieOnTracking：<https://github.com/Friends-of-Tracking-Data-FoTD/LaurieOnTracking>
- SoccerCPD：<https://github.com/hyunsungkim-ds/soccercpd>，<https://arxiv.org/abs/2206.10926>
- DoublesEval：<https://arxiv.org/abs/2608.24439>，<https://github.com/Chengjt1999/DoublesEval>
- Bridging the Gap：<https://arxiv.org/abs/2508.13507>
- Badminton Formation Tool：<https://github.com/alexshung/badminton-formation>
- Shot2Tactic-Caption：<https://github.com/Ning-D/Shot2Tactic-Caption>，<https://arxiv.org/abs/2510.14617>
- Badminton Europe 教练教育：<https://development.badmintoneurope.com/cms/?cmsid=341&pageid=5514>
