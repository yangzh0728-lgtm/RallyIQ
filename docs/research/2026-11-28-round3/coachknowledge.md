# RallyIQ 教练知识来源调研（第 3 轮）：可引用的权威羽毛球教练知识与运动科学常模

> 注：原始调研稿。许可证和数字已另行逐条核查，更正见 `../2026-11-28-web-research-round3.md` 第六节和 `verification.json`；不一致时以核查为准。


调研日期：2026-11-28。范围：BWF 教练教育手册、各国协会技术资源、同行评审的运动科学文献（步法、启动步/分腿垫步、移动效率、击球生物力学、伤病风险）、以及可用于“业余水平对标”的定量常模（回合时长、拍数、休息时间、跑动距离、杀球速度等）。不重复前几轮已覆盖的数据集与模型（TrackNet、ShuttleSet、CoachAI 等）。

> 核验说明：本轮所有许可证/版权信息都来自原文页面或 PDF 首页的声明（逐条注明）。网页抓取预算受限（共享配额耗尽多次），少数条目只核验到摘要或版权页，已在条目内标注“未核验”或“待核验”，**不要把未核验的数字写进规则阈值**。所有数字均为原文数值，单位换算处注明“换算”。

---

## 一、结论先行：Top 5（按“对 RallyIQ 业余视频报告的可落地程度”排序）

| 排名 | 来源 | 许可 | 为什么排前面 |
|---|---|---|---|
| 1 | Santiano 等 2025《用无标记动捕量化羽毛球比赛中的外部机械功》（J Sports Sci；BWF 发展网站托管） | **CC BY** | 本轮找到的唯一一份**大学级（次精英、最接近业余高手）**、分单/双打和男女的每分回合常模：回合时长、休息、击球频率、每分跑动距离、每分弓步/跳跃次数。可直接对标 RallyIQ 现有指标。 |
| 2 | Gómez 等 2020《长回合与下一回合表现》（PLoS ONE） | **CC BY** | 8965 个精英回合：普通回合时长/拍数、“长回合”的数据驱动阈值、拍间隔 ≈0.9–1.0 s、长回合后的休息与失误变化。可做 `match.rally_len.*`、`tempo.*` 的精英参照上限。 |
| 3 | Shishido & Nishijima 2025《世界顶尖选手的启动步特征》（PLoS ONE） | **CC BY** | 本轮找到的唯一一项给出顶尖选手**启动步到离地反应时 ≈0.25 s** 的比赛视频研究，测量方式（30 fps 转播视频）与 RallyIQ 的手机视频 + RTMO 姿态可复现。 |
| 4 | Lam 等 2020《羽毛球弓步下肢生物力学：系统性范围综述》（PeerJ） | **CC BY（任何用途）** | 弓步频次（每场约 52 个半弓步 + 46 个前弓步）、冲击负荷、职业 vs 业余的足底受力差异、反手前场弓步负荷最高等；最适合做“弓步/护膝护踝”类建议的引用依据。 |
| 5 | Stepper 等 2025《羽毛球伤病系统综述：发生率、特征与风险因素》（BMJ Open SEM） | **CC BY-NC 4.0**（禁止商业再利用原文） | 最新最全的伤病流行病学：1–4 次/1000 小时、下肢占 41–92%、既往伤史→复发 51% 等。只引用事实与数字 + 链接，不复制原文段落。 |

补充推荐（6–8）：BWF 教练教育手册 L1/L2（权威术语与技术模型，© BWF，只能改写+链接）；Guo 等 2025 JSSM（国家级男单 IMU：每局 704 m，局胜者跑得更少）；Wang 等 2024 Bioengineering（启动步对正手前场弓步的生物力学影响，CC BY）。

> 许可版本说明：表中“CC BY”均来自原文的 “Creative Commons Attribution License” 声明；抓取到的文本里只有 Shishido 2025（PLoS ONE 页面）被摘要为 4.0、Wang 2024 的元数据链接指向 3.0，其余未逐字看到版本号。署名要求在各版本中相同，对 RallyIQ 的用法没有影响。

---

## 二、RallyIQ 现状与接入点（读代码得出）

- 知识库 `knowledge/coaching/notes/<coach>/*.json` 目前只有**球星教学视频笔记**（安赛龙 24 期、郑思维 131 期），字段里有 `related_metrics`、`content_caveats`，`rallyiq/report/coach/advice.py::detect_focus` 用**硬编码阈值**（如发球得分率 < 40%、覆盖率 < 45%、每回合跑动比对手多 25%、长/短回合胜率差 ≥ 20 个百分点）产生 focus，再检索笔记。
- 这些阈值目前**没有文献依据**。本轮资料最直接的用途是：
  1. 给阈值加上“参照常模 + 引用”，例如 `match.rally_dur.mean_s`、`match.rally_len.mean`、`match.tempo.interval_mean_s`（休息）、`{pid}.tempo.given_s / prep_s`（拍间隔/准备时间）、`{pid}.move.per_rally_m`、`{pid}.dbl.*`。
  2. 新建一类**证据卡（evidence card）**笔记：建议放在 `knowledge/coaching/evidence/<source_id>.json`，字段沿用现有笔记（`url`、`summary`、`key_points`、`related_metrics`、`content_caveats`），再加 `citation`（作者-年份-期刊-DOI）、`licence`（SPDX 或“© 版权所有”）、`quote_policy`（`paraphrase_only` / `short_quote_ok`）、`norms`（结构化数值：`{metric, value, unit, population, n}`）。`ground_sources` 已经会把模型引用的 id 映射回链接，证据卡可以直接复用这条路径。
  3. 报告里的话术建议固定为：“精英男单普通回合约 6.3 s、6.8 拍（Gómez 等，2020，PLoS ONE，CC BY）”——**数值 + 人群 + 出处**三件套，避免把精英常模当作业余目标。

---

## 三、条目详情（12 条）

### 1. Santiano 等 2025：大学级选手单/双打每分回合负荷常模 ★Top 1

- **出处**：Santiano F, Ison S, Emmerson J, Colyer S. *Using markerless motion analysis to quantify sex and discipline differences in external mechanical work during badminton match play.* Journal of Sports Sciences 2025; 43(12):1158–1166. DOI: [10.1080/02640414.2025.2489863](https://doi.org/10.1080/02640414.2025.2489863)
- **链接**：BWF 发展网站托管全文 PDF：<https://development.bwfbadminton.com/wp-content/uploads/2025/05/Using-markerless-motion-analysis-to-quantify-sex-and-discipline-differences-in-external-mechanical-work-during-badminton-match-play.pdf> ；巴斯大学条目：<https://researchportal.bath.ac.uk/en/publications/using-markerless-motion-analysis-to-quantify-sex-and-discipline-d/>
- **许可**：PDF 原文声明 “Open Access article distributed under the terms of the Creative Commons Attribution License”，“© 2025 The Author(s). Published by Informa UK Limited, trading as Taylor & Francis Group” → **CC BY**（抓取文本未显示版本号），商用可引用/改写，须署名。
- **样本**：大学级选手 14 男 14 女（Tier 2/3，校一/二/三队），9 场单打 + 6 场双打，每场 30 分；8 台 200 Hz 同步相机做无标记动捕。
- **常模（每分回合，估计边际均值）**：

| 指标 | 男单 | 男双 | 女单 | 女双 |
|---|---|---|---|---|
| 回合时长 (s) | 6.50 | 5.37 | 5.59 | 5.89 |
| 回合间休息 (s) | 8.85 | 8.71 | 9.07 | 8.69 |
| 工作:休息比 | 0.67 | 0.66 | 0.62 | 0.73 |
| 击球频率 (拍/s) | 0.97 | 1.10 | 0.80 | 1.01 |
| 弓步次数/分 | 0.90 | 0.33 | 0.53 | 0.24 |
| 跳跃次数/分 | 0.56 | 0.30 | 0.68 | 0.27 |
| 头顶击球/分 | 0.94 | 0.43 | 0.97 | 0.49 |
| 跑动距离/分 (m) | 9.54 | 5.30* | 7.12* | 4.55 |

  \*原文这两格的置信区间印刷有误（点估计落在区间外），引用时注明“以原文为准”。另：校一队男单回合 7.24 s、弓步 1.01 次/分；单打机械功高于双打（ES 0.44），男性高于女性（ES 0.60），男性中水平越高做功越多（ES 0.39）。
- **接入 RallyIQ**：把这张表做成 `norms` 写进证据卡，直接对标 `match.rally_dur.mean_s`、`match.tempo.interval_mean_s`、`{pid}.move.per_rally_m`；业余用户的“目标区间”默认取大学级数值，例如“你的单打每分跑动 14 m，比大学级男单的约 9.5 m 多一半，说明回位路线或预判有改进空间（Santiano 等，2025，CC BY）”。注意 RallyIQ 的回合时长若从发球帧到落地帧计算，口径与原文一致，可直接比较。

### 2. Gómez 等 2020：精英单打回合时长、拍数与“长回合”阈值 ★Top 2

- **出处**：Gómez MÁ, Leicht AS, Rivas F, Furley P. *Long rallies and next rally performances in elite men's and women's badminton.* PLoS ONE 2020; 15(3): e0229604. DOI: [10.1371/journal.pone.0229604](https://doi.org/10.1371/journal.pone.0229604)
- **链接**：<https://researchonline.jcu.edu.au/63416/1/Gomezetal_RallyBadminton_2020.pdf> ；PMC：<https://pmc.ncbi.nlm.nih.gov/articles/PMC7053721/>
- **许可**：“© 2020 Gomez et al. … distributed under the terms of the Creative Commons Attribution License, which permits unrestricted use … provided the original author and source are credited” → **CC BY**。
- **数据**：2015 年超级系列赛 + 世锦赛，随机 60 场男单（4475 回合）+ 60 场女单（4490 回合）。
- **常模**：
  - 普通回合：男单 6.3 ± 3.1 s、6.8 ± 3.4 拍；女单 6.5 ± 3.1 s、6.1 ± 3.2 拍。
  - “长回合”由聚类得出：男 13–79 s / 14–72 拍，女 11–56 s / 11–52 拍；长回合均值男 21.1 s / 22.3 拍，女 19.7 s / 19.4 拍；占比男约 19.4%（摘要）。
  - 拍间隔（time between strokes）中位数：男 ≈0.90–0.96 s，女 ≈0.99–1.03 s。
  - 长回合后的休息中位数约 23–33 s，下一回合约 17–26 s；男单某一聚类中，发球方非受迫失误从长回合的 10.0% 升到下一回合的 23.1%。整体上长回合对下一分胜负没有显著影响（男 p = 0.106，女 p = 0.083）。
- **接入 RallyIQ**：① `match.rally_len.buckets` 的分桶边界可用“≥14 拍 = 长回合”（男）/“≥11 拍”（女）并标注出处；② `{pid}.tempo.given_s`（给对手的时间）与 0.9–1.0 s 的精英拍间隔对比，解释“节奏慢”；③ 现有规则“长回合胜率比短回合低 ≥20 个百分点”可以引用本文“长回合后下一分失误率上升”的发现，作为体能/专注力建议的依据。

### 3. Shishido & Nishijima 2025：顶尖选手启动步（split-step）反应时 ★Top 3

- **出处**：Shishido H, Nishijima T. *Characteristics of split-step skills of the world's top athletes in badminton.* PLoS ONE 2025; 20(1): e0316632. DOI: [10.1371/journal.pone.0316632](https://doi.org/10.1371/journal.pone.0316632)
- **链接**：<https://pmc.ncbi.nlm.nih.gov/articles/PMC11698525/>
- **许可**：**CC BY**（页面原文：“permits unrestricted use, distribution, and reproduction in any medium, provided the original author and source are credited”；抓取摘要标为 4.0）。
- **数据**：2023 世锦赛男单前四（Vitidsarn、奈良冈功大、Antonsen、Prannoy）7 场比赛，BWF 官方转播视频切成 **30 fps**（每帧 0.03 s），固定俯视机位；有效场景 43/63/42 个（Antonsen 15 个被排除）。
- **常模**：从对手击球（打到己方正手后场）开始的启动步，到“一只脚离地”的反应时：Vitidsarn 0.24 ± 0.06 s、奈良冈 0.24 ± 0.03 s、Prannoy 0.25 ± 0.04 s，**整体平均 0.25 s**，选手间无显著差异。（原文统计量自身有前后不一致处，引用均值即可。）
- **接入 RallyIQ**：这是本轮找到的唯一一项用“30 fps 转播视频”测得的启动步常模，与 RallyIQ 的手机/运动相机 30–60 fps + RTMO 脚踝关键点完全同一测量范式。可新增指标 `{pid}.footwork.split_react_s` = 对手击球帧（GBM 击球检测）→ 本方首只脚踝离地帧，用 0.25 s 做精英参照；业余用户若 >0.4 s，教练报告可写“对手出手后你起动偏晚，先练启动步节奏”，并检索郑思维/安赛龙笔记中 `aspects: split_step` 的练习。注意 30 fps 的量化误差为 ±0.033 s，60 fps 更可靠。

### 4. Lam 等 2020：羽毛球弓步下肢生物力学系统性范围综述 ★Top 4

- **出处**：Lam WK 等. *Biomechanics of lower limb in badminton lunge: a systematic scoping review.* PeerJ 2020; 8: e10300. DOI: [10.7717/peerj.10300](https://doi.org/10.7717/peerj.10300)
- **链接**：<https://peerj.com/articles/10300> ；PMC：<https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7648456/>
- **许可**：“distributed under the terms of the Creative Commons Attribution License, which permits unrestricted use, distribution, reproduction and adaptation in any medium and for any purpose provided that it is properly attributed” → **CC BY**（允许任何用途，含商用与改编）。
- **数据**：纳入 20 篇研究、314 名受试者（264 男 50 女）。
- **常模/结论**：
  - 一场比赛平均约 **52.2 次半弓步 + 46.1 次前弓步**，弓步占比赛时间 **15% 以上**；弓步冲击可达 **2.5 倍体重**；高强度弓步时跟腱负荷 6–12 倍体重、髌腱约 5 倍体重。
  - 膝、踝伤病占 63%–92%（引自 Herbaut 等 2018）。
  - 水平差异：职业选手的水平地面反作用力峰值和加载率**小于**业余选手，触地时间更短；职业选手足底压力集中在内侧前掌和拇趾，业余选手集中在外侧前掌和小趾（外侧负荷过高可能提示内翻着地、踝扭伤风险）；职业选手膝关节力矩更大。
  - 方向：反手侧前场弓步的足底负荷最高；前弓步的踝关节压缩力与重心减速大于后退弓步；“跨步弓步”比“跳弓步”更省力（Kuntze 2010）。
  - 疲劳会破坏协调、加大肌腱负荷。
- **接入 RallyIQ**：① 用 RTMO 姿态估计弓步次数（髋–膝–踝角 + 前脚跨距阈值），对标“每场约 98 次弓步”；② 规则：反手前场弓步膝关节内扣（膝–踝–髋在冠状面的偏离）→ 引用本文“反手前弓步负荷最高 + 外侧负荷与踝扭伤风险”给出“脚尖与膝同向、减速靠后腿”的提示；③ 比赛后半段弓步深度/回位速度下降 → 引用“疲劳影响协调”。只能给风险提示，不做诊断。

### 5. Stepper 等 2025：羽毛球伤病系统综述 ★Top 5

- **出处**：Stepper B, Hecksteden A, Stagge H, Faude O, Donath L. *Systematic review on badminton injuries: incidence, characteristics and risk factors.* BMJ Open Sport & Exercise Medicine 2025; 11(1): e002127. DOI: [10.1136/bmjsem-2024-002127](https://doi.org/10.1136/bmjsem-2024-002127)
- **链接**：<https://pmc.ncbi.nlm.nih.gov/articles/PMC11781153/>
- **许可**：页面声明 “Creative Commons Attribution Non Commercial (CC BY-NC 4.0) … Re-use permitted under CC BY-NC. No commercial re-use.” → **CC BY-NC 4.0**。RallyIQ 若商用：只陈述事实与数字并链接，不复制原文段落/表格。
- **数据**：纳入 21 项研究（正文；摘要写 19 项，原文自相矛盾）。
- **常模**：
  - 发生率多为 **1–4 次/1000 小时**（个别研究最高约 7）；只含精英的研究约 3.4–5/1000 h；每人每年 0.09–1.09 次。一项业余研究（Marchena-Rodriguez，平均年龄约 50 岁）只有 0.13/1000 h。
  - **下肢**在所有研究中都是最多受伤部位（41%–92%）；上肢次之（12 项研究），其次背/躯干。
  - 劳损 25%–74%、急性 26%–73%；拉伤 11%–64%、扭伤 10%–61%；肌腱病 6%–14%、应力性骨折 5%–11%；73%–100% 为轻中度。
  - 风险因素（均为初步证据）：水平越高风险越高（精英膝以下伤 58% vs 业余 45%）；**既往伤史**（一项研究中 51% 为复发）；年龄（结论不一）；单打略高于双打；伤病在 1 月和 8 月（假期后）出现高峰；训练量突增（引自一般运动医学文献）。
- **接入 RallyIQ**：用于报告“身体负荷”段落的安全提示：当 `{pid}.move.distance_m`、弓步次数或比赛场次较用户近期均值骤增时，提示“负荷突增是常见受伤诱因，长假后复训尤其要循序渐进（Stepper 等，2025）”；并在知识库 `aspects: injury_prevention` 的笔记（如安赛龙稳定性训练）旁挂这条证据卡。

### 6. BWF 教练教育手册 Level 1 / Level 2 + BWF 教练框架（USA Badminton 同样采用）

- **出处**：Badminton World Federation. *BWF Coach Education – Coaches' Manual Level 1*（第 2 版）与 *Level 2*（第 1 版，2013 年 9 月）；*BWF Coaching Framework*（2025）。
- **链接**：L2 英文 PDF：<https://development.bwfbadminton.com/wp-content/uploads/2016/08/BWF_Coach_Manual_Level_2_English.pdf> ；教练教育页：<https://development.bwfbadminton.com/coaches> 、<https://development.bwfbadminton.com/?p=61>（L1 手册“免费下载”）；框架：<https://development.bwfbadminton.com/wp-content/uploads/2025/04/BWF-Coaching-Framework.pdf> ；USA Badminton 采用 BWF 体系的公告：<https://usabadminton.org/usa-badminton-adopts-bwf-coach-certification-programs/>
- **许可**：L2 手册印有 “© Badminton World Federation”“First Published September 2013”“1st Edition”；L1 页面只写“免费下载”，未见任何开放许可 → **版权所有（all rights reserved）**。网上 Scribd、badminton.lv 等第三方副本不是官方发布源，不要引用或转存。
- **内容与数字**（L2 已核验）：模块 = 概述 / 如何执教 / 何时执教 / 表现要素（技术-击球、技术-移动、战术、身体、体能测试、心理、生活方式）。定量内容很少，主要是：顶级水平击球速度“超过 300 km/h”；训练负荷 = 量 × 强度（RPE 1–10）；分块练习每段约 15–30 分钟；年龄阶段（6–9、8–13、11–16、15–19、17+ 岁）；第 22 页“教练工具”把移动技能拆成：动态启动步连接各方向移动 → 启动步接弓步/跳跃 → 弓步击球与回位（膝与脚方向一致）→ 后退侧身跳/转体击球后控制落地再起动。
- **接入 RallyIQ**：不作为“数字常模”，而作为**术语与技术模型的权威来源**：把 taxonomy 中 `split_step / lunge / recovery / scissor_kick` 等 aspect 的中文定义对齐 BWF 的“启动–移动–击球–回位”四阶段，证据卡只放中文改写 + 页码 + 链接。报告话术示例：“按 BWF 教练手册的移动模型，击球后应先回位再准备下一次启动步（BWF Coach Manual L2, p.22）”。

### 7. Phomsoupha & Laffaye 2014：杀球速度随水平线性增长

- **出处**：Phomsoupha M, Laffaye G. *Shuttlecock velocity during a smash stroke in badminton evolves linearly with skill level.* Computer Methods in Biomechanics and Biomedical Engineering 2014; 17(S1): 140–141. DOI: [10.1080/10255842.2014.931550](https://doi.org/10.1080/10255842.2014.931550)
- **链接**：DOI 页（付费）；网上 worldbadminton.com 有第三方 PDF 副本，**不建议**作为引用链接。
- **许可**：PDF 印有 “© 2014 Taylor & Francis” → **出版社版权所有**；只能引用数字 + 出处。
- **数据与数字**：77 人按法国羽协排名分 6 级：精英 8、B 级 7、C 级 13、D 级 23、新手（无排名）15、非运动员 11。多普勒雷达 250 Hz 放在球员身后 3 m；每人 15 次正手杀球打 2 m × 2 m 目标区，取命中的最好 3 次。速度范围 **24.44–81.66 m/s**（换算约 88–294 km/h）；从非运动员到精英提高 **138%**；6 个水平两两差异均显著（F(5,71) = 86.79）。球速 0.05 s 后降到一半、0.25 s 后降到约 1/5。正文未给各级均值（只在图中）。
- **接入 RallyIQ**：RallyIQ 用 TrackNet 轨迹 + 单应性估算的是**出手后数帧的平均速度**，由于球速 0.05 s 内减半，30 fps 下测到的值会显著低于雷达初速——报告里只能说“相对水平”，并引用本文说明“杀球初速随水平线性增长、且衰减极快”；若要给“业余水平区间”，需用 60 fps + 出手后第一帧外推，并用自有数据校准，而不是直接比较 km/h。

### 8. Laffaye、Phomsoupha、Dor 2015：奥运男单决赛 20 年的时间结构变化

- **出处**：Laffaye G, Phomsoupha M, Dor F. *Changes in the Game Characteristics of a Badminton Match: A Longitudinal Study through the Olympic Game Finals Analysis in Men's Singles.* Journal of Sports Science and Medicine 2015; 14(3): 584–590.
- **链接**：<https://www.jssm.org/jssm-14-584.xml-Fulltext>
- **许可**：页面写 “Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License”，页脚另有“未经 JSSM 书面许可禁止全部或部分转载” → **CC BY-NC-ND 4.0 + 站点限制**；只引用数字 + 链接。
- **数据**：1992–2012 六届奥运男单决赛，537 个回合、5537 拍。
- **数字**：2012 年决赛回合 10.1 ± 0.7 s、休息 33.5 ± 1.5 s、1.3 拍/s、有效比赛时间 22.7%；摘要结论：击球频率 +34.0%，有效比赛时间 −34.5%，工作密度 −58.2%（休息变长、回合内更快）。击球类型分布 20 年间除高远球外没有显著变化。（注意：正文数字有多处自相矛盾，例如每回合拍数 12.0 与 10.2 并存，1992 年的部分数值不可靠，建议只用 2012 年数值与摘要结论。）
- **接入 RallyIQ**：作为“精英上限”的参照：`match.tempo.interval_mean_s`（精英决赛休息约 33 s，大学级约 9 s，见条目 1）和击球频率（精英 1.3 拍/s vs 大学级约 1.0）。报告可解释“比赛节奏”而不是要求业余用户追赶。

### 9. Guo 等 2025：国家级男单 IMU 外部负荷（局胜者跑得更少）

- **出处**：Guo Z, Jiang L, Liu C, Yang Z, Qin S, Jiang D, Bao D, Dai J, Liu H. *Using Inertial Measurement Units to Quantify External Load in Men's Singles Badminton Matches: Insights from Set Outcomes and Score Gaps.* Journal of Sports Science and Medicine 2025; 24: 901–909. DOI: [10.52082/jssm.2025.901](https://doi.org/10.52082/jssm.2025.901)
- **链接**：<https://jssm.org/jssm-24-901.xml-Fulltext>
- **许可**：**CC BY-NC-ND 4.0**（页面声明）。
- **数据**：18 名国家级男单（19–24 岁），55 场 110 局，Catapult Vector S7 IMU 100 Hz 佩戴在肩胛间。
- **数字（每局均值）**：跑动 **703.6 m**、PlayerLoad 74.06、爆发动作 55.85 次、变向 62.35 次（向左 45.77 / 向右 16.57）、加速 22.64、减速 15.44、跳跃 21.58。**局胜者比负者少跑约 135 m**（ED −134.84 m，p = 0.02），爆发动作、变向、加速也更少。
- **接入 RallyIQ**：直接支撑 `advice.py` 中“每回合跑动比对手多 ≥25%”这条规则：可在 focus 的解释里写“国家级男单中，赢下一局的一方通常跑得更少（Guo 等，2025）——多跑往往意味着被调动”。RallyIQ 的视频跑动距离是 2D 脚点轨迹，与 IMU 口径不同，只比较“你 vs 对手”的相对差，不比较绝对米数。


### 10. BWF Shuttle Time（学校/入门教学体系）

- **出处**：Badminton World Federation, *Shuttle Time*（教师手册、22 个教案、包容性指南、92 段视频，24 种语言）。
- **链接**：<https://shuttletime.bwfbadminton.com/faqs> ；教师资料入口：<https://shuttletime.bwfbadminton.com/?p=134>
- **许可**：FAQ 原话 “All Shuttle Time resources are Free to download.”；页面**没有任何版权/许可/改编条款** → 免费 ≠ 开放许可，按**版权所有**处理；如需转载/翻译/商用需联系 BWF Development 团队。
- **定量内容**：几乎没有比赛常模；面向 5–15 岁学生，强调分组游戏、简化/加难的进阶方式。
- **接入 RallyIQ**：适合作为**初学者（`level: beginner`）练习的权威来源**：给 `drills` 字段补充“BWF 推荐的入门练习”时，只写中文改写的练习名称与要点 + 链接，不搬运教案文字或视频。对业余用户报告里“基础动作不稳定”的 focus（如击球点低、握拍错误），可同时引用 Shuttle Time 视频链接作为外部学习资源。

### 11. Phomsoupha & Laffaye 2015：《羽毛球科学》综述（比赛特征、人体测量、生理、视觉、生物力学）

- **出处**：Phomsoupha M, Laffaye G. *The science of badminton: game characteristics, anthropometry, physiology, visual fitness and biomechanics.* Sports Medicine 2015; 45(4): 473–495. DOI: [10.1007/s40279-014-0287-2](https://doi.org/10.1007/s40279-014-0287-2)
- **链接**：<https://link.springer.com/10.1007/s40279-014-0287-2>（worldbadminton.com 上有第三方 PDF 副本，不要引用/转存）
- **许可**：订阅制期刊论文，本轮未读到任何开放许可声明（版权页因抓取预算未能核验）→ 按**出版社版权所有**处理，只引用事实与数字 + DOI。
- **数字**：该综述是羽毛球运动科学被引最多的总览（比赛时间结构、心率与能量代谢、弓步冲击、杀球速度、视觉反应），**本轮未能逐条核验其数值**，不要直接写入规则。其中“弓步冲击约 2.5 倍体重”已通过 Lam 2020（条目 4）转引核验。
- **接入 RallyIQ**：作为证据卡的“背景综述”引用（`citation` + `summary`），给 LLM 提供领域常识；具体阈值一律引用条目 1–3、8、9 等原始研究的已核验数值。后续如需数值，建议人工从 Springer 正式版本摘录并逐条标页码。

### 12. Wang 等 2024：启动步对前场弓步生物力学的影响（大学级选手）

- **出处**：Wang Y, Xu L, Jiang H, Yu L, Wu H, Mei Q. *Biomechanical Effects of the Badminton Split-Step on Forecourt Lunging Footwork.* Bioengineering 2024; 11(5): 501. DOI: [10.3390/bioengineering11050501](https://doi.org/10.3390/bioengineering11050501)
- **链接**：<https://mdpi.com/2306-5354/11/5/501/htm> ；PMC：<https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11117488/>
- **许可**：页面元数据的 rights 字段指向 `creativecommons.org/licenses/by/3.0/`（**CC BY**，署名即可商用）。
- **数据**：18 名大学级男性右手持拍选手（球龄约 7 年，每周 2–3 练），实验室模拟正手/反手前场弓步（3 s 内完成，步幅约 1.5 倍腿长），对比“先做启动步”与“直接弓步”；Vicon 200 Hz + 测力台 1000 Hz。
- **数字**：正手弓步加启动步后，触地时髋外展更大（−31.34° → −33.40°，p = 0.004）、膝屈曲角变化（−31.54° → −28.48°，p = 0.01），第一峰加载率 33.30 → 40.06（p = 0.04），第一–第二峰间隔 9.9% → 7.5%（p = 0.03）；反手弓步效果较小（仅膝/踝旋转、踝屈伸活动度有差异）。作者结论：启动步对**正手**前场弓步的效率更重要，反手需要进一步研究。原文自身有若干统计不一致（置信区间与 p 值矛盾等），引用时只用方向性结论。
- **接入 RallyIQ**：与条目 3 配合：条目 3 给“启动步时机”常模，本条给“为什么要做启动步”的生物力学依据。RallyIQ 若检测到用户上网前没有启动步（对手击球前后 ±0.3 s 内双脚无离地/下蹲），报告可引用本文说明“启动步会改变弓步的髋膝角度与受力节奏，正手上网尤其明显”，但不要声称“降低受伤风险”（本文未测伤病）。

---

## 四、许可与引用策略小结

| 许可类型 | 条目 | RallyIQ（可能商用）能做什么 |
|---|---|---|
| CC BY | Santiano 2025、Gómez 2020、Shishido 2025、Lam 2020、Wang 2024 | 可在商业产品中引用、改写、甚至摘录原文/表格数字，**须署名 + 链接 + 注明是否修改**。最适合写进证据卡与报告正文。 |
| CC BY-NC 4.0 | Stepper 2025（BMJ OSEM） | 原文/图表**不得商业再利用**。事实与数字本身不受版权保护，可用自己的话陈述并标注出处；不要把原文段落、表格或图片放进付费报告或知识库。 |
| CC BY-NC-ND 4.0（+ 站点禁止转载声明） | Laffaye 2015 JSSM、Guo 2025 JSSM | 同上，且不得改编；只引用数值 + 出处链接。 |
| 出版社版权（© Taylor & Francis、Springer 等，无开放许可） | Phomsoupha & Laffaye 2014（PDF 印 © Taylor & Francis）、2015 综述（未见开放许可） | 只引用事实/数字和极短引语（合理使用/合理引用范围），附 DOI。不要转存第三方镜像 PDF（如 worldbadminton.com 上的副本）。 |
| 协会版权（© Badminton World Federation；Badminton Canada/NCCP 材料） | BWF 教练手册 L1/L2、Shuttle Time、教练框架（“免费下载”但无开放许可） | 免费下载**不等于**开放许可。知识库只放中文改写的要点 + 原文链接 + 页码；不复制插图、不搬运整段文字；若要直接使用原文或做商业合作，需要书面许可（BWF Development 团队）。 |

**通用规则建议**（写进 `knowledge/coaching/README.md` 的“来源与版权”）：
1. 报告里的数字必须带“人群标签”（精英 / 大学级 / 国家级 / 业余），禁止把精英常模当作业余用户的及格线；业余用户默认用“与上一场自己比”+“与大学级常模比”。
2. 每条证据卡的 `quote_policy`：CC BY → `short_quote_ok`；其余一律 `paraphrase_only`。
3. 伤病相关内容统一加免责声明：“这是基于群体研究的风险提示，不是诊断；疼痛请就医”。

---

## 五、没找到 / 不建议的方向

- **Badminton England**：本轮搜索没有找到它公开发布、可下载的技术手册；它的教练资格（UKCC Level 2）由 1st4sport 颁证，课程材料只发给学员，不适合作为公开引用源。英国大学级常模可以用 Santiano 2025（巴斯大学）代替。
- **USA Badminton**：自 2020 年起直接采用 BWF 教练认证体系（官网公告“USA Badminton adopts BWF coach certification programs”），没有独立的技术手册，引用 BWF 即可。
- **Badminton Canada**：教练资料走 NCCP（加拿大国家教练认证计划）体系（<https://www.badminton.ca/page/41071/NCCP-Overview> 、<https://badminton.ca/page/35817/Coaching-Documents>），课程报名与材料多经 coach.ca 的 The Locker 平台；本轮抓取预算耗尽，**未能读取其文档清单与条款**，因此不列为条目。未见公开的、带定量常模的技术手册；如需引用，应先人工确认每份 PDF 的版权页。
- 业余水平的**比赛统计**（回合时长、击球分布）几乎没有高质量公开研究；最接近的是大学级（Santiano 2025）与国家级（Guo 2025）。建议 RallyIQ 用自己的用户数据（脱敏聚合）建立“业余常模”，并把文献常模作为上下界。

---

## 六、本轮发现但未能核验的候选（抓取预算耗尽，留给下一轮）

| 候选 | 链接 | 预期价值 | 状态 |
|---|---|---|---|
| 2023《男子青少年羽毛球比赛的记录分析与生理代谢反应》（Sports 11(2):35，MDPI；作者未核验） | <https://eprints.chi.ac.uk/6711/1/sports-11-00035.pdf> ；<https://mdpi.com/2075-4663/11/2/35> | 青少年（次精英）回合时长、拍数、心率、血乳酸，可补“非精英常模” | 作者、许可、数字均**未核验**（MDPI 期刊通常为 CC BY，需读原文确认） |
| MultiSenseBadminton（Scientific Data 2024） | <https://www.nature.com/articles/s41597-024-03144-z.pdf> ；<https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10997636/> | 可穿戴传感器 + 专家评分、含初/中/高水平受试者，可做“动作质量随水平变化”的对标 | 数据集与文章许可**未核验** |
| Gómez 等 2019《精英男女单打的时间参数与得分结果》（IJERPH 16(21):4057） | <https://mdpi.com/1660-4601/16/21/4057> | 不同比分情境下的回合/休息时间 | **未核验** |
| 《Incidence of injuries among amateur badminton players: A cross-sectional study》（2020） | <https://digibug.ugr.es/handle/10481/64168> | 业余人群伤病率；可能就是 Stepper 2025 转引的 Marchena-Rodriguez 研究（0.13/1000 h，平均年龄约 50） | 作者、期刊、许可均**未核验** |
| Cabello Manrique & González-Badillo 2003（BJSM 37:62） | <https://bjsm.bmj.com/content/37/1/62.info> | 经典比赛时间结构研究 | 数字与许可均**未核验**；在读到开放许可前按版权所有处理 |
| Chiminazzo 等 2018《不同水平男单的技术与时间特征》（IJPAS 18(2):245–254） | <https://ideas.repec.org/a/taf/rpanxx/v18y2018i2p245-254.html> | 直接比较不同水平，是“业余 vs 高水平”最相关的研究之一 | 付费墙，摘要数字**未核验** |
