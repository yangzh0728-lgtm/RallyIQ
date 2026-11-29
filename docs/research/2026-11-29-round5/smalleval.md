# 小样本评测：标注很少时怎样可靠地测精度（RallyIQ 第 5 轮调研）

> **核查更正（2026-11-29，已逐条读 LICENSE 并用独立脚本重算）**
> - 回合级符号翻转的中位 p 值原稿只用了 40 次随机分配。精确枚举后：k=34 分散时 0.0078（原稿 0.016），k=23 分散时 0.070（原稿 0.086，10–90 分位 0.023–0.15，最大 0.28），所以“分散”情形也不一定显著。集中情形复现（0.42–0.50）。
> - 前提：`rallyiq/events/config.py:46-47` 的注释写规则版召回 78%（约 45/58），不是 47/58。按 45/58 算，召回差 19 个点，McNemar p 为 0.00098–0.099，不再全部 <0.05。
> - 样本量：模型里视频间差异 τ 只加在召回上，F1 增益的视频间差异实际只有约 τ/2，所以所需视频数**偏乐观**。若真实 F1 增益的视频间标准差是 0.06，每段 60 拍约需 20 个视频。5 个点差异在 τ=0 时下限约 9 个视频（不是 10）。
> - 单视频功效：2000 次模拟为 0.10–0.20（原稿两处写法不一致）。
> - cleanlab：2.7.1 及之前是 AGPL-3.0+，2.8.0（2026-01-08）起是 Apache-2.0，写 `cleanlab>=2.8.0`。PyPI 的 `krippendorff` 包是 GPL-3.0，用自写实现。pygamma-agreement 是 MIT。
> - Hripcsak & Rothschild 2005 确认平均成对 F 等于正特异一致率（PSA）。“PSA<0.95 时小于 (1−PSA) 的差异不能解读”是本稿自己的经验规则，不是文献结论。
> - F3Set 仓库没有 LICENSE，数据限研究用途。

日期：2026-11-29　范围：击球检测（时间点事件，带容差匹配），也适用于回合切分和拍型分类。
脚本与输出：`sims/`
（`smalleval_lib.py` 是可直接搬进仓库的工具函数，`worked_example.py`、`power_sim.py`、`ttest_plan.py`、`agreement_check.py` 是本文所有数字的来源，`*.out` 是运行结果。只依赖 numpy 和 scipy，statsmodels 用于交叉核对。）

---

## 0. 结论先行

1. **单看 DJI_0009 这 58 个击球，规则版确实比学习打分器找到的多，但这个结论只对这一段视频成立。** 两者召回率相差 22.4 个百分点（47/58 对 34/58）。配对表只知道边际数，"两者都找到"的数量必然在 23 到 34 之间。把所有可能的配对表都算一遍，精确 McNemar 的 p 值在 0.00024 到 0.041 之间，全部小于 0.05。
2. **但这个 p 值假设各个击球相互独立，实际上它们按回合聚在一起。** 假设 58 拍分属 10 个回合。如果规则版多找到的击球分散在各个回合里，回合级符号翻转检验的 p 值中位数是 0.016 到 0.086。如果它们集中在 2 到 3 个回合（例如远端球员被遮挡的那几回合），p 值是 0.43 到 0.50，也就是**无法下结论**。
3. **有三点偏差会让这个比较对规则版更有利，而且都不是统计检验能修正的。** 第一，`rallyiq/events/config.py` 的注释显示，规则参数（`player_gap_fill_ms`、`floor_contact_h`、`self_feed_max_gap_ms` 等）就是在 DJI_0009 上调出来的，所以这段视频已经是开发集，不再是测试集。第二，只有 1 段视频，没法估计视频之间的差异，结论不能推广到其他场馆、机位或双打。第三，这里只比较了召回率，F1 还取决于误报数。按假设的误报数（规则 13 个、学习 7 个）算，两者 F1 是 0.797 对 0.687，回合聚类 bootstrap 给出的差值 95% 区间包含 0。
4. **要检测 5 个点的 F1 差异（双侧 α=0.05，功效 80%），大约需要 600 到 960 个标注击球，分布在 10 到 16 个视频片段里，每段约 60 拍。** 视频之间差异小时取下限，差异大时取上限。要检测 10 个点的差异，需要约 300 到 360 拍，分布在 5 到 6 个片段里；视频级置换检验至少要 6 个视频，p 值才可能低于 0.05。标注总量相同时，**多视频、每段短一些**明显优于少视频、每段长：同样 80% 功效，60 拍×12 段只要 720 拍，240 拍×7 段要 1680 拍。只有一段视频时，检测 5 个点差异的功效只有约 0.11 到 0.17。
5. **许可证有更新，任务前提需要修正：cleanlab 从 2.8.0（2026-01-08 发布）起改为 Apache-2.0。** 2.7.1 及更早版本是 AGPL-3.0+。依赖要写成 `cleanlab>=2.8.0`。PyPI 上的 `krippendorff` 包（fast-krippendorff）是 GPL-3.0，建议用本文附的 20 行 numpy 实现代替。scipy 和 statsmodels 都是 BSD-3。

---

## 1. Top 7 排名

| # | 名称 | 许可证（已读 LICENSE） | 在 RallyIQ 中的作用 |
|---|---|---|---|
| 1 | **scipy.stats + scipy.optimize**：按回合或视频的聚类 bootstrap、符号翻转置换、`binomtest`、`linear_sum_assignment` | BSD-3-Clause | 整个评测协议的计算引擎，不需要额外依赖 |
| 2 | **statsmodels**：`proportion_confint(method='wilson')`、`mcnemar(exact=True)`、`TTestPower`、`cohens_kappa` | BSD-3-Clause | 区间和检验的交叉核对，以及按视频数做样本量规划 |
| 3 | **F1 的 Wilson 间接区间**（Lam, Gopal & Qian, arXiv 2309.14621） | 论文，只用公式，不引入代码 | 小样本 F1 区间，不需要 TN（真负例），适合事件检测 |
| 4 | **配对样本量公式与模拟法**：Connor 1987 的 McNemar 样本量公式，Card et al. 2020 的功效分析方法（配套 notebook） | 论文；notebook 仓库为 Apache-2.0 | 回答"要标多少拍"；本文的 `power_sim.py` 就是这一套方法 |
| 5 | **cleanlab ≥2.8（置信学习）**，以及 Northcutt et al. 2021 关于测试集标签错误的研究 | Apache-2.0（≥2.8.0）；≤2.7.1 为 AGPL-3.0+ | 用学习打分器的折外概率给候选点排序，把"最可能标错"的截图优先交给 sam 复核 |
| 6 | **时间事件的标注一致性**：Hripcsak & Rothschild 2005 的正例特异一致率，自写 Krippendorff α，可选 pygamma-agreement | 论文；pygamma-agreement 为 MIT；`krippendorff` 包为 GPL-3.0（不用） | 量化标注噪声的上限，判断 5 个点的差异是否小于标签噪声 |
| 7 | **体育事件检测基准的评测惯例**：SoccerNet tight/loose、E2E-Spot mAP@δ、F3Set、ShuttleSet | sn-spotting 为 MIT，spot 为 BSD-3，CoachAI-Projects 为 MIT，F3Set 无 LICENSE（保留所有权利） | 多容差报告、按比赛或视频划分测试集；这些基准都不报置信区间，靠的是几千个事件的规模，RallyIQ 没有这个规模 |

---

## 2. 逐项详情

### 2.1 scipy（统计与匹配引擎）
- 链接：https://github.com/scipy/scipy （LICENSE.txt，BSD-3-Clause，已读）。本机测试版本 1.18.1。
- 用到的调用：
  - `scipy.stats.binomtest(k, n).proportion_ci(method='wilson')`：Wilson 区间。
  - `scipy.stats.binomtest(min(b,c), b+c, 0.5)`：精确 McNemar（只用不一致对）。
  - `scipy.stats.bootstrap((cluster_idx,), stat, vectorized=False, method='BCa')`：对**回合或视频的下标**重抽样，BCa 的 jackknife 也随之变成留一回合（或留一视频）。
  - `scipy.stats.permutation_test`：也可以用，但 F1 是先在各回合汇总、再合并计算的统计量，自写符号翻转检验更直接（见 `smalleval_lib.sign_flip_test`）。
  - `scipy.optimize.linear_sum_assignment`：最优一对一匹配。
- 报告数字：本仓库 `evaluation/metrics.py::_greedy_match` 是按 |dt| 从小到大的贪心匹配。反例：真值 [0, 90] ms，预测 [60, 150] ms，容差 100 ms。贪心先配 (90, 60)，结果只有 1 对；最优匹配是 (0, 60) 和 (90, 150) 两对（见 `agreement_check.py` 输出）。击球间隔通常大于 300 ms，所以影响小；但预测有"双响"时会少计 TP。
- 接入方式：把 `_greedy_match` 换成 `smalleval_lib.match_events`（接口相同，返回 (i, j, dt)），再让 `EventStats` 额外输出每个回合的计数行 `[tpA, fpA, fnA, tpB, fpB, fnB]`。之后所有区间和检验都基于这些行计算。

### 2.2 statsmodels
- 链接：https://github.com/statsmodels/statsmodels （LICENSE.txt，BSD-3-Clause，已读）。本机测试版本 0.15.0。
- 调用：
  - `statsmodels.stats.proportion.proportion_confint(k, n, method='wilson')`：与 scipy 的结果一致，58 拍的例子已核对。
  - `statsmodels.stats.contingency_tables.mcnemar([[both, b], [c, neither]], exact=True)`：与 `binomtest` 的结果一致（0.041 和 2.44e-4）。
  - `statsmodels.stats.power.TTestPower().solve_power(effect_size=Δ/sd, alpha=.05, power=.8)`：已知每个视频 ΔF1 的标准差时，求所需视频数（见第 5 节）。
  - `statsmodels.stats.inter_rater.cohens_kappa(table)`：击球方（近端或远端）、拍型等**分类属性**的一致性。在模拟数据上它给出 0.851，自写 α 给出 0.852，基本一致。
- 接入方式：作为 `evaluation/requirements.txt` 中的可选依赖，用于 CI 里的交叉核对。产品运行时不需要它。

### 2.3 F1 的 Wilson 间接区间（Lam, Gopal & Qian 2023/2024）
- 链接：https://arxiv.org/abs/2309.14621 （stat.ME，v2 修订于 2024-06-09；页面没有写正式发表的期刊或会议）。论文只提供公式，没有代码依赖。
- 方法：先算 F* = TP/(TP+FP+FN)，把它当作 ν = TP+FP+FN 个条目上的比例，求 Wilson 区间，然后用 **F1 = 2F*/(1+F*)** 把区间端点换算成 F1。整个过程**不需要 TN**，正好适合事件检测（事件检测的 TN 无法定义）。
- 论文数字（表 3，名义水平 95%，n=25）：Wilson 间接法覆盖率 0.950 到 0.954，Wilson 直接法 0.949 到 0.953，Wald 法 0.903 到 0.929（偏低），Clopper-Pearson 法 0.971 到 0.976（偏保守）。论文建议 n≤100 时用两种 Wilson 方法之一。
- 局限：它假设条目独立，不处理回合聚类。所以它只作为"单视频、iid 下限"的区间报告，正式结论用聚类方法。
- 接入方式：在 `EventStats.summary()` 里加一个字段 `f1_ci_iid`，实现是 `smalleval_lib.f1_ci_wilson_indirect`，约 5 行。
- 相关包：jacobgil/confidenceinterval（https://github.com/jacobgil/confidenceinterval ，LICENSE 为 MIT，已读）实现了 Takahashi 等人 2022 年的解析 F1 区间，以及 Wilson 和 BCa。但它的输入是逐样本的 y_true/y_pred，需要 TN，而且是 iid 假设，所以不建议直接用于击球事件。

### 2.4 样本量与功效：Connor 1987 + Card et al. 2020
- Connor, R. J. (1987). *Sample size for testing differences in proportions for the paired-sample design*. Biometrics 43(1):207–211（https://scilit.com/publications/e6493caa68f47bb77f70f2054169ba3f ）。McNemar 检验所需的配对条目数为
  **n = [z₁₋α/₂·√ψ + z₁₋β·√(ψ − δ²)]² / δ²**，
  其中 δ 是召回率差，ψ 是不一致率（恰好只被一个模型找到的击球占比）。
- Card et al. 2020, *With Little Power Comes Great Responsibility*（EMNLP；https://arxiv.org/abs/2010.06595 ），notebook 仓库是 https://github.com/dallascard/NLP-power-analysis （Apache-2.0，已读）。报告数字：机器翻译常用的 2000 句测试集，检测 1 个 BLEU 点差异的功效只有约 75%；他们的结论是大量 NLP 比较功效不足。核心建议是**用模拟做功效分析**：先假设一个生成模型，再看检验的拒绝率。
- 接入方式：本文的 `power_sim.py` 就是按这个思路写的分层生成器（视频 → 回合 → 击球，加上误报）。等有了 3 段以上的视频，用实测的 ψ、回合方差和视频间方差重新跑一遍，再决定下一批标多少。

### 2.5 cleanlab（置信学习，标签错误检测）
- 链接：https://github.com/cleanlab/cleanlab 。
- **许可证（已核实）：** master 分支 LICENSE 是 Apache-2.0。PyPI 元数据显示 2.7.1（2025-02-27 发布）为 "AGPLv3+"，2.8.0（2026-01-08）和 2.9.0（2026-01-13）为 Apache-2.0。**必须写成 `cleanlab>=2.8.0`**，否则可能装到 AGPL 版本。
- 已核对的 API（2.9.0）：
  - `cleanlab.filter.find_label_issues(labels, pred_probs, return_indices_ranked_by='self_confidence', filter_by=...)`
  - `cleanlab.rank.get_label_quality_scores(labels, pred_probs, method=...)`
- 相关研究：Northcutt, Athalye & Mueller 2021, *Pervasive Label Errors in Test Sets Destabilize ML Benchmarks*（https://arxiv.org/abs/2103.14749 ，数据 https://github.com/cleanlab/label-errors ）。
  - 10 个数据集的测试集平均至少有 3.3% 的标签错误，ImageNet 验证集至少 6%。
  - 置信学习标出的候选里，平均 51% 经人工确认确实标错。
  - 在纠正后的 ImageNet 上，测试集错标比例只要再增加 6%，ResNet-18 就会反超 ResNet-50；CIFAR-10 上错标比例增加 5%，VGG-11 就会反超 VGG-19。
  - 对 RallyIQ 的含义：**5 个点量级的差异，和标签噪声在同一个数量级。**
- 接入方式：`scripts/learn_hits.py` 已经有按 group 划分的 `oof_probs`（折外概率）。把每个候选点的 `y`（是否匹配到人工击球）和 `np.c_[1-p, p]` 传给 `find_label_issues`，取排名前 10 到 20 的候选点，生成截图页交给 sam 复核。这样 sam 每次只看最可疑的点，符合"只改错、看截图"的工作方式。注意：漏标的击球如果根本不在候选列表里，这个方法找不到，需要用 3.5 节的抽查补上。

### 2.6 时间事件的标注一致性
- Hripcsak & Rothschild 2005, *Agreement, the F-measure, and reliability in information retrieval*, JAMIA 12(3):296–298（https://pmc.ncbi.nlm.nih.gov/articles/PMC1090460 ）。结论：负例无法定义时，κ 随负例数增加而趋近 F-measure。因此两个标注者在容差内一对一匹配后的 **F1，即"正例特异一致率"（PSA）**，是击球标注一致性的首选指标。
- Krippendorff α 适合两类情况：一是**已匹配击球的分类属性**（击球方、拍型、"不确定"标记）；二是把时间切成宽度为 2×容差的格子，再算二值 α。在模拟数据上，同样的两份标注，PSA 是 0.967，切格 α 只有 0.817，因为相邻格子会被当作不一致。所以切格 α 只作为辅助，主要看 PSA 加上时间偏差的标准差。
- 许可证：PyPI 的 `krippendorff`（https://github.com/pln-fing-udelar/fast-krippendorff ）LICENSE.txt 是 **GPL-3.0**，不建议进入商业仓库。`smalleval_lib.krippendorff_alpha_nominal` 是自写实现，在 Krippendorff (2011) 的标准例子上算出 0.743，与原文一致。
- pygamma-agreement（https://github.com/bootphon/pygamma-agreement ，LICENSE 为 MIT，已读）实现了 Mathet 等人的 γ 一致性，适合区间型标注，例如回合起止。它默认的 MIP 求解器是 GLPK（GNU 项目，GPL）。仅在内部评测中使用、不分发时问题不大。
- 接入方式：在 `evaluation/tools/label_tool` 里加一个"盲标模式"，再加一个 `agreement.py` 输出 PSA、偏差分布和属性 α。流程见 3.5 节。

### 2.7 体育事件检测基准的评测惯例（方法参考）
- **SoccerNet 动作检测**：https://github.com/SoccerNet/sn-spotting （LICENSE 为 MIT，限代码；数据条款另行规定，未核实）。
  - 2023 挑战赛报告（https://arxiv.org/pdf/2309.06006 ）定义 loose Average-mAP 的容差为 5 到 60 秒，tight Average-mAP 为 1 到 5 秒。Average-mAP 是不同容差下 mAP 曲线下的面积。
  - 冠军成绩：tight 71.31，loose 78.56。球权动作检测按 mAP@1 排名，冠军 86.47。
  - **报告里没有置信区间、显著性检验，也没有多次运行的方差。**
- **E2E-Spot**（Hong et al., ECCV 2022）：https://github.com/jhong93/spot （BSD-3，已读）。
  - 指标是 AP@δ 帧（δ=1, 2），预测时间落在 δ 帧以内且类别正确才算命中。
  - Tennis 数据集：28 场比赛，3,345 个片段，33,791 个事件，9 场比赛留作测试。mAP 为 96.1（δ=1）和 97.7 到 98.1（δ=2）。同样不报方差。
- **F3Set**（ICLR 2025）：https://arxiv.org/abs/2504.08222 ，仓库 https://github.com/F3Set/F3Set **没有 LICENSE 文件，按保留所有权利处理**；论文还声明数据仅限学术研究。
  - 114 场网球比赛，11,584 个回合，42,846 拍。
  - 指标：容差 ±1 帧的事件 F1（F1_evt）、元素 F1（F1_elm）、编辑距离分数（Edit）。
  - **测试集片段来自不同的视频。**
  - F3ED 的成绩：F1_evt 40.3，F1_elm 75.2，Edit 74.0。
  - 质控方式是多轮随机抽查回合加多数投票，**没有报告标注一致性数值**。
- **ShuttleSet**（KDD 2023）：https://github.com/wywyWang/CoachAI-Projects （根目录 LICENSE 为 MIT）。44 场比赛，104 局，3,685 个回合，36,492 拍。
- 对 RallyIQ 的启示有四点：
  1. 要同时报告多个容差（tight/loose）。
  2. 测试集按比赛或视频划分。
  3. 这些基准靠几千到几万个事件来压低方差，所以从不报区间。RallyIQ 只有几十到几百个事件，**必须报区间**。
  4. 容差要按毫秒定，不要按帧定：手机 30 fps，DJI 可能 60 fps。

---

## 3. 评测协议 v1（训练线程可以直接采用）

### 3.1 数据划分（最重要）
- **划分单位是视频**，按拍摄场次和场馆分组，同一场次不能跨划分。分成三部分：
  - `dev`：可以反复调参，DJI_0009 归到这里。
  - `test`：封存。只在里程碑或发布前评测，每次评测都写入 `evaluation/test_log.jsonl`，记录时间、commit、看过几次。
  - 训练集。
- 规则参数和打分阈值一旦在某段视频上调过，这段视频就永久归入 dev。`config.py` 注释里引用的 DJI_0009 数字，今后只能写成"开发集数字"。
- 测试集按条件分层：机位（底线后低位、侧面）、单打或双打、设备（手机或 DJI）、场馆。**每个视频只标 1 到 2 个回合块，约 60 拍，不要一次把整段视频标完。** 理由见第 5 节。

### 3.2 匹配与容差
- 用**最优一对一匹配**（`linear_sum_assignment`；mir_eval 的 `mir_eval.util.match_events` 用的是 Hopcroft-Karp，思路相同，MIT 许可）代替贪心匹配。
- **容差按毫秒定义**，同时报告 tight 和 loose 两档：
  - tight 取 ±33、±67、±100 ms 三个值，报告它们的平均 F1（`tight_avgF1`）。
  - loose 取 ±200 ms。
  - 主指标沿用 ±100 ms，对应当前 30 fps 下的 3 帧。注意：60 fps 素材上现在的"3 帧"只有 ±50 ms，与 30 fps 的结果不可比。
- **不确定的击球**（标注者标了"不确定"）：主结果中把它们当作忽略区，在这些位置的预测和漏检都不计分；另外再报告两种敏感性结果，即把它们全当真击球、全当非击球各算一次。

### 3.3 每次评测必须输出的内容（JSON 格式，Markdown 报告同步）
```
model, tol_ms, n_videos, n_rallies, n_hits,
tp, fp, fn, precision, recall, f1,
recall_ci_wilson, f1_ci_iid (Wilson 间接),
f1_ci_rally (回合聚类 BCa), f1_ci_video (视频数 >= 6 时才算),
per_condition: {camera/singles/doubles/device: 上面同样的字段}
```
规则：**只要报告 F1，就必须同时报告 n_hits 和 n_videos。** 视频数少于 6 时，在报告里写明"区间仅反映这几段视频内部的不确定性"。

### 3.4 两个版本的比较（A 为旧版，B 为新版，在同一份标签上）
1. 对 A 和 B 都按 3.2 节匹配，按回合汇总成计数行 `[tpA, fpA, fnA, tpB, fpB, fnB]`。误报归入它所在的回合；落在回合之间的误报，按视频归入一个"回合间"簇。
2. 按视频数决定用哪种检验：

| 视频数 V | 主检验 | 能回答的问题 |
|---|---|---|
| 1 到 5 | 回合级符号翻转（`sign_flip_test(rows_by_rally)`）加上回合聚类 BCa 区间；McNemar 只作参考 | 在这几段视频上 B 是否更好。**不能推广到其他视频** |
| ≥6 | 视频级符号翻转（`sign_flip_test(rows_by_video)`，V≤16 时精确枚举）加上视频级配对 t 检验 | 在同类业余视频上 B 是否更好 |
| ≥10 | 再加按条件分组的点估计；对 B 在某个条件下变差的情况，做非劣效检查 | 有没有哪个条件被拖累 |

3. 采纳规则：
   - 只有视频级 p<0.05，**而且**没有任何一个条件下 B 比 A 差 3 个点以上，才算"显著更好"。
   - 回合级 p<0.05 但视频数少于 6 时，只能写成"在这几段视频上更好"，要合并时说明理由。
   - 其余情况一律写成"无法区分"，**不能写成"B 更好"**。
4. 为什么不用逐事件的 McNemar 或 bootstrap 作主检验：在第 5 节的模拟中，如果视频之间的真实改进量有差异（τ=0.06），原假设成立时逐事件 McNemar 的拒绝率是 0.14 到 0.15（名义值 0.05），回合级检验是 0.09 到 0.12，视频级检验是 0.03 到 0.07。只有视频级检验守住了名义水平。

### 3.5 标签质量审计（在"Claude 预标，sam 改错"的流程里）
- **锚定偏差**：sam 是在 Claude 预标的基础上改错，预标漏掉的击球比较容易一起被漏掉。和预标器相似的模型因此会被高估。
- **盲复核（每个测试视频抽 1 个回合）**：把 A、B 两个模型和预标的候选时刻合并，再加入与候选数等量的随机帧，打乱顺序后只给 sam 看截图（每个时刻前后各 3 帧），不显示来源。sam 只标"击球 / 不是 / 不确定"。另外请 sam 数一下这个回合一共有几拍，用来检查漏标。
  - 把盲复核结果和改错版标签比较，算出 PSA。
  - **如果 PSA < 0.95，小于 (1 − PSA) 的模型差异不能解读。**
- **植入错误（金丝雀）**：每个视频在预标里随机植入 4 到 6 处已知错误，比如删掉 2 个真击球、加 2 个假击球、把 1 到 2 个击球时间平移 6 帧以上。
  - 按 sam 捕获金丝雀的比例 c 估计残余错误率：残余错误 ≈ 预标错误数 × (1 − c)，对 c 求 Wilson 区间。
  - 事先只告诉 sam"会有抽查"，不告诉具体位置。
- **置信学习排序**：每轮训练后用 `cleanlab>=2.8` 对候选点排序，把排名最高的 10 到 20 个点交给 sam 复核。修正以后，**旧模型和新模型都要在修正后的标签上重新评测**，不能只重评其中一个。
- **属性一致性**：已匹配击球的击球方、拍型，用 `cohens_kappa`（两个标注者）或自写的 α（多人或有缺失值）。

### 3.6 样本量规划（第 5 节详算）
- 召回率差 5 个点：需要 470 到 940 个配对击球（ψ=0.15 到 0.30），再乘以回合设计效应 1.25 到 2.0。
- F1 差 5 个点：需要 10 到 16 个视频片段，每段约 60 拍，合计 600 到 960 拍。
- F1 差 10 个点：需要 5 到 6 个片段，合计 300 到 360 拍，且至少 6 个视频。
- 只提升召回、精确率不变时，F1 的提升约为召回提升的一半（P=R=0.8 时 ∂F1/∂R = 2P²/(P+R)² = 0.5）。所以要让 F1 提升 5 个点，单靠召回需要提升约 10 个点。

---

## 4. 实例：47/58 对 34/58 是真实差异吗？（`worked_example.py`）

### 4.1 各自的 Wilson 95% 区间（假设击球独立）
| | 召回 | Wilson 95% |
|---|---|---|
| 规则 | 47/58 = 0.810 | [0.691, 0.891] |
| 学习 | 34/58 = 0.586 | [0.458, 0.704] |

两个区间有轻微重叠（0.691 到 0.704）。区间重叠**不等于**差异不显著；同一份标签上的比较应该用配对检验。

### 4.2 配对 McNemar（边际数已知，配对表未知）
"两者都找到"记为 k，k 只能取 23 到 34。b 是只有规则找到的个数，c 是只有学习找到的个数。

| k（都找到） | b | c | 都没找到 | 精确 p | mid-p | 召回差 Wald 95% |
|---|---|---|---|---|---|---|
| 23（不一致最多） | 24 | 11 | 0 | 0.041 | 0.029 | [0.033, 0.416] |
| 28 | 19 | 6 | 5 | 0.015 | 0.0094 | [0.065, 0.383] |
| 34（不一致最少） | 13 | 0 | 11 | 0.00024 | 0.00012 | [0.117, 0.331] |

statsmodels 的 `mcnemar(exact=True)` 结果与上表一致。**结论：如果击球相互独立，在 DJI_0009 上规则版的召回确实更高，召回差为 22.4 个点，95% 区间最差约为 [3, 42] 个点。**

### 4.3 考虑回合聚类后（假设 10 个回合，大小为 3、4、4、5、5、6、6、7、8、10）
| 情形 | 召回差的回合符号翻转 p | F1 差的回合符号翻转 p | 召回差的回合 BCa 95% | F1 差的回合 BCa 95% |
|---|---|---|---|---|
| k=34，不一致击球分散 | 中位数 0.016（最大 0.031） | 0.049（最大 0.156） | [0.125, 0.324] | [−0.002, 0.189] |
| k=23，分散 | 0.086（最大 0.25） | 0.19 | [0.020, 0.411] | [−0.069, 0.266] |
| k=34，规则多找的集中在 2 个回合 | 0.50 | 0.69 | [0.000, 0.632] | [−0.057, 0.500] |
| k=23，集中在 3 个回合 | 0.43 | 0.55 | [−0.185, 0.638] | [−0.184, 0.475] |

（F1 用的是假设误报数：规则 13 个，学习 7 个。由此得到规则 F1 = 0.797，Wilson 间接区间 [0.706, 0.864]；学习 F1 = 0.687，区间 [0.575, 0.780]。实际误报数请用 `learn_hits.py eval` 的结果替换。）

**解读：**
- 回答"差异是不是真的"，关键看**多找到的击球是否集中在少数回合**。如果是，例如集中在远端球员被遮挡的那几个回合，这其实是一个具体的失败模式，应该去修，而不是当作平均差异来看待。
- 拿到真实的回合编号以后，直接跑 `sign_flip_test(rows_by_rally, 'recall')` 就能得到答案。
- 不论结果如何，这只回答了"在 DJI_0009 上"的问题，而且规则参数是在这段视频上调出来的，比较对规则版有利。

### 4.4 单视频的功效
按第 5 节的模拟（60 拍，ψ=0.2）：在一段视频上，检测 5 个点 F1 差异的功效只有 0.11 到 0.18，检测 10 个点也只有 0.30 到 0.51。**单视频下，"没有显著差异"几乎不提供信息；看到差异，也可能是这段视频特有的。**

---

## 5. 要标多少？（`power_sim.py`、`ttest_plan.py`）

模拟假设：每段 60 拍，回合大小为 1+Poisson(5)，A 的 P=R=0.80，B 的 P 和 R 各加 δ（所以 ΔF1≈δ），不一致率 ψ=0.20，回合内方向效应标准差 σ_r=0.10，视频间真实改进量的标准差为 τ。每格 400 次模拟。

### 5.1 Connor 公式：召回差 δ，配对击球数（α=0.05，功效 80%）
| | ψ=0.10 | ψ=0.15 | ψ=0.20 | ψ=0.30 |
|---|---|---|---|---|
| δ=0.05 | 312 | 469 | 626 | 940 |
| δ=0.10 | 77 | 116 | 155 | 234 |

DJI_0009 上观察到的 ψ 至少是 13/58 = 0.22。回合聚类还要再乘以设计效应 1+(m−1)·ICC，m≈6 时为 1.25 到 2.0。

### 5.2 模拟：ΔF1 的功效（视频级配对 t 检验 / 视频级符号翻转）
| ΔF1 | τ | V=4（240 拍） | V=6（360） | V=8（480） | V=12（720） | V=16（960） |
|---|---|---|---|---|---|---|
| 0.05 | 0 | 0.29 / 0.00 | 0.54 / 0.37 | 0.76 / 0.73 | **0.92 / 0.93** | 0.98 / 0.99 |
| 0.05 | 0.03 | 0.32 / 0.00 | 0.55 / 0.36 | 0.69 / 0.67 | **0.88 / 0.88** | 0.96 / 0.97 |
| 0.05 | 0.06 | 0.22 / 0.00 | 0.41 / 0.27 | 0.56 / 0.58 | 0.72 / 0.77 | **0.87 / 0.91** |
| 0.10 | 0 | 0.81 / 0.00 | **0.98 / 0.91** | 1.00 / 1.00 | | |
| 0.10 | 0.06 | 0.63 / 0.00 | **0.90 / 0.76** | 0.97 / 0.97 | | |

V≤5 时，视频级符号翻转的最小 p 值是 2/2^V，不可能低于 0.05，所以功效为 0。

原假设下的第一类错误率（τ=0.06，名义值 0.05）：逐事件 McNemar 为 0.14 到 0.15，回合级翻转为 0.09 到 0.12，视频级 t 检验为 0.04 到 0.07，视频级翻转为 0.03 到 0.06。

### 5.3 statsmodels 的 `TTestPower`：每个视频的片段长短怎么取
| 每视频拍数 H | τ=0 | τ=0.03 | τ=0.06 |
|---|---|---|---|
| 60 | 9 个视频（540 拍） | 10（600） | 12（720） |
| 120 | 6（720） | 7（840） | 9（1080） |
| 240 | 4（960） | 5（1200） | 7（1680） |

上表是检测 ΔF1=0.05、功效 80% 所需的视频数。**结论：sam 的标注时间应该分散到更多视频上，每段约 60 拍，也就是 1 到 2 个回合块。** 对 ΔF1=0.10，H=60 时需要 4 到 5 个视频，但视频级置换检验要求至少 6 个。

### 5.4 给训练线程的路线
1. 现在：DJI_0009 移入 dev。从已有的业余视频里，每个视频抽 60 拍左右，凑 **6 个片段，约 360 拍**，作为第一版 test。这已经足够检测 10 个点的差异，也能估计 ψ、σ_r、τ。
2. 用实测参数重跑 `power_sim.py`，再决定是否扩充到 **12 到 16 个片段、约 720 到 960 拍**。达到这个规模，才能比较 5 个点的改进。
3. 在此之前，5 个点以内的改动只看 dev 上的方向一致性，例如在 6 个片段中有几个变好，不能宣称"提升了"。

---

## 6. 对仓库的具体改动建议（按优先级）
1. `evaluation/metrics.py`：
   - 用 `linear_sum_assignment` 实现最优匹配，替换 `_greedy_match`。
   - `HIT_TOL_FRAMES` 改成 `HIT_TOL_MS=100`，另加 tight 容差列表 `[33, 67, 100]` 和 loose 容差 `200`。
   - `EventStats` 记录 `rows`（每个回合一行），并在输出里加入 `f1_ci_iid`。
2. 新文件 `evaluation/stats.py`：内容取自 `smalleval_lib.py`，只依赖 numpy 和 scipy，许可证没有问题。
3. `scripts/learn_hits.py`：
   - `score()` 按视频、按回合返回计数行。
   - `cmd_eval` 比较两个变体时，按 3.4 节的表选择检验并打印结果。
   - `oof_probs` 加一个 `--label-audit` 选项，调用 `cleanlab.filter.find_label_issues`，依赖写成 `cleanlab>=2.8.0`。
4. `scripts/compare_runs.py`：加 `--labels` 选项。有标签时，把"结果变了多少"升级为"哪个更准、p 值和区间是多少"。
5. 文档：把 `config.py` 注释里的 DJI_0009 数字标注为"dev"。`evaluation/README.md` 的门槛"击球 F1 ≥ 0.90"改成"测试集视频级 95% 区间下限 ≥ 0.85，且 V ≥ 6"，或另定一个类似的可检验门槛。
6. 与教练 LLM 衔接：把各条件（机位、单双打、设备）下的检测召回和精确率区间写入 `detector_reliability.json`。MatchStats 依赖击球数的指标（每回合拍数、拍型占比）据此设置 `confidence`。`grounding.py` 已经会把洞察的置信度限制在最弱证据的水平，所以检测器的不确定性能一路传到教练输出。

---

## 7. 许可证核查表（2026-11-29 读取 LICENSE 文件或 PyPI 元数据）
| 项目 | 许可证 | 依据 | 能否进入商业仓库 |
|---|---|---|---|
| scipy | BSD-3-Clause | LICENSE.txt | 可以 |
| statsmodels | BSD-3-Clause | LICENSE.txt | 可以 |
| cleanlab ≥2.8.0 | Apache-2.0 | master 分支 LICENSE；PyPI 2.8.0/2.9.0 | 可以（锁定版本） |
| cleanlab ≤2.7.1 | AGPL-3.0+ | PyPI 2.7.1 classifier | 避免 |
| krippendorff（fast-krippendorff） | GPL-3.0 | LICENSE.txt | 避免，用自写实现 |
| pygamma-agreement | MIT（默认求解器 GLPK 为 GPL） | LICENSE | 仅内部评测使用 |
| mir_eval | MIT | LICENSE.txt | 可以 |
| sed_eval | MIT | LICENSE.txt | 可以 |
| confidenceinterval（jacobgil） | MIT | LICENSE | 可以（但不适合事件检测） |
| NLP-power-analysis（Card） | Apache-2.0 | LICENSE | 可以 |
| SoccerNet/sn-spotting | MIT（仅代码） | LICENSE | 代码可以；数据条款未核实 |
| jhong93/spot（E2E-Spot） | BSD-3-Clause | LICENSE | 可以 |
| wywyWang/CoachAI-Projects（ShuttleSet） | MIT | LICENSE | 代码可以；视频归 BWF/YouTube |
| F3Set/F3Set | 无 LICENSE，保留所有权利 | 404 | 只参考方法 |
| rtmdrr/testSignificanceNLP（Dror et al.） | 无 LICENSE，保留所有权利 | 404 | 只参考方法 |

## 8. 局限与未核实
- DJI_0009 的真实回合划分、误报数，以及两个系统的逐拍配对结果都没有拿到。4.2 节用穷举所有可能的配对表来处理；4.3 节的回合大小和误报数是假设值，替换成真实数据后结论可能变化。
- 第 5 节的结果取决于假设的 ψ、σ_r、τ 和每段 60 拍。拿到 6 个以上片段后，应该用实测参数重算。
- 视频数很少时，聚类 bootstrap 的覆盖率偏低。这时以符号翻转检验为主。如果需要回归式调整（例如控制机位），可以参考 Cameron, Gelbach & Miller 2008（REStat 90(3):414–427，https://www.nber.org/papers/t0344 ）的 wild cluster bootstrap。本轮没有实现。
- Lam 等人的论文没有写明正式发表的期刊或会议。Card et al. 2020 的具体数字只核对了摘要。

## 来源
- https://arxiv.org/abs/2309.14621 （Wilson 直接法和间接法 F1 区间）
- https://arxiv.org/abs/2010.06595 ，https://github.com/dallascard/NLP-power-analysis
- https://scilit.com/publications/e6493caa68f47bb77f70f2054169ba3f （Connor 1987）
- https://arxiv.org/abs/2103.14749 ，https://github.com/cleanlab/cleanlab ，https://pypi.org/project/cleanlab/
- https://pmc.ncbi.nlm.nih.gov/articles/PMC1090460 （Hripcsak & Rothschild 2005）
- https://github.com/pln-fing-udelar/fast-krippendorff ，https://github.com/bootphon/pygamma-agreement
- https://github.com/mir-evaluation/mir_eval ，https://github.com/TUT-ARG/sed_eval
- https://arxiv.org/pdf/2309.06006 （SoccerNet 2023 挑战赛），https://github.com/SoccerNet/sn-spotting
- https://arxiv.org/abs/2207.10213 ，https://github.com/jhong93/spot （E2E-Spot）
- https://arxiv.org/abs/2504.08222 ，https://github.com/F3Set/F3Set （F3Set）
- https://github.com/wywyWang/CoachAI-Projects （ShuttleSet）
- https://www.nber.org/papers/t0344 （Cameron, Gelbach & Miller 2008）
- https://github.com/scipy/scipy ，https://github.com/statsmodels/statsmodels
