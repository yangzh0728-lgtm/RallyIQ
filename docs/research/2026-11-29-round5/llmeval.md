# LLM 教练报告的核查与离线评测（2023–2026 文献 → RallyIQ 落地方案）

> **核查更正（2026-11-29，已逐条读 LICENSE 和原文，并在代码上复现）**
> - 第 1 节 12 个探针用例在仓库代码上复现（`sims/probe_grounding.py`），结果一致。另外核查时又确认了两个真 bug：`grounding.py:65` 的“分数写成百分比”分支对计数 1 也生效，引用了含计数 1 的分布时，94–106 之间的任何数字都能通过（“100% 的回合都在 3 拍以内”实际 45%，没被拦）；`grounding.py:32` 的 `_LABEL_TOKENS` 会把右括号前、比较号后的数字剥掉不查（“胜率 30%（n=99），需要加强”没被拦）。
> - Aberdeen：0.691/0.756 是最好的**全自动**系统（Kasner 等），按错误计；人机混合系统可到 0.841/0.879。Input Matters 用 7 类（WORD 拆成客观/主观）；96.4% 和 30.7% 来自双标子集，Word-subjective 只有 13 条，整体一致性 80.3%。
> - TabVer：“比 Binder 高 10.5”是对比去掉分解的弱版本；对完整 Binder 是 +8.7。+3.4 是对微调的 MistralOrca-7B。
> - STAT-TO-TEXT 的正式标题是 “From Tables to Quantified Statements: Evaluating LLM Inference Generation through Executable Verification”；论文只列了 4 类失败，没有说“most 当 all”最常见。Llama-8B 上检查器与人工的一致性只有 79.67%。
> - HealthBench：按样本分数可以为负，只对均值裁剪到 [0,1]；worst-at-k 只在论文里定义，代码没实现；长度惩罚默认关闭。
> - Panickssery 的 73.5% 自我识别率无法从其表格直接复现（成对平均约 0.71），线性相关是微调后测的。
> - Peters & Chin-Yee 的 26–73% 只覆盖 10 个模型中的 3 个。Yu 等的代码和数据是 GPL-3.0，只用四分类方案。

> 范围：基于结构化统计（MatchStats）生成的教练/分析报告，如何在 `rallyiq/report/coach/grounding.py` 里做逐条核查，以及如何搭一个离线评测 harness。已排除：BADGE、MADR、TennisExpert、TennisTV、DoublesEval/TacticCheck、SPORTU、SportR、DeepSport、TennisVAR、CourtSI。
> 日期：2026-11-29。许可证都读过 LICENSE 文件或模型卡/条款页；没有 LICENSE 的按“保留所有权利”处理。论文里的数字都标了出处，未能核实的会写明。
> 脚本：`sims/`（`probe_grounding.py`、`grounding_v2_proto.py`、`sizing.py`、`coach_icc.py`）。

---

## 0. 结论速览

1. **现有 grounding.py 的数字检查漏检很多。** 我用 12 条构造的句子（10 条有错、2 条正确）调用了现有的 `unverified_numbers`，结果 10 条错句全部放过，还把 1 条正确的派生差值误报为不符（见 §1）。原因是它把所有允许的数字混成一个池子比对，不管数字属于哪个球员、什么单位、以什么为分母。模拟显示：证据是 3 个指标加 1 个 8 类分布（约 24 个允许数字）时，**模型随便编一个 4–100 之间的错误整数，有 46% 的概率能通过**。
2. **最值得做的改动**（TabVer 和 STAT-TO-TEXT 的思路）：让 LLM 在输出里**声明每个数字来自哪个指标的哪个字段、经过什么运算**（差值、倍数、占比），再由确定性代码执行和比对。LLM 不再判断对错，只负责说明数字的来源。在此基础上补 4 类检查：中文数词、量词、比较方向、分母口径。
3. 非数字的问题用词典规则加降级处理：**因果措辞**（统计数据只能说明相关）、**技术动作臆测**（没有姿态指标时谈手肘、重心等）、**低置信度证据没加保留措辞**。依据是 LLM 摘要过度泛化的比例偏高（OR 4.85），以及 LLM 从相关推断因果的表现接近随机。
4. **离线 harness 分三层**：
   - 第 0 层：确定性检查加变异测试，不需要人工标注，每次 PR 都跑。
   - 第 1 层：原子断言级的 LLM 判官，判官与生成模型必须是不同家族；sam 修正约 300 条断言作为金标准。
   - 第 2 层：2 名教练 × 30 份报告的量表评审，只作方向性参考，不用来卡发布。
   样本量都算过（§4.6）：40 组 stats × 约 10 条断言，断言级错误率的 95% 置信区间约 ±4.5%。判官与人工的 κ 要做到 ±0.1，大约需要 300 条人工金标准断言。

### Top 7（按对 RallyIQ 的可落地价值排序）

| # | 条目 | 许可证 | 一句话用途 |
|---|---|---|---|
| 1 | Aberdeen 体育 data-to-text 准确性标注协议（Thomson 等 2023 CSL + Accuracy Shared Task + Sundararajan 等 INLG 2025 NBA） | 协议与数据仓库 CC0-1.0；NBA 2025 仓库无 LICENSE | 直接作为 harness 的错误类别体系（NUMBER/NAME/WORD/CONTEXT/NOT_CHECKABLE） |
| 2 | TabVer（TACL 2024） | 仓库无 LICENSE（保留所有权利），只借鉴思路 | 用一组固定算子（COUNT/SUM/DIFF/COMP…）核查派生数字和比较 |
| 3 | STAT-TO-TEXT：表格 → 量化陈述，用可执行检查器核查（arXiv 2609.23966，2026-09） | 论文称代码已在 GitHub 公开，但未给链接 → 许可证未知 | 量词（大多数/过半/至少一半）的核查方法和常见错误 |
| 4 | HealthBench（OpenAI simple-evals） | MIT | 逐条 rubric（±分）、判官模板、worst-at-k、长度惩罚，可直接改成教练 rubric |
| 5 | FActScore（EMNLP 2023）/ VeriScore | MIT / Apache-2.0 | 原子断言精确率指标，以及人工标注成本参考（约 $4/篇） |
| 6 | LLM 判官偏差：MT-Bench（Zheng 2023）、自我偏好（Panickssery 2024）、CALM（ICLR 2025）、位置偏差系统研究（AACL 2025） | FastChat Apache-2.0；其余论文未见代码许可 | 判官配置规则：换家族、交换顺序、参考答案引导、控制长度 |
| 7 | 因果过度表述：Yu 等因果语言四分类、Peters & Chin-Yee 2025、Corr2Cause | Yu：GPL-3.0（只借鉴标注方案）；Corr2Cause：MIT | 因果措辞检测，检出后降级或改写 |

---

## 1. 现状诊断：现有 grounding.py 会漏掉哪些错误

`grounding.py` 现在做三件事：删掉不存在的 evidence key；把 confidence 封顶为所引证据中最弱的一级；把文本里的阿拉伯数字和所引证据的允许数字池比对（容差 `max(0.6, 6%)`，≤3 的整数一律跳过）。

`probe_grounding.py` 直接调用现有的 `unverified_numbers`，结果如下：

| 用例 | 文本 | 现有结果 | 应该 |
|---|---|---|---|
| A 中文数词 | “P1 回合胜率接近七成”（实际 30%） | 通过 | 报错 |
| B 归属互换 | “P2 网前失误 12 次，P1 只有 5 次”（实际 P1=12，P2=5） | 通过 | 报错 |
| C 比较方向 | “P2 网前失误比 P1 多” | 通过 | 报错 |
| D 派生差值 | “P1 比 P2 多 7 次”（12−5=7，正确） | **误报 7** | 通过 |
| E 单位 | “每回合跑动 12 米”（实际 12 km/h） | 通过 | 报错 |
| F 分母 | “在 40% 的回合里用杀球”（40% 是占击球的比例） | 通过 | 报错 |
| G 小数字 | “短回合只打了 2 个”（实际 n=8） | 通过（≤3 被跳过） | 报错 |
| H 量词 | “赢下了大多数回合”（30%） | 通过 | 报错 |
| I 因果 | “因为网前失误多，所以输掉比赛” | 通过 | 警告 |
| J 技术臆测 | “杀球时手肘太低、重心靠后”（无姿态数据） | 通过 | 报错 |
| K 正确 | “回合胜率 30%（20 个回合）” | 通过 | 通过 |
| L 碰巧匹配 | “杀球 15 次”（实际 14；15 恰好与“挑球占 14.3%”匹配上） | 通过 | 报错 |

**碰巧匹配率**（`sizing.py`，调用真实的 `_matches`）：

| 证据规模 | 允许数字个数 | 随机错误整数（4–100）被放过的概率 |
|---|---|---|
| 1 个指标 | 2 | 0.07 |
| 2 个指标 + 4 类分布 | 14 | 0.37 |
| 3 个指标 + 8 类分布 | 24 | **0.46** |
| 4 个指标 + 12 类分布 | 34 | 0.53 |

结论：现有检查只能拦住“明显离谱的数字”。一旦引用了分布（击球类型、区域），检查基本失效。需要把每个数字绑定到具体的球员、单位和分母，而不是去扩大容差池。

我写了一个约 150 行的原型 `grounding_v2_proto.py`：数字只与同一球员、同一单位类、同一分母的证据比对，并加入中文数词、量词、比较方向与差值、因果词、技术词这几项检查。在同样 12 个用例上，它**检出 10/10 条错句，0/2 误报**。注意：这些用例是我自己构造的，原型也是对着它们写的，所以这个结果只说明思路可行，不代表真实表现。真实检出率要用 §4 的变异测试和人工金标准来测。

---

## 2. 文献与资源（重点条目）

### 2.1 Aberdeen 体育 data-to-text 准确性标注协议（Top 1）

- **Thomson, Reiter, Sundararajan, “Evaluating factual accuracy in complex data-to-text”**，Computer Speech & Language，2023-05。链接：<https://abdn.elsevierpure.com/en/publications/evaluating-factual-accuracy-in-complex-data-to-text>（作者接受稿 PDF：<https://abdn.elsevierpure.com/files/225283176/Thomson_etal_CSL_Evaluating_factual_accuracy_AAM.pdf>）；共享任务结果：<https://aclweb.org/anthology/2021.inlg-1.23.pdf>；数据与协议：<https://github.com/ehudreiter/accuracySharedTask>。
  - **许可证**：仓库 LICENSE 为 **CC0-1.0**（已读）。
  - **方法**：标注员在 NBA 比赛摘要里标出不重叠的错误片段，并归入 6 类：NAME、NUMBER、WORD、CONTEXT、NOT_CHECKABLE、OTHER，同时给出更正。
  - **数字**：
    - 共享任务用了 90 篇文本（3 个系统各 30 篇）。每篇平均错误数：Wiseman 2017 为 24.33，Puduppully 2019 为 18.80，Rebuffel 2020 为 16.83；人写的文本也有 4.83 处（去掉 NOT_CHECKABLE 等后为 1.58 处）。
    - 标注成本约为“300 词的文本、3 名标注员共 US$30”。
    - 一致性：84% 的错误类别完全一致；单个标注员的召回率 >0.81，两人合并 >0.95。
    - 最好的混合式自动系统：错误召回 0.841、精确率 0.879。最好的全自动系统：召回 0.691、精确率 0.756，而且完全没有检出 CONTEXT、NOT_CHECKABLE、OTHER 三类。
    - 传统的 RG 指标对 NAME/NUMBER 错误的召回不到 40%。
- **Sundararajan, Sripada, Reiter, “Input Matters: Evaluating Input Structure’s Impact on LLM Summaries of Sports Play-by-Play”**，INLG 2025。链接：<https://arxiv.org/abs/2510.21034>，仓库 <https://github.com/BarkaviSJ/nba-input-matters>。
  - **许可证**：仓库**没有 LICENSE 文件**（返回 404），数据放在 Google Drive → 按保留所有权利处理。论文本身是 CC BY 4.0。
  - **方法**：在原协议基础上把 WORD 拆成 Word-objective 和 Word-subjective，共 7 类。
  - **数字**：
    - 30 场 NBA 比赛 × 2 个模型（Llama-3.1-70B、Qwen2.5-72B）× 3 种输入格式，共 180 篇摘要，标出 3,312 处错误。
    - 与非结构化输入相比，JSON 输入使错误率降低 69%（Llama）和 65%（Qwen），按行结构化的输入降低 54% 和 51%。
    - 每 100 词的 Number 错误：Llama 1.82，Qwen 0.93。
    - 标注一致性：Number 类 96.4% 最高，Word-subjective 类只有 30.7%。
- **怎么接入 RallyIQ**：
  - 把这套类别直接作为 harness 的错误标签，并结合羽毛球场景扩展（见 §4.3）。
  - 一致性数据说明，**数字类错误适合交给机器和单人金标准**，而主观措辞（Word-subjective）上人与人之间都难以一致，不应拿来卡发布。
  - RallyIQ 已经把 JSON 喂给 LLM，这与该研究中误差最低的那种输入格式一致，应该保持。

### 2.2 TabVer：用算子做表格事实核查（Top 2）

- **Aly & Vlachos, “TabVer: Tabular Fact Verification with Natural Logic”**，TACL 2024。链接：<https://aclanthology.org/2024.tacl-1.89>，<https://arxiv.org/abs/2411.01093>，代码 <https://github.com/Raldir/TabVer>。
- **许可证**：仓库**没有 LICENSE**（GitHub 未识别出许可证，LICENSE/LICENSE.md 均 404）→ 保留所有权利。**只借鉴思路，不要复制代码。**
- **方法**：LLM 把一句断言拆成若干针对关键片段的问题，每个问题用一个算术表达式在表格上执行求值，算子有 COUNT、SUM、DIFF、AVERAGE、MIN、MAX、COMP、SUPER、COPY，可以组合。结果再映射为自然逻辑算子，由有限状态自动机给出确定的结论。数词按“上界/下界”两种读法处理，“大约”这类模糊说法有专门的投影规则。
- **数字**：在 FEVEROUS 上只用 64 条训练样本（few-shot）就达到 71.4 准确率，比最强的神经蕴含基线高 3.4 分，比 Binder 高 10.5 分；在 TabFact 上不经额外训练迁移，领先 0.5 分。
- **怎么接入 RallyIQ**：
  - 在 `OUTPUT_SCHEMA` 里给每条 insight 加一个 `numbers` 数组，把每个数字声明为 `{key, field, op}`。`op` 只能从白名单里选：`value`、`n`、`count:<类>`、`share:<类>`、`diff(key_a,key_b)`、`ratio(...)`、`rate×n`。
  - `grounding.py` 负责执行并比对。这样能解决“派生数字被误报”（用例 D）和“比较方向”（用例 C）两个问题。

### 2.3 STAT-TO-TEXT：量化陈述的可执行核查（Top 3）

- **Eida, Anand, Singh, Maskharashvili, “From Tables to Quantified Statements: Evaluating LLM Inference Generation through Executable Verification”**，arXiv 2609.23966（2026-09-21）。链接：<https://arxiv.org/abs/2609.23966>。
- **许可证**：论文称“完整代码与结果已在 GitHub 公开”，但我读到的正文里没有链接，GitHub 搜索也没找到 → **许可证未知**，只借鉴思路。
- **方法**：LLM 从统计表格生成带量词的陈述（all/some/no/most/at least half/more than two-thirds/exactly three）。每条陈述再由 LLM 转成一个 pandas 检查函数，对着表格执行，得出真或假。
- **数字**：
  - 数据规模：100 张合成表格，每张 20 条陈述；人工核查了每个模型 600 条。
  - 陈述的准确率：Llama-3.1-8B 0.487，70B 0.713，GPT-OSS-20B 0.873，GPT-OSS-120B 0.938。
  - 检查器与人工一致率总体 91.2%。211 处不一致中，172 处是检查器把人工判为真的陈述判成了假（假阴性）。
  - 典型错误：把 “most” 当成 “all” 来检查、结论与自己的解释相矛盾、析取式（“X 或 Y”）处理错误。
- **怎么接入 RallyIQ**：
  - 中文报告里“大多数回合”“过半”“很少”之类的说法很常见，可以按 §3 的 C4 建一张**量词到占比区间的表**，在代码里确定性地核对，不必让 LLM 写检查函数。
  - 该研究的错误分布也提醒我们：**检查器自身的假阴性**（误报）是主要问题，必须测检查器的误报率（§4.2）。

### 2.4 HealthBench（Top 4）

- **Arora 等, “HealthBench: Evaluating Large Language Models Towards Improved Human Health”**，2025-05。链接：<https://arxiv.org/abs/2505.08775>；实现在 <https://github.com/openai/simple-evals>（`healthbench_eval.py`）。
- **许可证**：simple-evals 的 LICENSE 是 **MIT**（已读），README 也把 HealthBench 列在 MIT 下。另外，README 的贡献条款写明数据需遵守 OpenAI 使用政策。该仓库 2025-07 起不再更新，但继续托管 HealthBench 的参考实现。
- **方法**：
  - 每条对话配一组**针对该对话写的 rubric 条目**。每个条目是一句客观陈述，分值在 −10 到 +10 之间（不为 0），负分条目表示“出现了某种不良行为”。
  - 判官对每个条目只判断“是否满足”，输出 `criteria_met: true/false` 和解释。
  - 得分 = 已满足条目的分值之和 ÷ 正分条目的总分，最后截断到 [0,1]。
  - **worst-at-k**：每题生成 N 次，计算任意 k 次中最低分的期望。
  - 代码里还有**长度惩罚**：`score − penalty × (len − center)/500`（`calculate_length_adjusted_score`）。
- **数字**：5,000 段对话；48,562 条唯一 rubric 条目；262 名医生，来自 60 个国家。判官元评测基于 34 条共识条目，共 60,896+ 个元样本，用 macro-F1 衡量。论文说判官与医生的一致度“接近医生之间的一致度”（具体 F1 数值在我读到的片段里没有，未核实）。代码（`simple_evals.py`）里默认判官是 `gpt-4.1-2025-04-14`，加参数可改用 `gpt-5.4-2026-03-05`（low reasoning，专业模式）。
- **怎么接入 RallyIQ**：
  - 让教练给 10–15 组 stats 各写 3–6 条**本场专属**的 rubric，例如“+5：指出 P1 反手区被压制且引用了 `P1.zone.backhand_pct`”“−8：建议加练杀球，但数据显示杀球已占 40% 且失误多”。
  - 判官 prompt 直接改写 `GRADER_TEMPLATE`。
  - temperature > 0 时，用 worst-of-3 报告**最差情况**。
  - 用长度惩罚抵消判官的长度偏好。

### 2.5 FActScore / VeriScore（Top 5）

- **Min 等, “FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation”**，EMNLP 2023。链接：<https://arxiv.org/abs/2305.14251>，代码 <https://github.com/shmsw25/FActScore>，**MIT**（已读 LICENSE）。
  - **方法**：把长文本拆成原子事实，逐条判断是否被知识源支持，FActScore = 被支持的比例。不相关的事实单独标记后去掉。
  - **数字**：人工评测的 FActScore 为 InstructGPT 42.5%、ChatGPT 58.3%、PerplexityAI 71.5%。标注员之间一致率 96%、90%、88%。人工成本约 $4/篇。最佳自动估计器（检索后由 LM 判断，再加 NP）的误差率是 1.4 和 0.4 个百分点。原子事实先由 InstructGPT 拆分，再由人修改。
- **VeriScore**（Song 等 2024）：只对“可验证”的断言打分。代码 <https://github.com/Yixiao-Song/VeriScore>，**Apache-2.0**（已读 LICENSE）。我没有核读论文里的数字。
- **怎么接入 RallyIQ**：
  - 把指标定义为 **“断言精确率” = 被支持的断言 ÷ 可核查的断言**，“不可核查”的单独计数，对应 NOT_CHECKABLE。
  - 拆分断言按 FActScore 的做法：先让 LLM 预拆，sam 只修改拆错的地方，这与“Claude 预标注、sam 改错”的现有流程一致。
  - 区别在于：RallyIQ 的知识源是同一份 stats JSON，不需要检索。“支持与否”大部分可以由第 0 层确定性代码给出参考答案，LLM 判官只处理剩下的语义类断言。

### 2.6 LLM 判官的已知偏差（Top 6）

- **Zheng 等, “Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena”**，NeurIPS 2023 D&B。链接：<https://arxiv.org/abs/2306.05685>；代码 FastChat <https://github.com/lm-sys/FastChat>，**Apache-2.0**（已读）。
  - **位置偏差**（成对比较中交换顺序后结论不变的比例）：GPT-4 65.0%、GPT-3.5 46.2%、Claude-v1 23.8%。加 few-shot 示例后，GPT-4 升到 77.5%，Claude-v1 升到 63.7%。
  - **长度偏差**（“重复列表”攻击的失败率）：Claude-v1 和 GPT-3.5 都是 91.3%，GPT-4 8.7%。
  - **自我偏好**：GPT-4 给自己的胜率比人类给的高约 10 个百分点，Claude-v1 高约 25 个百分点（作者认为样本有限，不能下定论）。
  - **数学批改失败率**：默认 70%，加思维链降到 30%，**给参考答案引导降到 15%**。
  - **与人的一致率**：GPT-4 与人 66%（含平局）/ 85%（不含平局），人与人 63–67% / 81–82%。
- **Panickssery, Bowman, Feng, “LLM Evaluators Recognize and Favor Their Own Generations”**，NeurIPS 2024 oral。链接：<https://arxiv.org/abs/2404.13076>。
  - GPT-4 在区分自己与另外两个 LLM 及人类的写作时，识别准确率 73.5%。
  - 自我识别能力与自我偏好呈线性相关：GPT-3.5 在 XSUM 上用 500 条样本微调后，Kendall τ 从 0.41 升到 0.74。
  - 交换顺序会让成对偏好翻转：GPT-4 25%、GPT-3.5 58%、Llama-2 89%。
- **Ye 等, “Justice or Prejudice? Quantifying Biases in LLM-as-a-Judge”（CALM）**，ICLR 2025。链接：<https://arxiv.org/abs/2410.02736>，项目页 <https://llm-judge-bias.github.io/>（代码许可证未核实）。
  - 列出 12 种偏差：位置、长度、compassion-fade、从众、干扰、谬误忽视、权威、情感、多样性、思维链、自我增强、refinement-aware。
  - 结论：Claude-3.5 总体最稳，但没有一个模型对所有偏差都稳健。
- **Shi 等, “Judging the Judges: A Systematic Study of Position Bias in LLM-as-a-Judge”**，AACL-IJCNLP 2025。链接：<https://arxiv.org/abs/2406.07791>。研究了 15 个判官、22 个任务、15 万+ 个评测实例。位置偏差主要由**两个候选的质量差距**驱动，受 prompt 长度影响很小，而且不是随机噪声。
- **怎么接入 RallyIQ**：
  1. 判官必须与生成模型**不同家族**。Claude 生成的报告用 gpt-oss 判（<https://github.com/openai/gpt-oss>，**Apache-2.0**，已读）；qwen2.5 生成的报告用 Claude 判。
  2. 断言级判断用**逐条打分**，不用成对比较，从而避开位置偏差。只有在比较两个 prompt 版本的整体有用性时才用成对比较，并且必须**交换顺序跑两次，两次一致才算赢**。
  3. 把第 0 层算出的真值作为**参考答案**放进判官 prompt（参考答案引导）。
  4. 报告级打分时记录字数并做长度惩罚。

### 2.7 因果和泛化过度表述（Top 7）

- **Yu, Li, Wang, “Detecting Causal Language Use in Science Findings”**，EMNLP 2019。代码与数据：<https://github.com/junwang4/causal-language-use-in-science>，**GPL-3.0**（已读）。GPL 是传染性许可证，**商用产品不要并入其代码或数据，只借鉴四分类方案**。
  - 四类：直接因果、条件因果、相关、无关系。
  - 数据：无关系 1,356 条、直接因果 494 条、条件因果 213 条、相关若干（README 截断）。
  - BioBERT 的 macro-F1 为 0.88。
- **Peters & Chin-Yee, “Generalization Bias in Large Language Model Summarization of Scientific Research”**，arXiv 2504.00025（2025）。
  - 研究了 10 个 LLM 的 4,900 篇摘要。DeepSeek、ChatGPT-4o、LLaMA-3.3-70B 在 26–73% 的情况下过度泛化。
  - 与人写的摘要相比，LLM 摘要出现宽泛泛化的可能性 OR = 4.85（95% CI 3.06–7.70）。
  - 即使在 prompt 里明确要求准确，大多数模型仍然会更泛化。
- **Jin 等, “Can Large Language Models Infer Causation from Correlation?”（Corr2Cause）**，ICLR 2024。链接：<https://arxiv.org/abs/2306.05836>，代码 <https://github.com/causalNLP/corr2cause>，**MIT**（已读）。数据 20 万+ 条，测了 17 个 LLM，表现“接近随机”。微调后在分布外扰动上仍然失效。
- **怎么接入 RallyIQ**：
  - MatchStats 全部是观测统计，只能支持“相关”或“同时出现”。“因为网前失误多所以输球”属于直接因果，应当降级。
  - prompt 写了规则，模型仍然会违反，这正是 Peters 的发现，所以**必须在生成之后再检查一遍**（§3 的 C8）。

### 2.8 其他有用条目（未进 Top 7）

| 条目 | 链接 | 许可证 | 数字 | 接入点 |
|---|---|---|---|---|
| MiniCheck / LLM-AggreFact（Tang 等，EMNLP 2024） | <https://arxiv.org/abs/2404.10774>，<https://github.com/Liyan06/MiniCheck> | 代码 **Apache-2.0**（已读）；MiniCheck-Flan-T5-Large 模型卡 **MIT**；**Bespoke-MiniCheck-7B 为 CC BY-NC 4.0**（模型卡原文：商用需联系 Bespoke Labs；基座为 internlm2_5-7b-chat） | LLM-AggreFact 平均 BAcc：Bespoke-7B 77.4、MiniCheck-FT5 75.3、GPT-4 74.7（来自 alphaxiv 排行榜页）；作者称成本约为 GPT-4 的 1/400 | 句级 NLI 兜底，用于非数字句（WORD/CONTEXT 类）。限制：FT5 只支持英文，用于中文要先翻译；7B 版不可商用。只建议在离线 harness 中用 |
| PH-LLM：睡眠和健身教练（Google，arXiv 2406.06474） | <https://arxiv.org/abs/2406.06474>，<https://research.google/pubs/a-personal-health-large-language-model-for-sleep-and-fitness-coaching/> | 数据声明为“同行评审发表后公开留出集”，我没找到发布页 → 视为不可用 | 857 个案例（睡眠 507、健身 350）；健身部分 7 名专家；15 个问题、1–5 分；AutoEval 用 38 个案例 LoRA 微调，一致性与专家间相当（具体数值未读到） | **教练人评协议的直接参照**：按“重要数据是否用到、解读是否正确、有无臆测或无依据假设、个性化、潜在伤害、可读性”打分 |
| SportsMetrics（Hu 等，ACL 2024） | <https://aclanthology.org/2024.acl-long.17> | 未找到代码；数据来自 ESPN → 不可复用 | 从逐球记录统计 NBA 得分，平均绝对误差 9.45（GPT-3.5-1106）到 25.17（GPT-4-1106），4k 上下文的模型约 70–94 | 证明 **LLM 不能自己汇总统计**。RallyIQ 的数字必须全部由 stats.py 算好，prompt 规则 2 正确，C2 用代码执行它 |
| T2R-bench（TeleAI 2025） | <https://arxiv.org/abs/2508.19813>，<https://github.com/Tele-AI/TeleTableBench> | 仓库无 LICENSE，HF 数据卡没有 license 字段 → 保留所有权利 | 457 张表、910 个问题；数字准确性（NAC）做法：数字句转成问题，3 个模型写代码作答后多数投票；6 名标注员 Fleiss κ 0.85；与人工评分 r = 0.908 | 中文报告数字核查的另一种范式，可作为 C2 的离线对照 |
| EvalGen “Who Validates the Validators?”（Shankar 等，UIST 2024） | <https://arxiv.org/abs/2404.12272> | 论文 | 提出“标准漂移”：评审标准要看过输出才能确定 | 教练评审先“试评 5 份 → 定稿 rubric → 再正式评”，判官 prompt 按人工标注挑选 |
| cn2an（中文数字转换） | <https://github.com/Ailln/cn2an> | **MIT**（已读） | 支持中文数字、百分比 | C3 中文数词解析；“七成”“三分之一”这类说法需另写正则 |

---

## 3. 建议加入 grounding.py 的检查（按优先级）

处置规则：**硬错误**（数字、归属、比较、分母）→ `grounded=False`，并允许一次“带错误清单的自我修订”，仍然失败就把数字替换成真值或删掉这一句。**软错误**（因果、量词、措辞、技术臆测）→ 加 warning，把 confidence 降到 low，UI 上显示“推测”。

| # | 检查 | 拦住什么错误 | 怎么做 | 依据 |
|---|---|---|---|---|
| C1 | **数字与指标强绑定** | 归属互换（B）、单位错（E）、碰巧匹配（L，现有检查有 46% 的概率放过） | 按“，。；”切分子句；取子句里第一个球员提及（P1–P4 或“你”）作为主语；根据数字后面的单位词（%/次/个/拍/回合/米/秒/km/h）确定单位类；只与同一球员、同一单位类的证据比对。计数类要求**整数精确相等**，百分比允许 ±1 个百分点（若写成整十，如“三成”，允许 ±5）。原型见 `grounding_v2_proto.py::check` | Thomson 的 NAME/NUMBER 类；Input Matters 中 Number 类一致性 96.4%，适合交给机器 |
| C2 | **结构化数字声明 + 执行器** | 派生数字被误报（D）；“推算新数字”难以区分 | 在 schema 里给每条 insight 加 `numbers:[{text:"7次", key:"P1.net.errors", field:"value", op:"diff", ref_key:"P2.net.errors"}]`，`op` 限白名单：value/n/count/share/diff/ratio/rate×n/sum。代码执行后比对；再做**覆盖检查**：正文里每个数字都必须对应一个声明，否则按 C1 退回 | TabVer 的 ArithExp；STAT-TO-TEXT 的可执行检查器；T2R 的 NAC |
| C3 | **中文数词和约数** | “七成”“一半”“三分之一”“百分之六十”“翻倍”“两倍”“十几次”完全绕过现有检查（A） | cn2an（MIT）加正则：`[一-九]成→×10%`，`X分之Y`，`一半/过半`，`N倍→ratio`，`十几→[11,19]`。解析后按 C1 绑定 | 用例 A |
| C4 | **量词与占比的阈值表** | “大多数回合”实际 30%（H） | 词表：绝大多数 ≥80%；大多数/大部分 ≥60%；过半/多数 >50%；一半左右 40–60%；少数 ≤30%；很少 ≤20%；几乎没有 ≤5%；全部/每次 =100%。只与同一球员、同一分母的 share/rate 比对 | STAT-TO-TEXT 的量词误用错误 |
| C5 | **比较方向和差值** | “P2 比 P1 多”方向反了（C）；“多 7 次”的差值算错 | 正则 `(P\d)…比(P\d)…(多/少/高/低/快/慢)(N)?`；在证据里找两人**同名指标**（key 去掉球员前缀后相同）；检查大小关系，有 N 时检查差值。也覆盖“领先/落后”“超过/不到”“是…的 N 倍” | TabVer 的 COMP/DIFF 算子 |
| C6 | **分母和口径一致** | 把“占击球的 40%”写成“40% 的回合”（F）；把“每回合”写成“全场” | **契约改动**：给 `Metric` 和 `Distribution` 加 `denominator: Literal["rally","shot","serve","game","minute",None]`（现在只能从 key/label 猜）。正文出现“的回合/回合里/占…击球/每拍/每局”时，必须与证据的分母一致 | Thomson 的 CONTEXT 类（数值对了但语境错了） |
| C7 | **不再一律跳过小数字** | “只打了 2 个短回合”（G）、“只赢 3 分” | 带单位的小整数照常核对；只跳过列表编号和标签（已有 `_LABEL_TOKENS`）。同时把派生计数加入事实集，例如 `wins = round(rate × n)`，避免“赢了 6 个”被误报 | 用例 G |
| C8 | **因果措辞分级** | 把相关写成因果（I） | 词表：因为/由于/导致/造成/所以/因此/使得/决定了/是…的原因/归因于。命中后看证据：MatchStats 只有观测统计 → 默认降级为“相关”，warning 写“统计只能说明同时出现”，confidence 封顶 low。也可以要求 LLM 改写成“丢分回合里网前失误占 X%”这类表述。**白名单**：kind=data_quality 的解释（如“因为样本少”）不报 | Yu 2019 四分类；Peters 2025 OR 4.85；Corr2Cause |
| C9 | **技术动作的能力门控** | 没有姿态数据却谈手肘、重心、握拍（J）；`shot_types_available=false` 时仍评价拍法（prompt 规则 4 现在没有在生成后检查） | 两张词表：身体/技术词（手肘、手腕、握拍、重心、膝、引拍、挥拍、发力、转体、肩、髋、击球点、拍面、蹬地）和击球类型词（来自 `SHOT_TYPE_LABELS`）。前者要求 evidence 里有 `pose.*` 类指标；后者要求 `stats.shot_types_available`。不满足 → `grounded=False`，标“无法从数据核实” | Thomson 的 NOT_CHECKABLE；Input Matters 中 Word-subjective 一致性只有 30.7%（主观判断最不可靠） |
| C10 | **不确定性措辞合规** | 引用 low 或 needs_review 的证据时没写“初步看/样本较少”和样本量（prompt 规则 3）；胜负指标没写回合数（规则 6） | 证据中最弱的为 low 或 needs_review → 正文必须出现保留词表中的一个，且出现该证据的 n；evidence key 含 `.win.` → 必须出现 n。不满足就加 warning | 让 prompt 规则在生成后被检查 |
| C11 | **球员字段一致** | `player_id=P1`，但正文和证据都是 P2 的 | 对比 `item.player_id`、evidence key 前缀、正文里第一个球员提及；双打时按队伍映射（A=P1+P3，B=P2+P4） | Thomson 的 NAME 类 |
| C12 | **可核查率**（报告级） | 整篇报告大部分句子无法核查（空话或臆测） | `checkable_ratio` = 至少有 1 个绑定断言的句子数 ÷ 总句数，写进 `CoachReport` 供 UI 和 harness 使用；低于 0.5 时提示 | FActScore 中“不相关”与“不支持”分开计 |
| C13 | （离线）**句级语义兜底** | WORD/CONTEXT 类错误，如“P1 主要在后场被动”而区域分布并不支持 | harness 里对非数字句子用不同家族的 LLM 判官判断（见 §4.3）；英文环境可用 MiniCheck-FT5（MIT）。**不进线上路径**：中文需要翻译，成本和延迟都不划算 | MiniCheck：混合系统也只覆盖部分 CONTEXT 错误 |

实现顺序：C1 → C7 → C3 → C4 → C5（都是纯正则和查表，不改契约）→ C9 → C10 → C8 → C11 → C6（改契约）→ C2（改 schema 和 prompt，要做一次 prompt 版本对比，§4.4）。

---

## 4. 离线评测 harness 设计

### 4.1 目录与数据格式

```
evaluation/coach/
  fixtures/stats/*.json          # MatchStats（真实 + 合成变体）
  fixtures/manifest.yaml         # 每份的来源、单双打、能力开关、陷阱类型
  generations/<provider>/<prompt_ver>/<stats_id>.<k>.json   # 原始 LLM 输出（缓存，保证可复现）
  gold/claims.jsonl              # 人工金标准断言
  gold/rubrics/<stats_id>.yaml   # 教练写的本场专属 rubric（HealthBench 风格）
  mutations.py                   # 变异算子
  run_checks.py                  # 第 0 层：grounding 检查 + 变异测试
  judge.py                       # 第 1 层：断言拆分 + LLM 判官
  pairwise.py                    # 第 2 层：prompt 版本 A/B（交换顺序跑两次）
  report.py                      # 汇总指标、置信区间、发布门槛
```

`gold/claims.jsonl` 每行一条断言：

```json
{"id":"s017.anthropic.v7.k0.i2.c3","stats_id":"s017","provider":"anthropic","prompt_ver":"v7","sample":0,
 "insight_idx":2,"span":"P2 网前失误 12 次","evidence":["P2.net.errors"],
 "label":"attribution","correction":"P2 网前失误 5 次","pre_label_by":"claude","pre_label":"attribution",
 "gold_by":"sam","blind":false,"checker_flags":["C1"],"judge_label":"attribution"}
```

标签集：`supported` / `number` / `attribution` / `comparison` / `unit_denominator` / `quantifier` / `causal_overreach` / `technique_unsupported` / `hedge_missing` / `not_checkable` / `irrelevant`。前 5 个是硬错误，后面的是软错误。

### 4.2 第 0 层：确定性检查 + 变异测试（每次 PR 都跑，不需要人工标注）

1. 对缓存的报告重跑 `ground_insights`，记录每类 warning 的数量。
2. **变异测试**：从人工确认“基本干净”的 30 份报告里取断言，自动注入错误，看检查器能不能抓到。

| 算子 | 做法 | 期望 |
|---|---|---|
| M1 数值扰动 | 正确数字改成 ±1、±2 或 ±(10–30%) | 报错 |
| M2 归属互换 | 子句里 P1↔P2（双打时 P1↔P3 等） | 报错 |
| M3 比较翻转 | 多↔少，高↔低，领先↔落后 | 报错 |
| M4a 中文数词（正确） | 30% → “三成” | **通过**（测误报） |
| M4b 中文数词（错误） | 30% → “七成” | 报错 |
| M5 量词注入 | 根据真实占比插入相反的量词 | 报错 |
| M6 分母或单位替换 | “击球”→“回合”，“次”→“米” | 报错 |
| M7 因果注入 | 两个相邻子句用“所以”连接 | 警告 |
| M8 技术臆测 | 追加一句“手肘太低” | 报错（无 pose 指标时） |
| M9 删除保留措辞 | 去掉“初步看/样本较少” | 警告（低置信度证据时） |
| M10 正确派生 | 插入正确的差值或倍数 | **通过**（测误报） |

- 指标：每个算子的**检出率**；在未变异的金标准“supported”断言和 M4a、M10 上的**误报率**。
- 规模：30 份报告 × 10 个算子 × 每个算子约 2–3 处 ≈ 600–900 条变异断言，每个算子约 60–90 条，检出率的 95% 置信区间约 ±0.06–0.08。
- 优点：不需要人工，结果确定，可以直接写成 pytest 回归测试。

### 4.3 第 1 层：原子断言判官（每次改 prompt 或换模型时跑）

1. **拆分断言**：用 LLM 把 insight 的 title + detail 拆成原子断言（FActScore 做法），每条断言保留它所在 insight 的 evidence。
2. **构造参考答案**：第 0 层已经算出能算的（数字、比较、量词、分母），把真值作为“参考答案”放进判官 prompt。MT-Bench 的数据显示，参考答案引导能把数学批改失败率从 70% 降到 15%。
3. **判官 prompt**（中文，逐条判断，temperature 0，先写解释再给标签，输出 JSON）。输入包括：
   - 断言原文；
   - 所引证据的文字化描述（“P1 回合胜率 30%，基于 20 个回合，置信度中，状态 ok”）；
   - **同一指标在其他球员上的值**，用来发现归属错误；
   - 能力开关（`shot_types_available`、是否有姿态指标、`calibration_status`）；
   - 第 0 层的参考答案。
   输出为 §4.1 标签集中的一个，外加 `correction`。
4. **判官选择**（避免自我偏好）：
   - 生成方是 Anthropic（默认 claude-opus-5-5）时，主判官用 **gpt-oss-120b**（Apache-2.0；本地显存不够就用 gpt-oss-20b，或托管推理）。
   - 生成方是 Ollama qwen2.5:7b 时，主判官用 Claude。
   - 300 条金标准断言上两个判官都跑一遍，分别报告与 sam 的 κ。**κ < 0.6 的判官不能用来卡发布。**
5. **稳定性**：随机抽 10% 的断言重复判一次，报告重复一致率（对应“Judging the Judges”里的 repetition stability）。

### 4.4 第 2 层：prompt 或模型版本的成对比较（只用于“有用性”）

- 两个版本对同一份 stats 各生成一份报告。判官做成对比较，**交换顺序各跑一次，两次一致才算胜，否则记平局**。
- 记录两份报告的字数；判官评分按 HealthBench 公式做长度惩罚（center 取当前版本的中位字数）。
- 事实性**不用**成对比较来判，只看第 1 层的断言精确率之差，并配对检验。

### 4.5 第 3 层：教练人工评审（小样本，用作方向参考）

- **评审人**：sam 加至少 1 名外部俱乐部教练（最好 2 名）。
- **材料**：30 份报告，单打和双打各 15 份，两个 provider 各一半。每份附上对应 stats 的可视化摘要。
- **量表**（参照 PH-LLM，1–5 分）：
  1. 最重要的数据问题有没有点到；
  2. 数据解读是否正确；
  3. 有没有臆测或无依据的假设（含技术动作和因果）；
  4. 建议是否针对这名球员、能不能练；
  5. 有没有潜在伤害（例如对业余球员给出过量训练）；
  6. 是否好读、简洁。
  再加一个总体分。
- **本场 rubric**（参照 HealthBench）：教练给其中 10 份 stats 各写 3–6 条 ±分条目，之后用于第 1 层的 rubric 判官。
- **防止标准漂移**（EvalGen）：先试评 5 份，统一理解后再定稿量表。
- **工作量**：每份约 10 分钟，每人约 5 小时。

### 4.6 样本量与精度（`sizing.py`、`coach_icc.py` 的计算结果）

**断言级错误率的 95% 置信区间半宽**（假设 p = 0.10，同一报告内的断言相关性 ICC = 0.15）：

| 报告数 × 每份断言数 | 断言总数 | ±半宽 |
|---|---|---|
| 20 × 8 | 160 | ±0.067 |
| 40 × 8 | 320 | ±0.047 |
| 40 × 12 | 480 | ±0.044 |
| 60 × 8 | 480 | ±0.038 |
| 100 × 8 | 800 | ±0.030 |

**两个版本的配对比较**（McNemar 检验，报告级“至少有一处未标记的硬错误”，假设 A 错 B 对 25%、B 错 A 对 8%）：

| 配对报告数 | 检验功效 |
|---|---|
| 30 | 0.26 |
| 50 | 0.49 |
| 80 | 0.71 |
| 120 | 0.90 |

→ 想看出 prompt 版本之间真实的事实性差异，需要**约 80–120 份配对报告**。解决办法是一份 stats 生成多个样本：40 份 stats × k = 3 = 120 份。

**判官与人工的一致性**（假设判官灵敏度 0.85、特异度 0.95，不支持断言占 15%）：

| 人工金标准断言数 | κ 的 95% 置信区间半宽 |
|---|---|
| 100 | ±0.18 |
| 200 | ±0.12 |
| 400 | ±0.09 |

另外，要把判官召回率估计到 ±0.08，需要约 77 条“不支持”的断言；在 15% 的占比下，相当于约 510 条断言。实际做法是**分层抽样**：一半从检查器或判官标记过的断言里抽，一半随机抽。这样 300 条就能凑够正例。

**教练评审**：2 名教练、真实信度 0.6 时，30 份报告的加权 κ 置信区间半宽约 ±0.25，50 份约 ±0.19。配对 A/B 下 80% 功效能发现的最小差异：30 份约 0.48 分，50 份约 0.36 分（1–5 分制）。
→ 30 份的人工评审**只能发现约半分以上的差异**，用来调整 rubric 和找问题，不用来卡发布。

### 4.7 推荐的规模与配置（第一版）

| 组成 | 数量 | 说明 |
|---|---|---|
| stats fixtures | **40**（目标 60） | 12 份来自 sam 的真实视频（单打和双打都有）。28 份是合成变体：在真实 stats 上改出边界情况，包括 `shot_types_available=false`、无标定、n<10、undeterminable、两名球员数值很接近（专门测归属）、双打队伍、胜负未标注 |
| 生成 | 40 × 2 个 provider × k = 3 = **240 份报告** | 缓存原始输出；temperature 保持线上默认值 |
| 自动判官断言 | 约 2,400 条 | 第 1 层 |
| 人工金标准断言 | **300 条** | Claude 预标注，sam 根据截图修正；**其中 50 条 sam 先不看预标注、独立标注**，用来测预标注带来的锚定偏差 |
| 变异断言 | 600–900 条 | 第 0 层，自动生成 |
| 教练评审 | 30 份报告 × 2 人 | 第 3 层 |

### 4.8 指标与发布门槛（建议的初始值，跑完第一轮后再调）

| 指标 | 定义 | 门槛 |
|---|---|---|
| 未标记硬错误率（断言级） | 金标准为硬错误、但 grounding 没有报的断言数 ÷ 可核查断言数 | ≤ 2% |
| 报告级严重错误率 | 至少有 1 处未标记硬错误的报告占比；同时按 worst-of-3 报告 | ≤ 10% |
| 断言精确率（FActScore 式） | supported ÷（可核查断言） | 只报告，不设门槛，看趋势 |
| 检查器检出率（M1–M6） | 第 0 层 | 每个算子 ≥ 0.9 |
| 检查器误报率 | 金标准 supported、M4a、M10 上被报错的比例 | ≤ 5% |
| 保留措辞合规率 | 引用低置信度证据的 insight 中带保留词和 n 的比例 | ≥ 90% |
| 可核查率 | C12 | 中位数 ≥ 0.6 |
| 判官与人工的 κ | 300 条金标准上 | ≥ 0.6，判官才能参与卡发布 |
| 有用性（成对比较、长度惩罚后） | 第 2 层 | 新版不劣于旧版（95% 置信区间下界 > −5%） |

### 4.9 和现有标注流程的衔接

- 现在的流程是 Claude 预标注、sam 看截图改错。在这里，“截图”是一张卡片：上面是断言原文，下面是所引指标的表格和第 0 层的参考答案。sam 只需要确认或改标签，每条约 20 秒，300 条约 1.7 小时。
- **避免循环论证**：预标注和判官最好不是同一个模型家族，或者至少保留 50 条独立盲标的断言。否则 κ 会被锚定效应虚高。

---

## 5. 许可证汇总

| 资源 | 许可证 | 来源 | 商用注意 |
|---|---|---|---|
| ehudreiter/accuracySharedTask | CC0-1.0 | 读 LICENSE | 可自由使用 |
| BarkaviSJ/nba-input-matters | 无 LICENSE | 404 | 保留所有权利，只引用结论 |
| Raldir/TabVer | 无 LICENSE | 404 | 保留所有权利，只借鉴思路 |
| STAT-TO-TEXT 代码 | 未知 | 未找到链接 | 只借鉴思路 |
| openai/simple-evals（HealthBench） | MIT | 读 LICENSE 和 README | 可用；数据另需遵守 OpenAI 使用政策 |
| shmsw25/FActScore | MIT | 读 LICENSE | 可用 |
| Yixiao-Song/VeriScore | Apache-2.0 | 读 LICENSE | 可用 |
| lm-sys/FastChat（MT-Bench 判官 prompt） | Apache-2.0 | 读 LICENSE | 可用 |
| prometheus-eval/prometheus-eval | Apache-2.0（仓库） | 读 LICENSE | 模型权重的许可证没有单独核实 |
| Liyan06/MiniCheck（代码） | Apache-2.0 | 读 LICENSE | 可用 |
| lytang/MiniCheck-Flan-T5-Large | MIT | HF 模型卡 | 可用（仅英文） |
| bespokelabs/Bespoke-MiniCheck-7B | **CC BY-NC 4.0** | HF 模型卡 | **不可商用**，需另行授权 |
| junwang4/causal-language-use-in-science | **GPL-3.0** | 读 LICENSE | 传染性，**不要并入产品** |
| causalNLP/corr2cause | MIT | 读 LICENSE | 可用 |
| Tele-AI/TeleTableBench（T2R） | 无 LICENSE；HF 卡无 license 字段 | 404 + 数据卡 | 保留所有权利 |
| Ailln/cn2an | MIT | 读 LICENSE | 可用 |
| openai/gpt-oss | Apache-2.0 | 读 LICENSE 和 README | 可用作判官 |
| PH-LLM 数据 | 未发布或未找到 | 论文声明 | 不可用 |
| SportsMetrics | 未找到代码；数据来自 ESPN | 论文 | 不可用 |

## 6. 未核实或局限

- HealthBench 判官对医生的 macro-F1 具体数值、PH-LLM 的评分者间一致性数值、CALM 各模型的稳健率：我读到的论文片段里都没有，所以没有写数字。
- STAT-TO-TEXT 是 2026-09 的 arXiv 预印本，没有经过同行评审；代码链接也没找到。
- MiniCheck 的 BAcc 数字来自 alphaxiv 排行榜页面的转述，没有对照官方排行榜的原始表格。
- §1 和 §3 原型的 10/10 是在我自己构造的用例上得到的，不代表在真实报告上的表现；真实的误报率要用 §4.2 和 §4.6 的流程来测。词表类检查（C8、C9）在真实文本上一定会有误报，例如“因为样本少”、教练笔记里引用的技术要点。上线前要先在 240 份缓存报告上量一次误报率。
- Qwen 系列模型的许可证没有核实（QwenLM/Qwen3 仓库根目录没有 LICENSE 文件），所以本文没有推荐 Qwen 作为判官。
