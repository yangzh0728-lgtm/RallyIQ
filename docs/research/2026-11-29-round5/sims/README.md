# 第五轮脚本（只作证据，不是产品代码）

在仓库根目录或任意目录运行均可（脚本会把仓库根加入 `sys.path`）。

- `probe_grounding.py`：用 12 个构造句子调用现有 `rallyiq/report/coach/grounding.py` 的 `unverified_numbers`，展示漏检和误报。
- `grounding_v2_proto.py`：数字与球员、单位、分母绑定的检查原型（约 150 行），是对着同样 12 个用例写的，只说明思路可行。
- `sizing.py`：碰巧匹配率模拟（调用真实的 `_matches`）和评测集规模估算；`coach_icc.py`：教练评分一致性的样本量估算。
- `smalleval_lib.py`：簇级符号翻转检验、簇 bootstrap、Wilson 间接 F1 区间等（只用 numpy/scipy）。
- `worked_example.py`：47/58 对 34/58 的完整算例；`power_sim.py`：ΔF1 的功效模拟；`ttest_plan.py`：每视频拍数与视频数的权衡；`agreement_check.py`：PSA 与时间分箱 α 的模拟。`.out` 是运行输出。

这些脚本由调研时的子任务编写，未经代码评审，不要直接引入 `rallyiq/`。核查发现的数值更正见上一级 `smalleval.md`、`llmeval.md` 开头。
