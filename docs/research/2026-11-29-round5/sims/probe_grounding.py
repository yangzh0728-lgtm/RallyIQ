"""Probe rallyiq grounding.unverified_numbers with known failure modes (from the table fact-checking literature)."""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[4]))  # repo root
from rallyiq import contracts as c
from rallyiq.report.coach.grounding import unverified_numbers

M = lambda key, label, value, unit, n, conf="medium": c.Metric(key=key, label=label, value=value, unit=unit, n=n,
                                                             status="ok", confidence=conf)
p1_net_err = M("P1.net.errors", "网前失误", 12, "次", 40)
p2_net_err = M("P2.net.errors", "网前失误", 5, "次", 38)
p1_win = M("P1.win.rate_pct", "回合胜率", 30.0, "%", 20)
p1_speed = M("P1.move.speed_kmh", "平均移动速度", 12.0, "km/h", 300)
p1_short = M("P1.win.short_rate_pct", "短回合胜率", 25.0, "%", 8)
p1_shots = c.Distribution(key="P1.shot_types", label="击球类型", counts={"杀球": 14, "高远球": 10, "吊球": 6, "挑球": 5}, n=35,
                          status="ok", confidence="medium")
cases = [
    ("A 中文数词（七成 vs 30%）", "P1 回合胜率接近七成", [p1_win], "应报错"),
    ("B 归属互换（P2 写成 12 次）", "P2 网前失误 12 次，P1 只有 5 次", [p1_net_err, p2_net_err], "应报错"),
    ("C 比较方向（无数字）", "P2 网前失误比 P1 多", [p1_net_err, p2_net_err], "应报错"),
    ("D 派生差值（12-5=7，正确）", "P1 网前失误比 P2 多 7 次", [p1_net_err, p2_net_err], "应通过"),
    ("E 单位错（km/h 写成 米）", "P1 每回合跑动 12 米", [p1_speed], "应报错"),
    ("F 分母错（杀球占击球 40% 写成占回合）", "P1 在 40% 的回合里用杀球得分", [p1_shots], "应报错"),
    ("G 小数字跳过（2 vs 实际 8）", "短回合只打了 2 个，胜率 25%", [p1_short], "应报错"),
    ("H 量词（大多数 vs 30%）", "P1 赢下了大多数回合", [p1_win], "应报错"),
    ("I 因果（相关当因果）", "因为网前失误多，所以 P1 输掉了比赛", [p1_net_err, p1_win], "应降级/警告"),
    ("J 技术臆测（无姿态数据）", "P1 杀球时手肘太低、重心靠后", [p1_shots], "应报错"),
    ("K 正确引用", "P1 回合胜率 30%（20 个回合）", [p1_win], "应通过"),
    ("L 容差过宽（14 写成 15 次杀球）", "P1 杀球 15 次", [p1_shots], "应报错"),
]
print(f"{'case':40s} | flagged | expected")
for name, text, ev, exp in cases:
    bad = unverified_numbers(text, ev)
    print(f"{name:40s} | {str(bad):12s} | {exp}")
