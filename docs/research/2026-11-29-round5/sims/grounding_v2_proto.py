"""Prototype of typed claim checks for rallyiq/report/coach/grounding.py (research sketch, not production code).

Each number / comparison / quantifier in a clause is bound to (player, unit kind, denominator) and checked only
against evidence facts with the same binding, instead of a pooled list of allowed numbers.
"""
from __future__ import annotations
import re, sys
from dataclasses import dataclass
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[4]))  # repo root
from rallyiq import contracts as c

CN_DIGIT = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
UNIT_KIND = [  # (regex after the number, kind)
    (r"\s*(%|％|个百分点)", "pct"), (r"\s*(km/h|公里/小时|m/s|米/秒)", "speed"), (r"\s*(米|m\b)", "distance"),
    (r"\s*(秒|s\b)", "time"), (r"\s*(次|个|拍|回合|球|分)", "count"),
]
DENOM_WORDS = {"回合": "rally", "击球": "shot", "拍": "shot", "发球": "serve"}
QUANT = [("绝大多数", .8, 1.0), ("大多数", .6, 1.0), ("大部分", .6, 1.0), ("过半", .5, 1.0), ("多数", .5, 1.0),
         ("一半左右", .4, .6), ("少数", 0, .3), ("很少", 0, .2), ("几乎没有", 0, .05), ("几乎全部", .9, 1.0)]
CAUSAL = re.compile(r"因为|由于|导致|造成|所以|因此|使得|害得|决定了|是.{0,8}的原因|归因于")
TECHNIQUE = re.compile(r"手肘|手腕|握拍|重心|膝|引拍|挥拍|发力|转体|肩|髋|击球点|拍面|蹬地|架拍")
PLAYER = re.compile(r"P[1-4]|你")
COMPARE = re.compile(r"(P[1-4])[^，。；]*?比\s*(P[1-4])[^，。；]*?(多|少|高|低|快|慢|长|短)\s*(\d+(?:\.\d+)?)?")


@dataclass
class Fact:
    player: str | None
    kind: str          # pct / count / distance / speed / time
    value: float
    denom: str | None  # rally / shot / serve / None
    stem: str          # key without the player prefix, used to pair P1 vs P2


def _kind(unit: str | None, value: float) -> str:
    u = (unit or "").lower()
    if "%" in u: return "pct"
    if "km/h" in u or "m/s" in u: return "speed"
    if u in ("m", "米"): return "distance"
    if u in ("s", "秒"): return "time"
    return "count"


def _denom(label: str, key: str) -> str | None:
    if "win" in key or "回合" in label: return "rally"
    if "shot" in key or "击球" in label: return "shot"
    if "serve" in key or "发球" in label: return "serve"
    return None


def facts(evidence) -> list[Fact]:
    out = []
    for e in evidence:
        head, _, stem = e.key.partition(".")
        player = head if re.fullmatch(r"P[1-4]|A|B", head) else None
        stem = stem if player else e.key
        d = _denom(e.label, e.key)
        if isinstance(e, c.Metric):
            if e.value is not None:
                out.append(Fact(player, _kind(e.unit, e.value), e.value, d, stem))
            out.append(Fact(player, "count", float(e.n), d, stem + ".n"))
        else:
            out.append(Fact(player, "count", float(e.n), d, stem + ".n"))
            for name, cnt in e.counts.items():
                out.append(Fact(player, "count", float(cnt), d, f"{stem}.{name}"))
                if e.n:
                    out.append(Fact(player, "pct", 100.0 * cnt / e.n, d, f"{stem}.{name}.share"))
    return out


def cn_numbers(clause: str):
    """七成 -> 70 pct, 一半 -> 50 pct, 三分之一 -> 33.3 pct, 百分之六十 -> 60 pct."""
    for m in re.finditer(r"([一二两三四五六七八九])成", clause):
        yield 10.0 * CN_DIGIT[m.group(1)], "pct", m.group(0)
    for m in re.finditer(r"([一二两三四五六七八九])分之([一二两三四五六七八九])", clause):
        yield 100.0 * CN_DIGIT[m.group(2)] / CN_DIGIT[m.group(1)], "pct", m.group(0)
    for m in re.finditer(r"百分之([一二两三四五六七八九十]+)", clause):
        s = m.group(1); v = (CN_DIGIT.get(s[0], 1) * 10 + (CN_DIGIT.get(s[-1], 0) if len(s) > 2 else 0)) if "十" in s else CN_DIGIT[s]
        yield float(v), "pct", m.group(0)
    if re.search(r"(?<!过)一半(?!左右)", clause):
        yield 50.0, "pct", "一半"


def _ok(x: float, kind: str, cands: list[Fact], exact_int: bool) -> bool:
    for f in cands:
        if f.kind != kind:
            continue
        if kind == "count" and exact_int and f.value.is_integer():
            if x == f.value: return True
        elif kind == "pct":
            if abs(x - f.value) <= 1.0 or abs(x - round(f.value, -1)) < 1e-9 and abs(x - f.value) <= 5.0: return True
        elif abs(x - f.value) <= max(0.5, 0.05 * abs(f.value)):
            return True
    return False


def check(text: str, evidence, *, has_pose: bool = False) -> list[str]:
    F = facts(evidence)
    issues = []
    for clause in re.split(r"[，。；;,\n]", text):
        if not clause.strip():
            continue
        players = PLAYER.findall(clause)
        who = players[0] if players else None
        cand = [f for f in F if who is None or f.player in (None, who)]
        denom = next((v for k, v in DENOM_WORDS.items() if re.search(rf"的\s*{k}|{k}里|{k}中|占.{{0,4}}{k}", clause)), None)
        cmp_m = COMPARE.search(clause)
        # 1) numbers bound to player + unit (+ denominator)
        for m in re.finditer(r"(?<![A-Za-z_\d.])(\d+(?:\.\d+)?)", clause):
            if cmp_m and cmp_m.group(4) and m.start() == cmp_m.start(4):
                continue  # handled as a derived difference below
            tail = clause[m.end():m.end() + 8]
            kind = next((k for pat, k in UNIT_KIND if re.match(pat, tail)), None)
            if kind is None and float(m.group(1)) <= 3:
                continue  # bare list marker
            kind = kind or "count"
            cc = [f for f in cand if kind != "pct" or denom is None or f.denom in (None, denom)]
            if not _ok(float(m.group(1)), kind, cc, exact_int=True):
                issues.append(f"数字不符：{m.group(0)}{tail[:3]}（{who or '未指明球员'}，{kind}）")
        for v, kind, tok in cn_numbers(clause):
            if not _ok(v, "pct", cand, exact_int=False):
                issues.append(f"中文数词不符：{tok}≈{v:.0f}%")
        # 2) quantifiers vs share metrics of the same player
        for word, lo, hi in QUANT:
            if word in clause:
                shares = [f.value / 100 for f in cand if f.kind == "pct" and (denom is None or f.denom in (None, denom))]
                if shares and not any(lo <= s <= hi for s in shares):
                    issues.append(f"量词不符：'{word}' 需要占比在 {lo:.0%}–{hi:.0%}，数据为 {', '.join(f'{s:.0%}' for s in shares)}")
                break
        # 3) comparison direction + derived difference
        if cmp_m:
            a, b, word, diff = cmp_m.groups()
            more = word in ("多", "高", "快", "长")
            pairs = [(fa, fb) for fa in F for fb in F if fa.player == a and fb.player == b and fa.stem == fb.stem
                     and not fa.stem.endswith(".n")]
            for fa, fb in pairs:
                if (fa.value > fb.value) != more:
                    issues.append(f"比较方向错：{a} {fa.value:g} vs {b} {fb.value:g}（{fa.stem}）")
                if diff is not None and abs(abs(fa.value - fb.value) - float(diff)) > 0.5:
                    issues.append(f"差值不符：写 {diff}，实际 {abs(fa.value - fb.value):g}")
        # 4) causal and technique claims
        if CAUSAL.search(clause):
            issues.append(f"因果表述（统计只支持相关）：'{CAUSAL.search(clause).group(0)}'")
        if TECHNIQUE.search(clause) and not has_pose:
            issues.append(f"技术动作描述无姿态指标支撑：'{TECHNIQUE.search(clause).group(0)}'")
    return issues


if __name__ == "__main__":
    M = lambda key, label, value, unit, n: c.Metric(key=key, label=label, value=value, unit=unit, n=n, status="ok", confidence="medium")
    p1_net = M("P1.net.errors", "网前失误", 12, "次", 40); p2_net = M("P2.net.errors", "网前失误", 5, "次", 38)
    p1_win = M("P1.win.rate_pct", "回合胜率", 30.0, "%", 20); p1_speed = M("P1.move.speed_kmh", "平均移动速度", 12.0, "km/h", 300)
    p1_short = M("P1.win.short_rate_pct", "短回合胜率", 25.0, "%", 8)
    p1_shots = c.Distribution(key="P1.shot_types", label="击球类型", counts={"杀球": 14, "高远球": 10, "吊球": 6, "挑球": 5}, n=35,
                              status="ok", confidence="medium")
    cases = [
        ("A", "P1 回合胜率接近七成", [p1_win], True), ("B", "P2 网前失误 12 次，P1 只有 5 次", [p1_net, p2_net], True),
        ("C", "P2 网前失误比 P1 多", [p1_net, p2_net], True), ("D", "P1 网前失误比 P2 多 7 次", [p1_net, p2_net], False),
        ("E", "P1 每回合跑动 12 米", [p1_speed], True), ("F", "P1 在 40% 的回合里用杀球得分", [p1_shots], True),
        ("G", "P1 短回合只打了 2 个，胜率 25%", [p1_short], True), ("H", "P1 赢下了大多数回合", [p1_win], True),
        ("I", "因为网前失误多，所以 P1 输掉了比赛", [p1_net, p1_win], True), ("J", "P1 杀球时手肘太低、重心靠后", [p1_shots], True),
        ("K", "P1 回合胜率 30%（20 个回合）", [p1_win], False), ("L", "P1 杀球 15 次", [p1_shots], True),
    ]
    tp = fp = 0
    for name, text, ev, should_flag in cases:
        iss = check(text, ev)
        tp += bool(iss) and should_flag; fp += bool(iss) and not should_flag
        print(f"{name} {'应报' if should_flag else '应过'} -> {iss if iss else '通过'}")
    print(f"\ncaught {tp}/{sum(s for *_, s in cases)} bad cases, false alarms {fp}/{sum(not s for *_, s in cases)}")
