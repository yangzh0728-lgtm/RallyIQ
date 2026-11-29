import { describe, expect, it } from "vitest";
import { defaultView, fitLabels, focusRallyId, rallyLabelRoom, rulerTicks, shotSlop, viewsFor, windowSpan, windowStart } from "./timeline";

describe("timeline views", () => {
  it("offers a window only when it is clearly shorter than the video", () => {
    expect(viewsFor(75_000)).toEqual(["all", "rally"]);
    expect(viewsFor(4 * 60_000)).toEqual(["all", "1m", "rally"]);
    expect(viewsFor(25 * 60_000)).toEqual(["all", "5m", "1m", "rally"]);
  });

  it("opens in the widest view where single shots can still be picked", () => {
    expect(defaultView(75_000)).toBe("all");
    expect(defaultView(25 * 60_000)).toBe("5m");
    // a narrower lane: five minutes would be hairlines, so one minute
    expect(defaultView(25 * 60_000, 880)).toBe("1m");
    expect(defaultView(75_000, 820)).toBe("all");
    // seven minutes fits whole on a wide lane, and needs the one-minute window on a laptop
    expect(defaultView(7 * 60_000, 1312)).toBe("all");
    expect(defaultView(7 * 60_000, 1152)).toBe("1m");
    // nothing closer is offered for a short clip on a tiny lane: it stays whole
    expect(defaultView(80_000, 200)).toBe("all");
    // The default is always one of the offered views.
    for (const d of [10_000, 91_000, 450_000, 450_001, 3_600_000]) expect(viewsFor(d)).toContain(defaultView(d));
  });

  it("gives a span only to the views that follow the playhead", () => {
    expect(windowSpan("5m")).toBe(300_000);
    expect(windowSpan("1m")).toBe(60_000);
    expect(windowSpan("all")).toBeNull();
    expect(windowSpan("rally")).toBeNull();
  });
});

describe("windowStart", () => {
  const D = 25 * 60_000;
  it("puts the playhead a tenth of the way into the window", () => {
    expect(windowStart(600_000, 60_000, D)).toBe(594_000);
  });
  it("stays inside the video at both ends", () => {
    expect(windowStart(2_000, 60_000, D)).toBe(0);
    expect(windowStart(D - 1_000, 60_000, D)).toBe(D - 60_000);
    expect(windowStart(D, 300_000, D)).toBe(D - 300_000);
  });
});

describe("focusRallyId", () => {
  const rallies = [
    { rally_id: "a", start_ms: 1_000, end_ms: 9_000 },
    { rally_id: "b", start_ms: 15_000, end_ms: 22_000 },
    { rally_id: "c", start_ms: 900_000, end_ms: 910_000 },
  ];
  it("is the rally under the playhead", () => {
    expect(focusRallyId(rallies, 1_000)).toBe("a");
    expect(focusRallyId(rallies, 20_000)).toBe("b");
  });
  it("between rallies is the nearer one, the next one on a tie", () => {
    expect(focusRallyId(rallies, 10_000)).toBe("a");
    expect(focusRallyId(rallies, 12_000)).toBe("b");
    expect(focusRallyId(rallies, 14_000)).toBe("b");
  });
  it("follows a jump across the match instead of staying on a rally visited earlier", () => {
    expect(focusRallyId(rallies, 899_000)).toBe("c");
    expect(focusRallyId(rallies, 0)).toBe("a");
    expect(focusRallyId(rallies, 1_500_000)).toBe("c");
  });
  it("moves to a neighbour when the rally under the playhead is deleted, and is null with no rallies", () => {
    expect(focusRallyId([rallies[0], rallies[2]], 20_000)).toBe("a");
    expect(focusRallyId([], 20_000)).toBeNull();
  });
});

describe("shotSlop", () => {
  it("gives a lone marker the full click room and a crowded one only what the spacing allows", () => {
    expect(shotSlop(Infinity)).toBe(5);
    expect(shotSlop(13)).toBe(5);
    expect(shotSlop(5.5)).toBe(1.25);
    expect(shotSlop(3)).toBe(0);
    expect(shotSlop(2)).toBe(0);
  });
  it("never lets two neighbours' hit areas overlap", () => {
    for (const gap of [3.5, 4.4, 6, 9, 12.9]) expect(2 * shotSlop(gap) + 3).toBeLessThanOrEqual(gap);
  });
});

describe("fitLabels", () => {
  it("draws every label when they are apart and skips one that would run into the one before", () => {
    expect(fitLabels([{ x: 20, w: 22 }, { x: 60, w: 22 }, { x: 100, w: 33 }])).toEqual([true, true, true]);
    expect(fitLabels([{ x: 20, w: 22 }, { x: 35, w: 22 }, { x: 60, w: 22 }])).toEqual([true, false, true]);
  });
  it("measures from the last label drawn, not the last one skipped", () => {
    expect(fitLabels([{ x: 20, w: 22 }, { x: 30, w: 22 }, { x: 40, w: 22 }, { x: 50, w: 22 }])).toEqual([true, false, false, true]);
  });
});

describe("rallyLabelRoom", () => {
  it("drops the padding before it drops the number", () => {
    expect(rallyLabelRoom(40, 7)).toBe("roomy");
    expect(rallyLabelRoom(19, 7)).toBe("roomy");
    expect(rallyLabelRoom(18, 7)).toBe("snug");
    expect(rallyLabelRoom(11, 7)).toBe("snug");
    expect(rallyLabelRoom(10, 7)).toBe("none");
  });
  it("needs more room for more digits", () => {
    expect(rallyLabelRoom(18, 54)).toBe("snug");
    expect(rallyLabelRoom(17, 54)).toBe("none");
    expect(rallyLabelRoom(25, 110)).toBe("snug");
    expect(rallyLabelRoom(24, 110)).toBe("none");
    expect(rallyLabelRoom(33, 110)).toBe("roomy");
  });
});

describe("rulerTicks", () => {
  it("labels a whole match every few minutes and a rally every second or two", () => {
    const match = rulerTicks(0, 25 * 60_000);
    expect(match.major.map((m) => m.label).slice(0, 3)).toEqual(["0:00", "5:00", "10:00"]);
    const rally = rulerTicks(737_000, 747_000);
    expect(rally.major[0].label).toBe("12:17");
    expect(rally.major.length).toBeLessThanOrEqual(12);
    expect(rally.minor.length).toBeGreaterThan(0);
  });

  it("starts at the first tick inside a window that does not start on one", () => {
    const { major } = rulerTicks(594_000, 654_000);
    expect(major[0].ms).toBeGreaterThanOrEqual(594_000);
    expect(major[major.length - 1].ms).toBeLessThanOrEqual(654_000);
    expect(major.length).toBeLessThanOrEqual(13);
  });

  it("returns nothing for an empty range", () => {
    expect(rulerTicks(5, 5)).toEqual({ major: [], minor: [] });
  });
});
