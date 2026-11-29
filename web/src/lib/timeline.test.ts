import { describe, expect, it } from "vitest";
import { defaultView, rallyLabelRoom, rulerTicks, viewsFor, windowSpan, windowStart } from "./timeline";

describe("timeline views", () => {
  it("offers a window only when it is clearly shorter than the video", () => {
    expect(viewsFor(75_000)).toEqual(["all", "rally"]);
    expect(viewsFor(4 * 60_000)).toEqual(["all", "1m", "rally"]);
    expect(viewsFor(25 * 60_000)).toEqual(["all", "5m", "1m", "rally"]);
  });

  it("opens a clip whole and a full match in the five-minute window", () => {
    expect(defaultView(75_000)).toBe("all");
    expect(defaultView(7 * 60_000)).toBe("all");
    expect(defaultView(25 * 60_000)).toBe("5m");
    expect(defaultView(25 * 60_000, 820)).toBe("1m");
    expect(defaultView(75_000, 820)).toBe("all");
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
