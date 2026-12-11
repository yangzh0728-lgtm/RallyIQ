import { describe, expect, it } from "vitest";
import { DEMOS, demosForNote } from ".";
import { BONES, expandKeyframes, poseAt, solvePose, vec } from "./rig";

const dist = (a: number[], b: number[]) => vec.len([a[0] - b[0], a[1] - b[1], a[2] - b[2]]);

describe("technique demos", () => {
  it("have unique ids, ordered keys and phases that cover the clip", () => {
    expect(new Set(DEMOS.map((d) => d.id)).size).toBe(DEMOS.length);
    for (const d of DEMOS) {
      const ts = d.keys.map((k) => k.t);
      expect(ts, d.id).toEqual([...ts].sort((a, b) => a - b));
      expect(d.phases[0].from, d.id).toBe(0);
      expect(d.phases[d.phases.length - 1].to, d.id).toBeCloseTo(ts[ts.length - 1], 5);
      for (let i = 1; i < d.phases.length; i++) expect(d.phases[i].from, d.id).toBeCloseTo(d.phases[i - 1].to, 5);
      expect(d.sources.length, d.id).toBeGreaterThan(0);
      if (d.shuttle) expect(d.shuttle.contact, d.id).toBeLessThanOrEqual(ts[ts.length - 1]);
    }
  });

  it("keep bone lengths and stay above the floor through every frame", () => {
    for (const d of DEMOS) {
      const frames = expandKeyframes(d.keys);
      const end = frames[frames.length - 1].t;
      for (let t = 0; t <= end; t += 0.02) {
        const r = solvePose(poseAt(frames, t));
        const k = r.kp;
        for (const p of k) for (const v of p) expect(Number.isFinite(v), `${d.id} @${t}`).toBe(true);
        expect(dist(k[6], k[8]), `${d.id} upper arm @${t}`).toBeCloseTo(BONES.upperArm, 3);
        expect(dist(k[12], k[14]), `${d.id} thigh @${t}`).toBeCloseTo(BONES.thigh, 3);
        // the racket head may brush the floor in a dive, nothing else goes through it
        for (const i of [0, 5, 6, 7, 8, 11, 12, 13, 14]) expect(k[i][1], `${d.id} joint ${i} @${t.toFixed(2)}`).toBeGreaterThan(0.02);
        expect(r.racket.head[1], `${d.id} racket @${t.toFixed(2)}`).toBeGreaterThan(-0.05);
      }
    }
  });

  it("link coaching notes to demos", () => {
    expect(demosForNote("liyuxuan-bili-BV18xYm6iEEW").map((d) => d.id)).toContain("forehand-overhead");
    expect(demosForNote("zhengsiwei-bili-BV1RBC9YZEC5")).toEqual([]);
  });
});
