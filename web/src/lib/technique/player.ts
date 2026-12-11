// Canvas player for technique demos: draws the rig in the workbench's skeleton style
// (COCO-17 limbs + joint dots on a dark "abstract" background), plus racket, shuttle,
// racket-head trail, highlighted joints for the current phase and optional ghost poses.

import { expandKeyframes, poseAt, project, shuttleAt, solvePose, type Camera, type Pose, type Rig, type V3 } from "./rig";
import type { JointName, TechniqueDemo } from "./types";

export const COCO_LIMBS: [number, number][] = [
  [5, 7], [7, 9], [6, 8], [8, 10], [5, 6], [5, 11], [6, 12], [11, 12],
  [11, 13], [13, 15], [12, 14], [14, 16], [0, 5], [0, 6],
];
const RIGHT = new Set([2, 4, 6, 8, 10, 12, 14, 16]);

export const JOINT_INDEX: Record<Exclude<JointName, "racket" | "l_toe" | "r_toe">, number> = {
  nose: 0, l_shoulder: 5, r_shoulder: 6, l_elbow: 7, r_elbow: 8, l_wrist: 9, r_wrist: 10,
  l_hip: 11, r_hip: 12, l_knee: 13, r_knee: 14, l_ankle: 15, r_ankle: 16,
};

const C = {
  bg: "#0b0f14", grid: "#1a2330", net: "#334155", right: "#38bdf8", left: "#7dd3fc",
  racket: "#e5ecf4", shuttle: "#facc15", hi: "#f59e0b", ghost: "#64748b", text: "#8b9bb0",
};

export interface FrameInfo { t: number; phase: number; rig: Rig }

export interface PlayerOptions {
  speed?: number;
  trail?: boolean;
  ghosts?: boolean;
  camera?: Camera;
  onFrame?: (f: FrameInfo) => void;
}

export class DemoPlayer {
  readonly demo: TechniqueDemo;
  readonly frames: { t: number; pose: Pose }[];
  t = 0;
  playing = true;
  speed: number;
  trail: boolean;
  ghosts: boolean;
  camera: Camera;
  private ctx: CanvasRenderingContext2D;
  private raf = 0;
  private last = 0;
  private hold = 0;
  private contact: V3 | null = null;
  private onFrame?: (f: FrameInfo) => void;
  private ghostRigs: Rig[] = [];
  private scalePx = 100;

  constructor(readonly canvas: HTMLCanvasElement, demo: TechniqueDemo, opts: PlayerOptions = {}) {
    this.demo = demo;
    this.frames = expandKeyframes(demo.keys);
    this.speed = opts.speed ?? 0.5;
    this.trail = opts.trail ?? true;
    this.ghosts = opts.ghosts ?? false;
    this.camera = opts.camera ?? demo.camera ?? { yaw: 125, pitch: 12 };
    this.onFrame = opts.onFrame;
    this.ctx = canvas.getContext("2d")!;
    if (demo.shuttle) this.contact = this.rigAt(demo.shuttle.contact).racket.head;
    this.ghostRigs = demo.phases.map((ph) => this.rigAt(ph.to));
  }

  get duration() { return this.frames[this.frames.length - 1].t; }

  rigAt(t: number): Rig { return solvePose(poseAt(this.frames, t)); }

  phaseAt(t: number): number {
    const i = this.demo.phases.findIndex((p) => t >= p.from && t < p.to);
    return i >= 0 ? i : this.demo.phases.length - 1;
  }

  start() {
    cancelAnimationFrame(this.raf);
    this.last = performance.now();
    const loop = (now: number) => {
      const dt = Math.min(0.1, (now - this.last) / 1000);
      this.last = now;
      if (this.playing) {
        if (this.hold > 0) this.hold -= dt;
        else {
          this.t += dt * this.speed;
          if (this.t > this.duration) {
            this.t = 0;
            this.hold = 0.6;
          }
        }
      }
      this.draw();
      this.raf = requestAnimationFrame(loop);
    };
    this.raf = requestAnimationFrame(loop);
  }

  stop() { cancelAnimationFrame(this.raf); }

  seek(t: number) {
    this.t = Math.max(0, Math.min(this.duration, t));
    this.hold = 0;
    this.draw();
  }

  /** Step to the start of the previous/next phase. */
  stepPhase(dir: 1 | -1) {
    const ph = this.phaseAt(this.t);
    const target = dir > 0 ? this.demo.phases[Math.min(ph + 1, this.demo.phases.length - 1)].from : this.demo.phases[Math.max(0, ph - (this.t - this.demo.phases[ph].from < 0.05 ? 1 : 0))].from;
    this.playing = false;
    this.seek(target);
  }

  draw() {
    const { canvas, ctx } = this;
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || canvas.width, h = canvas.clientHeight || canvas.height;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = C.bg;
    ctx.fillRect(0, 0, w, h);

    const rig = this.rigAt(this.t);
    const cam = this.camera;
    const view = this.demo.view ?? { cx: 0, cy: 1.0, cz: 0, size: 2.6 };
    const scale = Math.min(w, h) / view.size;
    this.scalePx = scale;
    const c0 = project(cam, [view.cx, view.cy, view.cz]);
    const P = (p: V3): [number, number, number] => {
      const q = project(cam, p);
      return [w / 2 + (q[0] - c0[0]) * scale, h / 2 + (q[1] - c0[1]) * scale, q[2]];
    };

    this.drawFloor(P, view);

    if (this.ghosts) for (const g of this.ghostRigs) this.drawRig(g, P, 0.22, true);

    // racket-head trail
    if (this.trail) {
      ctx.lineCap = "round";
      const n = 14;
      let prev: [number, number, number] | null = null;
      for (let i = n; i >= 0; i--) {
        const tt = this.t - i * 0.018;
        if (tt < 0) continue;
        const q = P(this.rigAt(tt).racket.head);
        if (prev) {
          ctx.globalAlpha = 0.5 * (1 - i / n);
          ctx.strokeStyle = C.racket;
          ctx.lineWidth = 3 * (1 - i / n) + 0.5;
          ctx.beginPath();
          ctx.moveTo(prev[0], prev[1]);
          ctx.lineTo(q[0], q[1]);
          ctx.stroke();
        }
        prev = q;
      }
      ctx.globalAlpha = 1;
    }

    this.drawRig(rig, P, 1, false);
    this.drawShuttle(P);
    const phase = this.phaseAt(this.t);
    this.drawHighlights(rig, P, this.demo.phases[phase]?.joints ?? []);
    this.onFrame?.({ t: this.t, phase, rig });
  }

  private drawFloor(P: (p: V3) => [number, number, number], view: { cx: number; cz: number; size: number }) {
    const ctx = this.ctx;
    ctx.lineWidth = 1;
    ctx.strokeStyle = C.grid;
    const ext = view.size * 0.8;
    const x0 = Math.round(view.cx), z0 = Math.round(view.cz);
    ctx.beginPath();
    for (let k = -4; k <= 4; k++) {
      const a = P([x0 - ext, 0, z0 + k * 0.5]), b = P([x0 + ext, 0, z0 + k * 0.5]);
      ctx.moveTo(a[0], a[1]);
      ctx.lineTo(b[0], b[1]);
      const c = P([x0 + k * 0.5, 0, z0 - ext]), d = P([x0 + k * 0.5, 0, z0 + ext]);
      ctx.moveTo(c[0], c[1]);
      ctx.lineTo(d[0], d[1]);
    }
    ctx.stroke();
    // net direction arrow (+z)
    const from = P([x0, 0, z0 + ext * 0.55]), to = P([x0, 0, z0 + ext * 0.9]);
    ctx.strokeStyle = C.net;
    ctx.fillStyle = C.text;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(from[0], from[1]);
    ctx.lineTo(to[0], to[1]);
    ctx.stroke();
    const ang = Math.atan2(to[1] - from[1], to[0] - from[0]);
    ctx.beginPath();
    ctx.moveTo(to[0], to[1]);
    ctx.lineTo(to[0] - 9 * Math.cos(ang - 0.4), to[1] - 9 * Math.sin(ang - 0.4));
    ctx.lineTo(to[0] - 9 * Math.cos(ang + 0.4), to[1] - 9 * Math.sin(ang + 0.4));
    ctx.closePath();
    ctx.fill();
    ctx.font = "12px Inter, 'PingFang SC', sans-serif";
    ctx.fillText("球网方向", to[0] + 6, to[1] - 4);
  }

  private drawRig(rig: Rig, P: (p: V3) => [number, number, number], alpha: number, ghost: boolean) {
    const ctx = this.ctx;
    const k = rig.kp.map(P);
    const toes = rig.toes.map(P);
    // shadow
    if (!ghost) {
      const s = P([rig.pelvis[0], 0, rig.pelvis[2]]);
      ctx.globalAlpha = 0.35;
      ctx.fillStyle = "#000";
      ctx.beginPath();
      ctx.ellipse(s[0], s[1], 34, 9, 0, 0, Math.PI * 2);
      ctx.fill();
    }
    const zs = k.map((q) => q[2]);
    const zMin = Math.min(...zs), zMax = Math.max(...zs);
    const depthA = (z: number) => (zMax - zMin < 1e-3 ? 1 : 0.55 + 0.45 * ((z - zMin) / (zMax - zMin)));
    const segs: { a: [number, number, number]; b: [number, number, number]; right: boolean }[] = COCO_LIMBS.map(([a, b]) => ({ a: k[a], b: k[b], right: RIGHT.has(a) && RIGHT.has(b) }));
    segs.push({ a: k[15], b: toes[0], right: false }, { a: k[16], b: toes[1], right: true });
    segs.sort((s1, s2) => s1.a[2] + s1.b[2] - (s2.a[2] + s2.b[2]));
    ctx.lineCap = "round";
    for (const s of segs) {
      ctx.globalAlpha = alpha * (ghost ? 1 : depthA((s.a[2] + s.b[2]) / 2));
      ctx.strokeStyle = ghost ? C.ghost : s.right ? C.right : C.left;
      ctx.lineWidth = ghost ? 2 : 4;
      ctx.beginPath();
      ctx.moveTo(s.a[0], s.a[1]);
      ctx.lineTo(s.b[0], s.b[1]);
      ctx.stroke();
    }
    // racket
    const r = rig.racket;
    const butt = P(r.butt), tipStart = P(r.rim[8]);
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = ghost ? C.ghost : C.racket;
    ctx.lineWidth = ghost ? 1.5 : 2.5;
    ctx.beginPath();
    ctx.moveTo(butt[0], butt[1]);
    ctx.lineTo(tipStart[0], tipStart[1]);
    ctx.stroke();
    ctx.beginPath();
    r.rim.forEach((p, i) => {
      const q = P(p);
      if (i === 0) ctx.moveTo(q[0], q[1]);
      else ctx.lineTo(q[0], q[1]);
    });
    ctx.closePath();
    if (!ghost) {
      ctx.globalAlpha = alpha * 0.12;
      ctx.fillStyle = C.racket;
      ctx.fill();
      ctx.globalAlpha = alpha;
    }
    ctx.stroke();
    // joints + head
    for (let i = 0; i < k.length; i++) {
      if (i >= 1 && i <= 4) continue;
      ctx.globalAlpha = alpha * (ghost ? 1 : depthA(k[i][2]));
      ctx.fillStyle = ghost ? C.ghost : RIGHT.has(i) ? C.right : C.left;
      ctx.beginPath();
      ctx.arc(k[i][0], k[i][1], i === 0 ? 0 : ghost ? 2 : 4, 0, Math.PI * 2);
      ctx.fill();
    }
    const head = P(rig.kp[0]), ear = P(rig.kp[3]), ear2 = P(rig.kp[4]);
    const hc: [number, number] = [(ear[0] + ear2[0]) / 2, (ear[1] + ear2[1]) / 2];
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = ghost ? C.ghost : C.left;
    ctx.lineWidth = ghost ? 1.5 : 2.5;
    ctx.beginPath();
    ctx.arc(hc[0], hc[1], ghost ? 0.09 * this.scalePx : 0.1 * this.scalePx, 0, Math.PI * 2);
    ctx.stroke();
    if (!ghost) {
      // gaze tick from head centre through the nose
      ctx.beginPath();
      ctx.moveTo(hc[0], hc[1]);
      ctx.lineTo(hc[0] + (head[0] - hc[0]) * 2.2, hc[1] + (head[1] - hc[1]) * 2.2);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }

  private drawShuttle(P: (p: V3) => [number, number, number]) {
    const path = this.demo.shuttle;
    if (!path || !this.contact) return;
    const ctx = this.ctx;
    for (let i = 8; i >= 0; i--) {
      const q = shuttleAt(path, this.contact, this.t - i * 0.02);
      if (!q) continue;
      const s = P(q);
      ctx.globalAlpha = i === 0 ? 1 : 0.35 * (1 - i / 8);
      ctx.fillStyle = C.shuttle;
      ctx.beginPath();
      ctx.arc(s[0], s[1], i === 0 ? 5 : 3, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalAlpha = 1;
  }

  private drawHighlights(rig: Rig, P: (p: V3) => [number, number, number], joints: JointName[]) {
    const ctx = this.ctx;
    const pulse = 0.6 + 0.4 * Math.sin(performance.now() / 160);
    for (const j of joints) {
      const p = j === "racket" ? rig.racket.head : j === "l_toe" ? rig.toes[0] : j === "r_toe" ? rig.toes[1] : rig.kp[JOINT_INDEX[j]];
      const q = P(p);
      ctx.globalAlpha = pulse;
      ctx.strokeStyle = C.hi;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.arc(q[0], q[1], j === "racket" ? 16 : 10, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }
}

export const JOINT_LABEL: Record<JointName, string> = {
  nose: "头", l_shoulder: "左肩", r_shoulder: "右肩", l_elbow: "左肘", r_elbow: "右肘", l_wrist: "左手", r_wrist: "右手腕",
  l_hip: "左髋", r_hip: "右髋", l_knee: "左膝", r_knee: "右膝", l_ankle: "左踝", r_ankle: "右踝", l_toe: "左脚尖", r_toe: "右脚尖", racket: "拍面",
};
