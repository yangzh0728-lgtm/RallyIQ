// Stick-figure rig for technique demos.
//
// A pose is a handful of intuitive controls (pelvis position and facing, trunk lean/twist,
// foot placements, hand targets in the trunk frame, racket direction). `solvePose` turns it
// into 3D joints with fixed bone lengths (two-bone IK for arms and legs), in COCO-17 order so
// the demos draw exactly like the skeleton overlay in the workbench.
//
// World frame (metres): y up, +z points at the net, +x is the player's right when facing the
// net. Yaw is measured from +z towards +x: 0 = facing the net, 90 = side-on with the left
// shoulder to the net (a right-hander's overhead stance), 180 = back to the net.

export type V3 = [number, number, number];
/** Foot placement: world x, world z, lift off the floor (m), toe direction (yaw, deg). */
export type Foot = [number, number, number, number?];

export interface Pose {
  /** Pelvis centre: world x, z; pelvis height h (≈0.95 standing tall, ≈0.6 in a deep lunge); facing yaw (deg). */
  root: { x: number; z: number; h: number; yaw: number };
  /** Trunk relative to pelvis (deg): pitch + leans forward, roll + drops the right shoulder, twist + turns further than the pelvis. */
  trunk: { pitch: number; roll: number; twist: number };
  feet: { l: Foot; r: Foot };
  /** Hand targets relative to each shoulder, in the trunk frame [right, up, forward] (m); elbow = pole direction in the same frame. */
  rh: { hand: V3; elbow: V3 };
  lh: { hand: V3; elbow: V3 };
  /** Racket shaft direction in the trunk frame and face angle (deg) about the shaft: 0 = face looks forward, -90 = edge first, +/-180 = backhand face. */
  racket: { dir: V3; face: number };
  /** Gaze relative to the trunk (deg): pitch - looks up, yaw + looks to the right. */
  head: { pitch: number; yaw: number };
}

export type PosePatch = { [K in keyof Pose]?: Partial<Pose[K]> };

export const BONES = {
  pelvisHalf: 0.11, shoulderHalf: 0.19, spine: 0.5, neck: 0.12,
  upperArm: 0.3, forearm: 0.27, thigh: 0.45, shank: 0.43, ankle: 0.08, foot: 0.2,
  racket: 0.67, grip: 0.12, headLen: 0.135, headWid: 0.105,
};

export const NEUTRAL: Pose = {
  root: { x: 0, z: 0, h: 0.9, yaw: 0 },
  trunk: { pitch: 8, roll: 0, twist: 0 },
  feet: { l: [-0.22, 0.05, 0, -10], r: [0.22, 0.05, 0, 10] },
  rh: { hand: [0.12, -0.3, 0.35], elbow: [0.6, -0.5, -0.2] },
  lh: { hand: [-0.12, -0.32, 0.3], elbow: [-0.6, -0.5, -0.2] },
  racket: { dir: [0.1, 0.85, 0.5], face: 0 },
  head: { pitch: 0, yaw: 0 },
};

export interface Rig {
  /** COCO-17 keypoints in world coordinates. */
  kp: V3[];
  /** Toe points [left, right] (drawn as feet so toe direction is visible). */
  toes: [V3, V3];
  neck: V3;
  pelvis: V3;
  racket: { butt: V3; tip: V3; head: V3; rim: V3[] };
  /** Joint angles in degrees, for the read-outs. */
  angles: {
    rElbow: number; lElbow: number; rKnee: number; lKnee: number; trunkYaw: number; shoulderTilt: number;
    /** Hip–shoulder separation seen from above (deg, + = shoulders turned further than hips, either way). */
    hipShoulder: number;
    /** Spine lean from vertical (deg). */
    trunkLean: number;
  };
}

// ---------------------------------------------------------------- vector helpers
const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mul = (a: V3, s: number): V3 => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = (a: V3) => Math.hypot(a[0], a[1], a[2]);
const norm = (a: V3): V3 => {
  const l = len(a);
  return l > 1e-9 ? mul(a, 1 / l) : [0, 1, 0];
};
const rad = (d: number) => (d * Math.PI) / 180;
const deg = (r: number) => (r * 180) / Math.PI;
const angleAt = (a: V3, b: V3, c: V3) => deg(Math.acos(Math.max(-1, Math.min(1, dot(norm(sub(a, b)), norm(sub(c, b)))))));
export const vec = { add, sub, mul, dot, cross, len, norm };

/** Two-bone IK: joint position for a chain root→joint→end reaching `target`, bending towards `pole`. */
export function ik(root: V3, target: V3, l1: number, l2: number, pole: V3): [V3, V3] {
  const d0 = sub(target, root);
  const d = Math.min(Math.max(len(d0), Math.abs(l1 - l2) + 1e-4), l1 + l2 - 1e-4);
  const n = norm(d0);
  const a = (l1 * l1 - l2 * l2 + d * d) / (2 * d);
  const h = Math.sqrt(Math.max(0, l1 * l1 - a * a));
  let q = sub(pole, mul(n, dot(pole, n)));
  if (len(q) < 1e-6) q = Math.abs(n[1]) < 0.9 ? cross(n, [0, 1, 0]) : cross(n, [1, 0, 0]);
  q = norm(q);
  return [add(add(root, mul(n, a)), mul(q, h)), add(root, mul(n, d))];
}

interface Frame { r: V3; u: V3; f: V3 }
const yawFrame = (yawDeg: number): Frame => {
  const y = rad(yawDeg);
  return { f: [Math.sin(y), 0, Math.cos(y)], r: [Math.cos(y), 0, -Math.sin(y)], u: [0, 1, 0] };
};
const toWorld = (fr: Frame, v: V3): V3 => add(add(mul(fr.r, v[0]), mul(fr.u, v[1])), mul(fr.f, v[2]));

/** Signed angle (deg) between two vectors projected on the floor plane. */
function flatAngle(a: V3, b: V3): number {
  const d = Math.atan2(b[2], b[0]) - Math.atan2(a[2], a[0]);
  return deg(Math.atan2(Math.sin(d), Math.cos(d)));
}

export function solvePose(p: Pose): Rig {
  const B = BONES;
  const pf = yawFrame(p.root.yaw);
  const pelvis: V3 = [p.root.x, p.root.h, p.root.z];
  const hipL = add(pelvis, mul(pf.r, -B.pelvisHalf));
  const hipR = add(pelvis, mul(pf.r, B.pelvisHalf));

  // trunk frame: twist about up, then pitch about right, then roll about forward
  const ty = yawFrame(p.root.yaw + p.trunk.twist);
  const pc = Math.cos(rad(p.trunk.pitch)), ps = Math.sin(rad(p.trunk.pitch));
  const u1 = add(mul(ty.u, pc), mul(ty.f, ps));
  const f1 = sub(mul(ty.f, pc), mul(ty.u, ps));
  const rc = Math.cos(rad(p.trunk.roll)), rs = Math.sin(rad(p.trunk.roll));
  const u2 = add(mul(u1, rc), mul(ty.r, rs));
  const r2 = sub(mul(ty.r, rc), mul(u1, rs));
  const tf: Frame = { r: r2, u: u2, f: f1 };

  const neck = add(pelvis, mul(tf.u, B.spine));
  const shL = add(add(neck, mul(tf.r, -B.shoulderHalf)), mul(tf.u, -0.03));
  const shR = add(add(neck, mul(tf.r, B.shoulderHalf)), mul(tf.u, -0.03));

  // head: gaze frame from trunk frame
  const hy = rad(p.head.yaw), hp = rad(p.head.pitch);
  const hf0 = add(mul(tf.f, Math.cos(hy)), mul(tf.r, Math.sin(hy)));
  const hr = norm(cross(tf.u, hf0)); // right of gaze
  const hf = norm(add(mul(hf0, Math.cos(hp)), mul(tf.u, -Math.sin(hp))));
  const hu = norm(cross(hf, hr));
  const headC = add(neck, mul(tf.u, B.neck));
  const nose = add(headC, mul(hf, 0.1));
  const eyeL = add(add(headC, mul(hf, 0.085)), add(mul(hr, -0.035), mul(hu, 0.03)));
  const eyeR = add(add(headC, mul(hf, 0.085)), add(mul(hr, 0.035), mul(hu, 0.03)));
  const earL = add(headC, mul(hr, -0.075));
  const earR = add(headC, mul(hr, 0.075));

  // arms
  const [elR, wrR] = ik(shR, add(shR, toWorld(tf, p.rh.hand)), B.upperArm, B.forearm, toWorld(tf, p.rh.elbow));
  const [elL, wrL] = ik(shL, add(shL, toWorld(tf, p.lh.hand)), B.upperArm, B.forearm, toWorld(tf, p.lh.elbow));

  // legs
  const leg = (hip: V3, foot: Foot): [V3, V3, V3] => {
    const fy = foot[3] ?? p.root.yaw;
    const fd = yawFrame(fy).f;
    const ankle: V3 = [foot[0], B.ankle + foot[2], foot[1]];
    const [knee, ank] = ik(hip, ankle, B.thigh, B.shank, add(fd, [0, 0.15, 0]));
    // toe drops towards the floor when the heel lifts
    const toe = add(ank, add(mul(fd, B.foot * Math.cos(Math.min(1.1, foot[2] * 6))), [0, -B.ankle - foot[2] * 0.6, 0]));
    return [knee, ank, toe];
  };
  const [knL, anL, toeL] = leg(hipL, p.feet.l);
  const [knR, anR, toeR] = leg(hipR, p.feet.r);

  // racket from the right hand
  const dir = norm(toWorld(tf, p.racket.dir));
  let n0 = sub(tf.f, mul(dir, dot(tf.f, dir)));
  if (len(n0) < 1e-4) n0 = sub(tf.u, mul(dir, dot(tf.u, dir)));
  n0 = norm(n0);
  const side0 = cross(dir, n0);
  const fa = rad(p.racket.face);
  const side = add(mul(side0, Math.cos(fa)), mul(n0, Math.sin(fa)));
  const butt = add(wrR, mul(dir, -B.grip * 0.4));
  const headCtr = add(wrR, mul(dir, B.racket - B.grip - B.headLen));
  const tip = add(headCtr, mul(dir, B.headLen));
  const rim: V3[] = [];
  for (let i = 0; i < 16; i++) {
    const a = (i / 16) * Math.PI * 2;
    rim.push(add(headCtr, add(mul(dir, Math.cos(a) * B.headLen), mul(side, Math.sin(a) * B.headWid))));
  }

  const kp: V3[] = [nose, eyeL, eyeR, earL, earR, shL, shR, elL, elR, wrL, wrR, hipL, hipR, knL, knR, anL, anR];
  const trunkYaw = p.root.yaw + p.trunk.twist;
  return {
    kp, toes: [toeL, toeR], neck, pelvis,
    racket: { butt, tip, head: headCtr, rim },
    angles: {
      rElbow: angleAt(shR, elR, wrR), lElbow: angleAt(shL, elL, wrL),
      rKnee: angleAt(hipR, knR, anR), lKnee: angleAt(hipL, knL, anL),
      trunkYaw, shoulderTilt: deg(Math.asin(Math.max(-1, Math.min(1, (shL[1] - shR[1]) / (2 * B.shoulderHalf))))),
      hipShoulder: Math.abs(flatAngle(sub(hipR, hipL), sub(shR, shL))),
      trunkLean: deg(Math.acos(Math.max(-1, Math.min(1, tf.u[1])))),
    },
  };
}

// ---------------------------------------------------------------- keyframes

export interface Keyframe {
  t: number;
  /** Changes from the previous keyframe (the first one is applied to NEUTRAL). */
  pose: PosePatch;
}

export function mergePose(base: Pose, patch: PosePatch): Pose {
  const out = structuredClone(base) as Pose;
  for (const k of Object.keys(patch) as (keyof Pose)[]) Object.assign(out[k], patch[k]);
  return out;
}

/** Full poses for each keyframe (patches applied cumulatively). */
export function expandKeyframes(keys: Keyframe[]): { t: number; pose: Pose }[] {
  let cur = NEUTRAL;
  return keys.map((k) => {
    cur = mergePose(cur, k.pose);
    return { t: k.t, pose: cur };
  });
}

type Num = number | number[] | Record<string, unknown>;
// Catmull-Rom on every numeric leaf: keeps swings curved instead of piecewise-straight.
function cr(p0: number, p1: number, p2: number, p3: number, s: number) {
  const s2 = s * s, s3 = s2 * s;
  return 0.5 * (2 * p1 + (-p0 + p2) * s + (2 * p0 - 5 * p1 + 4 * p2 - p3) * s2 + (-p0 + 3 * p1 - 3 * p2 + p3) * s3);
}
function blend(a: Num, b: Num, c: Num, d: Num, s: number): Num {
  if (typeof b === "number") return cr(a as number, b, c as number, d as number, s);
  if (Array.isArray(b)) return b.map((v, i) => blend((a as number[])[i] ?? v, v, (c as number[])[i] ?? v, (d as number[])[i] ?? v, s) as number);
  const o: Record<string, unknown> = {};
  for (const k of Object.keys(b)) {
    const bb = (b as Record<string, Num>)[k];
    o[k] = blend((a as Record<string, Num>)[k] ?? bb, bb, (c as Record<string, Num>)[k] ?? bb, (d as Record<string, Num>)[k] ?? bb, s);
  }
  return o;
}

export function poseAt(frames: { t: number; pose: Pose }[], t: number): Pose {
  if (t <= frames[0].t) return frames[0].pose;
  const last = frames[frames.length - 1];
  if (t >= last.t) return last.pose;
  let i = 0;
  while (i < frames.length - 2 && frames[i + 1].t <= t) i++;
  const a = frames[Math.max(0, i - 1)], b = frames[i], c = frames[i + 1], d = frames[Math.min(frames.length - 1, i + 2)];
  const raw = (t - b.t) / (c.t - b.t);
  const s = raw * raw * (3 - 2 * raw) * 0.35 + raw * 0.65; // slight ease without stalling at each key
  return blend(a.pose as unknown as Num, b.pose as unknown as Num, c.pose as unknown as Num, d.pose as unknown as Num, s) as unknown as Pose;
}

// ---------------------------------------------------------------- shuttle

export interface ShuttlePath {
  /** Time of contact; the shuttle meets the racket head there. */
  contact: number;
  /** Where it comes from / goes to (world), and the apex height above the straight line. */
  from: V3; to: V3; arcIn: number; arcOut: number;
  /** Seconds of flight shown before / after contact. */
  inDur: number; outDur: number;
}

export function shuttleAt(path: ShuttlePath, contactPos: V3, t: number): V3 | null {
  const leg = (a: V3, b: V3, arc: number, s: number): V3 => {
    const p = add(a, mul(sub(b, a), s));
    return [p[0], p[1] + arc * 4 * s * (1 - s), p[2]];
  };
  if (t < path.contact - path.inDur || t > path.contact + path.outDur) return null;
  if (t <= path.contact) return leg(path.from, contactPos, path.arcIn, 1 - (path.contact - t) / path.inDur);
  return leg(contactPos, path.to, path.arcOut, (t - path.contact) / path.outDur);
}

// ---------------------------------------------------------------- projection

export interface Camera { yaw: number; pitch: number }
/** Orthographic view: returns [screen x, screen y (down), depth (+ = nearer the camera)]. */
export function project(cam: Camera, p: V3): V3 {
  const y = rad(cam.yaw), e = rad(cam.pitch);
  const right: V3 = [-Math.cos(y), 0, Math.sin(y)]; // world x is the player's right, so a camera facing them sees it on the left
  const back: V3 = [Math.sin(y), 0, Math.cos(y)]; // from the scene towards the camera
  const up: V3 = sub(mul([0, 1, 0], Math.cos(e)), mul(back, Math.sin(e)));
  const toCam = add(mul(back, Math.cos(e)), mul([0, 1, 0], Math.sin(e)));
  return [dot(p, right), -dot(p, up), dot(p, toCam)];
}
