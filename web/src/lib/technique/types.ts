import type { Camera, Keyframe, ShuttlePath } from "./rig";

export type JointName =
  | "nose" | "l_shoulder" | "r_shoulder" | "l_elbow" | "r_elbow" | "l_wrist" | "r_wrist"
  | "l_hip" | "r_hip" | "l_knee" | "r_knee" | "l_ankle" | "r_ankle" | "l_toe" | "r_toe" | "racket";

export interface Phase {
  from: number;
  to: number;
  name: string;
  /** What to watch in this phase (paraphrased from the coach's teaching). */
  cue: string;
  /** Joints to ring while the phase plays. */
  joints?: JointName[];
}

export type DemoGroup = "后场击球" | "网前" | "中场与防守" | "步法" | "双打";

export interface TechniqueDemo {
  id: string;
  name: string;
  group: DemoGroup;
  /** One-line point of the demo. */
  summary: string;
  /** Taxonomy stroke / aspect tags (knowledge/coaching/taxonomy.json), used to link report advice to demos. */
  strokes: string[];
  aspects: string[];
  /** Episodes this demo illustrates: Bilibili id + short label (note id is `liyuxuan-bili-<bv>`). */
  sources: { bv: string; label: string }[];
  /** Common mistakes to compare against, shown under the player. */
  mistakes: string[];
  keys: Keyframe[];
  phases: Phase[];
  shuttle?: ShuttlePath;
  camera?: Camera;
  /** Scene centre and visible size in metres. */
  view?: { cx: number; cy: number; cz: number; size: number };
}
