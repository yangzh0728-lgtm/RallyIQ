// Technique demos distilled from Li Yuxuan's Bilibili teaching (knowledge/coaching/notes/liyuxuan).
// Poses are hand-authored keyframes for a right-handed player; see rig.ts for the controls.
// Cues are paraphrased from the notes, not quotes.

import type { PosePatch } from "./rig";
import type { TechniqueDemo } from "./types";

const src = (bv: string, label: string) => ({ bv, label });

/** Ready stance facing the net, racket in front of the chest. */
const READY: PosePatch = {
  root: { x: 0, z: 0, h: 0.82, yaw: 0 },
  trunk: { pitch: 15, roll: 0, twist: 0 },
  feet: { l: [-0.28, 0, 0, -15], r: [0.28, 0.05, 0, 15] },
  rh: { hand: [0.12, -0.08, 0.4], elbow: [0.7, -0.5, -0.2] },
  lh: { hand: [-0.15, -0.12, 0.35], elbow: [-0.7, -0.5, -0.2] },
  racket: { dir: [0.15, 0.8, 0.6], face: 0 },
  head: { pitch: 0, yaw: 0 },
};
/** Side-on overhead preparation (weight on the right leg, right side low, left hand up). */
const OVERHEAD_SET: PosePatch = {
  root: { x: 0, z: -0.12, h: 0.9, yaw: 90 },
  trunk: { pitch: -8, roll: 14, twist: 12 },
  feet: { l: [0.02, 0.32, 0, 40], r: [0.0, -0.36, 0, 60] },
  rh: { hand: [0.28, 0.28, 0.02], elbow: [1, -0.15, 0] },
  lh: { hand: [-0.12, 0.52, 0.2], elbow: [-1, 0, 0.3] },
  racket: { dir: [0.15, 1, -0.25], face: -70 },
  head: { pitch: -35, yaw: -25 },
};

const overheadClear: TechniqueDemo = {
  id: "forehand-overhead",
  name: "正手后场击球：转换重心 + 内旋鞭打",
  group: "后场击球",
  summary: "侧身架拍、右边压左边起，重心从右腿换到左腿，左肩下拉带出转体，舒展中转小臂内旋，右腿随之前摆。",
  strokes: ["clear", "smash", "drop"],
  aspects: ["technique"],
  sources: [
    { bv: "BV18xYm6iEEW", label: "转换重心（右压左起）" },
    { bv: "BV1AtD3BhE3j", label: "握法与内旋发力" },
    { bv: "BV1nf1pzcEE2", label: "确认步与后躺" },
  ],
  mistakes: [
    "只做往后转的转体，没有一高一低（右压左起）。",
    "左肩提前放开、含胸，结果切球。",
    "手脚顺拐往前送，重心没有从右腿换到左腿。",
    "击球瞬间握死球拍，内旋还没做完就抓紧。",
  ],
  camera: { yaw: 135, pitch: 10 },
  view: { cx: 0, cy: 1.05, cz: 0.1, size: 2.9 },
  keys: [
    { t: 0, pose: OVERHEAD_SET },
    {
      t: 0.45,
      pose: {
        root: { x: 0, z: -0.16, h: 0.86, yaw: 92 },
        trunk: { pitch: -16, roll: 22, twist: 22 },
        rh: { hand: [0.12, 0.2, -0.16], elbow: [0.5, 1, 0] },
        lh: { hand: [-0.2, 0.4, 0.3], elbow: [-1, 0, 0.2] },
        racket: { dir: [0.15, -1, -0.45], face: -90 },
      },
    },
    {
      t: 0.62,
      pose: {
        root: { x: 0.02, z: -0.04, h: 0.88, yaw: 60 },
        trunk: { pitch: -6, roll: 8, twist: 6 },
        feet: { r: [0.0, -0.36, 0.04, 60] },
        rh: { hand: [0.12, 0.42, -0.02], elbow: [0.5, 1, 0.4] },
        lh: { hand: [-0.08, -0.22, 0.22], elbow: [-1, -0.2, -0.3] },
        racket: { dir: [0.1, -0.5, -1], face: -100 },
        head: { pitch: -40, yaw: -10 },
      },
    },
    {
      t: 0.72,
      pose: {
        root: { x: 0.04, z: 0.04, h: 0.9, yaw: 30 },
        trunk: { pitch: 2, roll: -6, twist: -4 },
        feet: { r: [0.02, -0.3, 0.1, 50] },
        rh: { hand: [0.12, 0.62, 0.1], elbow: [0.4, 0.2, -1] },
        lh: { hand: [-0.02, -0.4, 0.1], elbow: [-1, 0, -0.5] },
        racket: { dir: [0.05, 1, 0.3], face: 0 },
        head: { pitch: -35, yaw: 0 },
      },
    },
    {
      t: 0.95,
      pose: {
        root: { x: 0.06, z: 0.2, h: 0.86, yaw: 0 },
        trunk: { pitch: 22, roll: -4, twist: -12 },
        feet: { l: [-0.12, 0.3, 0.02, 20], r: [0.16, 0.42, 0.06, 10] },
        rh: { hand: [-0.36, -0.3, 0.32], elbow: [0.3, -0.2, 1] },
        lh: { hand: [-0.05, -0.32, -0.15], elbow: [-1, 0, -0.4] },
        racket: { dir: [-0.6, -0.75, 0.3], face: -160 },
        head: { pitch: 5, yaw: 0 },
      },
    },
    {
      t: 1.35,
      pose: {
        root: { x: 0.04, z: 0.28, h: 0.88, yaw: 5 },
        trunk: { pitch: 10, roll: 0, twist: 0 },
        feet: { l: [-0.2, 0.28, 0, -5], r: [0.22, 0.46, 0, 15] },
        rh: { hand: [0.1, -0.25, 0.38], elbow: [0.6, -0.5, -0.2] },
        lh: { hand: [-0.14, -0.3, 0.3], elbow: [-0.6, -0.5, -0.2] },
        racket: { dir: [0.1, 0.8, 0.6], face: 0 },
      },
    },
  ],
  phases: [
    { from: 0, to: 0.45, name: "侧身架拍", cue: "侧身，重心压在右腿；右边压低、左边抬高（右压左起），左手举起指球，抬头看球。", joints: ["r_ankle", "l_wrist", "r_shoulder"] },
    { from: 0.45, to: 0.62, name: "展肩引拍", cue: "挺胸展肩，上肘、小臂和手腕自然后倒；左肩不要提前放开。", joints: ["r_elbow", "l_shoulder"] },
    { from: 0.62, to: 0.72, name: "转换重心", cue: "左手往左后下方拉、压左肩，重心从右腿挪到左腿，带出转体；肘先往上走。", joints: ["l_wrist", "l_ankle", "r_elbow"] },
    { from: 0.72, to: 0.82, name: "舒展内旋击球", cue: "手臂向上舒展的过程中转小臂内旋，拍面在最高点前转正击球；内旋推完才抓紧。", joints: ["r_wrist", "racket"] },
    { from: 0.82, to: 1.35, name: "随挥回动", cue: "拍子顺势收到身体左下方，右腿随重心方向自然前摆落地，准备回动。", joints: ["r_ankle", "r_knee"] },
  ],
  shuttle: { contact: 0.72, from: [0.6, 3.6, 4.5], to: [0.3, 2.6, 7.5], arcIn: 1.2, arcOut: 1.4, inDur: 0.55, outDur: 0.5 },
};


const fastSmash: TechniqueDemo = {
  id: "fast-smash",
  name: "霸王杀 / 断腕杀：短引拍快杀",
  group: "后场击球",
  summary: "尽早架拍瞄球、不画圈；顶腰后仰拉出反弓制造空间；小臂不后倒、只倒一点手腕的短引拍，但肩肘腕指的传力一个不少。",
  strokes: ["smash", "jump_smash"],
  aspects: ["technique", "deception"],
  sources: [src("BV1oZgE6rEBq", "霸王杀的秘诀"), src("BV1xQfwBaEZL", "林丹断腕杀"), src("BV1SwcWzAExP", "杀尖与杀远")],
  mistakes: [
    "把“挤”理解成肩膀往下盖，伤肩又切球。",
    "杀对角时先夹住再绕圈，多了多余动作。",
    "每个球都高架拍，退得不够远时空间不够只能吊。",
  ],
  camera: { yaw: 135, pitch: 10 },
  view: { cx: 0, cy: 1.05, cz: 0.1, size: 2.9 },
  keys: [
    { t: 0, pose: { ...OVERHEAD_SET, rh: { hand: [0.24, 0.4, 0.08], elbow: [1, 0.15, 0] }, racket: { dir: [0.05, 1, 0.1], face: -60 }, head: { pitch: -40, yaw: -20 } } },
    {
      t: 0.3,
      pose: {
        root: { x: 0, z: -0.16, h: 0.88, yaw: 92 },
        trunk: { pitch: -20, roll: 18, twist: 16 },
        rh: { hand: [0.22, 0.38, 0.0], elbow: [1, 0.3, 0] },
        lh: { hand: [-0.25, 0.18, 0.35], elbow: [-1, 0, 0.2] },
        racket: { dir: [0.1, 0.35, -1], face: -90 },
      },
    },
    {
      t: 0.46,
      pose: {
        root: { x: 0.03, z: 0.0, h: 0.9, yaw: 35 },
        trunk: { pitch: 8, roll: -6, twist: -2 },
        feet: { r: [0.0, -0.3, 0.12, 50] },
        rh: { hand: [0.1, 0.55, 0.25], elbow: [0.4, 0.2, -1] },
        lh: { hand: [-0.02, -0.4, 0.1], elbow: [-1, 0, -0.5] },
        racket: { dir: [0, 0.7, 0.75], face: 0 },
        head: { pitch: -20, yaw: 0 },
      },
    },
    {
      t: 0.72,
      pose: {
        root: { x: 0.05, z: 0.12, h: 0.85, yaw: 5 },
        trunk: { pitch: 28, roll: 0, twist: -10 },
        feet: { l: [-0.05, 0.3, 0, 30], r: [0.15, 0.05, 0.25, 20] },
        rh: { hand: [-0.25, -0.35, 0.3], elbow: [0.3, -0.2, 1] },
        lh: { hand: [-0.05, -0.3, -0.12], elbow: [-1, 0, -0.4] },
        racket: { dir: [-0.4, -0.85, 0.3], face: -150 },
        head: { pitch: 10, yaw: 0 },
      },
    },
    {
      t: 1.05,
      pose: {
        root: { x: 0.04, z: 0.3, h: 0.85, yaw: 0 },
        trunk: { pitch: 15, roll: 0, twist: 0 },
        feet: { l: [-0.15, 0.25, 0.02, 10], r: [0.2, 0.45, 0, 10] },
        rh: { hand: [0.1, -0.2, 0.38], elbow: [0.6, -0.5, -0.2] },
        lh: { hand: [-0.14, -0.3, 0.3], elbow: [-0.6, -0.5, -0.2] },
        racket: { dir: [0.1, 0.8, 0.6], face: 0 },
        head: { pitch: 0 },
      },
    },
  ],
  phases: [
    { from: 0, to: 0.3, name: "早架拍瞄球", cue: "退到位就架好拍、肘早到位，朝出球方向架拍瞄球，不画圈。", joints: ["r_elbow", "l_wrist"] },
    { from: 0.3, to: 0.4, name: "顶腰反弓", cue: "顶腰后仰离开球，左手往下拉出反弓，给挥拍留出空间。", joints: ["l_hip", "l_wrist"] },
    { from: 0.4, to: 0.52, name: "短引拍 + 内旋推平", cue: "小臂不后倒，只倒一点手腕；重心从右腿换到左腿，舒展中转小臂翻腕往下推平，接近球前放松、推完再抓紧。", joints: ["r_wrist", "racket"] },
    { from: 0.52, to: 1.05, name: "自然下放", cue: "手臂自然下放，不用肩往下压；右腿悬空随重心前摆，杀完直接准备上网。", joints: ["r_ankle"] },
  ],
  shuttle: { contact: 0.46, from: [0.5, 4, 4], to: [0.2, 0.15, 6], arcIn: 1, arcOut: 0.1, inDur: 0.5, outDur: 0.35 },
};

const smashToNet: TechniqueDemo = {
  id: "smash-to-net",
  name: "杀上网衔接：不并步，抬右腿直接冲",
  group: "步法",
  summary: "杀球击球瞬间左脚前脚掌往后点地，抬右腿让身体顺势前倒，直接朝杀球方向跑；最后的弓箭步前腿伸直绷脚踝落地、后腿收回刹车。",
  strokes: ["smash", "net_kill", "net_shot"],
  aspects: ["footwork", "split_step"],
  sources: [src("BV1ztPAzvEm2", "杀上网衔接"), src("BV18xxw6WEzd", "快速步")],
  mistakes: [
    "杀完先并一步再交叉跑，追不上对手的挡网。",
    "杀球时重心提前压在前面，后面没有力量往前推。",
    "弓箭步落地先屈膝或放松脚踝，容易摔、伤膝或崴脚。",
  ],
  camera: { yaw: 100, pitch: 10 },
  view: { cx: 0, cy: 0.95, cz: 1.0, size: 4.2 },
  keys: [
    { t: 0, pose: OVERHEAD_SET },
    {
      t: 0.25,
      pose: {
        root: { x: 0.03, z: 0.02, h: 0.9, yaw: 30 },
        trunk: { pitch: 4, roll: -6, twist: -4 },
        feet: { l: [0.02, 0.22, 0.03, 30], r: [0.02, -0.3, 0.12, 50] },
        rh: { hand: [0.1, 0.58, 0.18], elbow: [0.4, 0.2, -1] },
        lh: { hand: [-0.02, -0.4, 0.1], elbow: [-1, 0, -0.5] },
        racket: { dir: [0, 0.75, 0.65], face: 0 },
        head: { pitch: -25, yaw: 0 },
      },
    },
    {
      t: 0.45,
      pose: {
        root: { x: 0.04, z: 0.45, h: 0.86, yaw: 0 },
        trunk: { pitch: 25, roll: 0, twist: 0 },
        feet: { l: [-0.05, 0.2, 0.08, 10], r: [0.12, 0.75, 0, 0] },
        rh: { hand: [0.12, -0.1, 0.4], elbow: [0.6, -0.5, -0.2] },
        lh: { hand: [-0.15, -0.25, 0.25], elbow: [-0.6, -0.5, -0.2] },
        racket: { dir: [0.15, 0.6, 0.8], face: 0 },
        head: { pitch: 5, yaw: 0 },
      },
    },
    { t: 0.62, pose: { root: { x: 0, z: 1.1, h: 0.84, yaw: 0 }, feet: { l: [-0.12, 1.35, 0, -10], r: [0.12, 0.75, 0.1, 0] } } },
    {
      t: 0.85,
      pose: {
        root: { x: 0.05, z: 1.65, h: 0.62, yaw: -5 },
        trunk: { pitch: 28, roll: 0, twist: 0 },
        feet: { l: [-0.12, 1.25, 0.06, -30], r: [0.2, 2.25, 0, 0] },
        rh: { hand: [0.05, 0.05, 0.55], elbow: [0.7, -0.3, -0.3] },
        lh: { hand: [-0.1, -0.15, -0.45], elbow: [-0.7, -0.2, 0.3] },
        racket: { dir: [0, 0.35, 1], face: 10 },
      },
    },
    { t: 1.15, pose: { root: { x: 0.05, z: 1.7, h: 0.64, yaw: -5 }, feet: { l: [-0.12, 1.4, 0.03, -30] } } },
  ],
  phases: [
    { from: 0, to: 0.3, name: "杀球击球", cue: "确认步拉弓，引拍时转换重心；击球瞬间左脚前脚掌往后点地撑住。", joints: ["l_toe", "racket"] },
    { from: 0.3, to: 0.5, name: "抬右腿直接前冲", cue: "不要先并步：抬右腿发力，身体顺势前倒，右脚直接朝杀球方向落地。", joints: ["r_knee", "r_ankle"] },
    { from: 0.5, to: 0.75, name: "快速上网", cue: "顺着冲劲继续跑，步子小而快，提早准备好拍子。", joints: ["l_ankle"] },
    { from: 0.75, to: 1.15, name: "弓箭步刹车", cue: "前腿伸直、绷住脚踝落地，后腿收回帮助刹车；左手往后拉保持平衡。", joints: ["r_knee", "r_ankle", "l_wrist"] },
  ],
  shuttle: { contact: 0.25, from: [0.5, 4, 4.2], to: [0.2, 0.15, 6.5], arcIn: 1, arcOut: 0.1, inDur: 0.45, outDur: 0.35 },
};

const sliceDrop: TechniqueDemo = {
  id: "slice-drop",
  name: "正手滑板吊直线：和杀球一样的准备",
  group: "后场击球",
  summary: "架拍和杀球一模一样（一致性），小引拍、手指放松；手往外伸、球放在手臂里侧，保持倒腕转小臂由食指带拍，拍面平或略朝上摩擦，肘往上往外绕。",
  strokes: ["slice", "drop"],
  aspects: ["technique", "deception"],
  sources: [src("BV1Z34WzjEQT", "正手滑板吊直线"), src("BV1VB7B6kE4R", "一致性"), src("BV1iFGC6LEA9", "头顶劈直线")],
  mistakes: [
    "吊直线靠碰过去，球慢且没有隐蔽性。",
    "先碰到球再做滑板动作，等于白做。",
    "怕失误改成劈直线，挥拍轨迹暴露方向。",
  ],
  camera: { yaw: 135, pitch: 10 },
  view: { cx: 0, cy: 1.05, cz: 0.1, size: 2.9 },
  keys: [
    { t: 0, pose: OVERHEAD_SET },
    {
      t: 0.4,
      pose: {
        root: { x: 0, z: -0.15, h: 0.87, yaw: 92 },
        trunk: { pitch: -12, roll: 18, twist: 18 },
        rh: { hand: [0.18, 0.24, -0.1], elbow: [0.6, 0.8, 0.1] },
        lh: { hand: [-0.2, 0.38, 0.3], elbow: [-1, 0, 0.2] },
        racket: { dir: [0.15, -0.6, -0.8], face: -90 },
      },
    },
    {
      t: 0.58,
      pose: {
        root: { x: 0.02, z: -0.05, h: 0.89, yaw: 55 },
        trunk: { pitch: -2, roll: 4, twist: 2 },
        rh: { hand: [0.28, 0.5, 0.06], elbow: [0.6, 0.4, -0.6] },
        lh: { hand: [-0.08, -0.25, 0.2], elbow: [-1, -0.2, -0.3] },
        racket: { dir: [0.3, 0.6, -0.6], face: -70 },
        head: { pitch: -38, yaw: -5 },
      },
    },
    {
      t: 0.66,
      pose: {
        root: { x: 0.03, z: 0.0, h: 0.9, yaw: 45 },
        trunk: { pitch: 2, roll: 0, twist: 0 },
        feet: { r: [0.0, -0.32, 0.06, 55] },
        rh: { hand: [0.26, 0.56, 0.14], elbow: [0.6, 0.3, -0.8] },
        racket: { dir: [0.2, 0.95, 0.2], face: -45 },
      },
    },
    {
      t: 0.92,
      pose: {
        root: { x: 0.04, z: 0.08, h: 0.88, yaw: 25 },
        trunk: { pitch: 12, roll: -2, twist: -6 },
        feet: { r: [0.05, -0.15, 0.05, 40] },
        rh: { hand: [-0.05, 0.18, 0.45], elbow: [0.8, 0.6, 0] },
        lh: { hand: [-0.08, -0.32, -0.05], elbow: [-1, 0, -0.3] },
        racket: { dir: [-0.6, 0.1, 0.8], face: -70 },
        head: { pitch: -5, yaw: 0 },
      },
    },
    { t: 1.3, pose: { ...READY, root: { x: 0.04, z: 0.15, h: 0.84, yaw: 5 }, feet: { l: [-0.2, 0.2, 0, -5], r: [0.25, 0.1, 0, 20] } } },
  ],
  phases: [
    { from: 0, to: 0.4, name: "和杀球一样架拍", cue: "展肩架拍、拍略低，准备动作和杀球、高远完全一致，对手看不出你要吊。", joints: ["r_elbow", "l_wrist"] },
    { from: 0.4, to: 0.58, name: "小引拍，手指放松", cue: "左肘下放、上肘转身，引拍幅度小；整个过程手指放松。", joints: ["r_wrist", "l_elbow"] },
    { from: 0.58, to: 0.7, name: "手往外伸，球在里侧", cue: "手往外伸，让球落在手臂里侧；保持倒腕、转小臂，食指往左推，拍面平或略朝上摩擦球。", joints: ["r_wrist", "racket"] },
    { from: 0.7, to: 1.3, name: "肘往上往外绕", cue: "随挥时拍子往左前方走，肘往上、往外绕，不是往下砍。", joints: ["r_elbow"] },
  ],
  shuttle: { contact: 0.66, from: [0.6, 3.6, 4.5], to: [0.6, 0.4, 4.2], arcIn: 1.2, arcOut: 0.35, inDur: 0.55, outDur: 0.7 },
};

const passiveForehand: TechniqueDemo = {
  id: "passive-forehand",
  name: "正手底线被动球：后交叉扭腰借力",
  group: "后场击球",
  summary: "被推到正手底线时用后交叉步追平球，上半身挺胸往后往下扭；球开始下落才抬右腿让身体后倒、扭转加大，左手往后一拉把上半身转回来甩拍，右腿后撤落地。",
  strokes: ["clear", "drive", "defense"],
  aspects: ["technique", "footwork"],
  sources: [src("BV1Ty1pzrEAa", "正手被动抽球"), src("BV13uzDBoEeY", "被压后场两点：重过渡")],
  mistakes: [
    "被动时用并步启动，两步之后球还在身后。",
    "肩膀是平的、同手同脚往后走，没有转换重心。",
    "过早抬右腿，人先倒下，击球空间和时机都不对。",
    "含胸弯腰去扭，失去拉扯感。",
  ],
  camera: { yaw: 70, pitch: 18 },
  view: { cx: 0.35, cy: 0.95, cz: -0.6, size: 3.6 },
  keys: [
    { t: 0, pose: READY },
    {
      t: 0.25,
      pose: {
        root: { x: 0.2, z: -0.25, h: 0.84, yaw: 120 },
        trunk: { pitch: 5, roll: 0, twist: 10 },
        feet: { l: [-0.1, 0.1, 0.06, 80], r: [0.45, -0.35, 0, 125] },
        rh: { hand: [0.25, 0.05, 0.15], elbow: [1, -0.3, 0] },
        lh: { hand: [-0.2, 0.0, 0.35], elbow: [-1, -0.3, 0] },
        racket: { dir: [0.2, 0.9, -0.2], face: -40 },
        head: { pitch: -15, yaw: 20 },
      },
    },
    {
      t: 0.5,
      pose: {
        root: { x: 0.48, z: -0.65, h: 0.85, yaw: 100 },
        trunk: { pitch: -10, roll: 10, twist: 40 },
        feet: { l: [0.5, -0.95, 0, 115], r: [0.45, -0.35, 0.06, 110] },
        rh: { hand: [0.32, 0.15, -0.05], elbow: [1, -0.2, 0] },
        lh: { hand: [-0.25, 0.15, 0.35], elbow: [-1, 0, 0] },
        racket: { dir: [0.2, 0.8, -0.5], face: -60 },
        head: { pitch: -30, yaw: -10 },
      },
    },
    {
      t: 0.72,
      pose: {
        root: { x: 0.62, z: -1.0, h: 0.88, yaw: 95 },
        trunk: { pitch: -22, roll: 15, twist: 45 },
        feet: { l: [0.6, -1.15, 0, 115], r: [0.6, -0.55, 0.3, 110] },
        rh: { hand: [0.18, 0.12, -0.22], elbow: [0.6, 0.8, 0] },
        lh: { hand: [-0.3, 0.1, 0.35], elbow: [-1, 0, 0] },
        racket: { dir: [0.1, -1, -0.4], face: -90 },
      },
    },
    {
      t: 0.85,
      pose: {
        root: { x: 0.66, z: -1.1, h: 0.88, yaw: 85 },
        trunk: { pitch: -12, roll: 0, twist: 0 },
        feet: { r: [0.72, -1.3, 0.12, 90] },
        rh: { hand: [0.5, 0.3, 0.12], elbow: [0.3, 0.3, -1] },
        lh: { hand: [-0.35, 0.0, -0.2], elbow: [-1, 0, 0.3] },
        racket: { dir: [0.6, 0.75, 0.2], face: 0 },
        head: { pitch: -25, yaw: 10 },
      },
    },
    {
      t: 1.2,
      pose: {
        root: { x: 0.72, z: -1.25, h: 0.8, yaw: 60 },
        trunk: { pitch: 5, roll: 0, twist: -20 },
        feet: { r: [0.85, -1.55, 0, 120] },
        rh: { hand: [-0.25, -0.2, 0.3], elbow: [0.3, -0.2, 1] },
        lh: { hand: [-0.2, -0.3, -0.1], elbow: [-1, 0, 0] },
        racket: { dir: [-0.6, -0.7, 0.3], face: -150 },
        head: { pitch: 0, yaw: 0 },
      },
    },
  ],
  phases: [
    { from: 0, to: 0.25, name: "判断被动、转身启动", cue: "球推到正手底线、已经要过身时，不用并步，直接转身准备后交叉。", joints: ["r_ankle"] },
    { from: 0.25, to: 0.55, name: "后交叉 + 扭腰", cue: "左脚从后面交叉追平球；挺胸展肩，上半身往后往下扭，右腿往前往里勾，形成上下身拉扯。", joints: ["l_ankle", "l_shoulder", "r_knee"] },
    { from: 0.55, to: 0.78, name: "球落才抬右腿", cue: "球开始下落、要击球时才瞬间抬右腿，身体后倒、扭转更大，重心落在左腿。", joints: ["r_knee", "l_ankle"] },
    { from: 0.78, to: 0.9, name: "左手一拉甩拍", cue: "左手往后一拉，上半身转回来；肘往外抬横向舒展，再内旋甩拍，不靠腰硬转。", joints: ["l_wrist", "r_elbow", "racket"] },
    { from: 0.9, to: 1.2, name: "右腿后撤落地", cue: "右腿顺势后撤落地；身体朝后时用弓箭步回动，不太被动时前脚掌落地。", joints: ["r_ankle"] },
  ],
  shuttle: { contact: 0.85, from: [-0.6, 2.6, 3.0], to: [-0.6, 3.0, 8.0], arcIn: 0.9, arcOut: 2.2, inDur: 0.7, outDur: 0.55 },
};

const backhandClear: TechniqueDemo = {
  id: "backhand-clear",
  name: "反手高远球：侧棱握拍 + 外旋鞭打",
  group: "后场击球",
  summary: "拇指顶侧棱、球在身前或身侧打；重心先压在左腿，右腿前迈落地的同时，肘往上带、拇指上推接小臂外旋，摆平过程中击球后压腕送出。",
  strokes: ["backhand_clear"],
  aspects: ["technique", "grip", "footwork"],
  sources: [src("BV1dJBnBCEjs", "反手高远球"), src("BV1LJR2BtEn5", "握法是为了拍面")],
  mistakes: [
    "拇指顶宽面往后打，切球、发不上力甚至网球肘。",
    "击球前把拇指从侧棱换到宽面，被迫跑过球在背后打。",
    "以为必须背对网在身后击球，总觉得步法来不及。",
  ],
  camera: { yaw: 300, pitch: 12 },
  view: { cx: -0.35, cy: 1.05, cz: -0.5, size: 3.2 },
  keys: [
    { t: 0, pose: READY },
    {
      t: 0.3,
      pose: {
        root: { x: -0.3, z: -0.5, h: 0.84, yaw: 215 },
        trunk: { pitch: 12, roll: 0, twist: 0 },
        feet: { l: [-0.1, -0.2, 0.0, 200], r: [-0.35, -0.65, 0.12, 215] },
        rh: { hand: [-0.22, -0.08, 0.2], elbow: [0.2, 0.5, 1] },
        lh: { hand: [-0.2, -0.3, 0.05], elbow: [-1, -0.3, 0] },
        racket: { dir: [-0.1, -1, 0.2], face: 180 },
        head: { pitch: -25, yaw: 0 },
      },
    },
    {
      t: 0.52,
      pose: {
        root: { x: -0.45, z: -0.75, h: 0.8, yaw: 215 },
        trunk: { pitch: 5, roll: -5, twist: 0 },
        feet: { r: [-0.6, -1.05, 0.04, 215] },
        rh: { hand: [0.0, 0.15, 0.28], elbow: [0, 1, 0.6] },
        racket: { dir: [-0.2, -0.6, -0.8], face: 180 },
        head: { pitch: -35 },
      },
    },
    {
      t: 0.64,
      pose: {
        root: { x: -0.5, z: -0.82, h: 0.82, yaw: 210 },
        trunk: { pitch: 0, roll: -8, twist: 0 },
        feet: { r: [-0.62, -1.1, 0, 215] },
        rh: { hand: [0.12, 0.5, 0.25], elbow: [0, 0.4, 1] },
        racket: { dir: [0.2, 0.9, 0.4], face: 160 },
      },
    },
    {
      t: 0.82,
      pose: {
        rh: { hand: [0.25, 0.35, 0.35], elbow: [0, 0.3, 1] },
        racket: { dir: [0.6, 0.2, 0.75], face: 120 },
        head: { pitch: -10 },
      },
    },
    {
      t: 1.2,
      pose: {
        root: { x: -0.4, z: -0.65, h: 0.84, yaw: 120 },
        trunk: { pitch: 10, roll: 0, twist: 0 },
        feet: { l: [-0.15, -0.3, 0, 90], r: [-0.55, -0.9, 0, 150] },
        rh: { hand: [0.12, -0.08, 0.4], elbow: [0.7, -0.5, -0.2] },
        racket: { dir: [0.15, 0.8, 0.6], face: 0 },
        head: { pitch: 0 },
      },
    },
  ],
  phases: [
    { from: 0, to: 0.3, name: "转身侧棱握拍", cue: "背转向反手后场，拇指顶住拍柄侧棱（或斜棱），后三指夹住；看着球。", joints: ["r_wrist", "r_elbow"] },
    { from: 0.3, to: 0.55, name: "立腕、肘朝球上抬", cue: "重心先压在左腿；立腕往后翻，肘尖朝球往上带，手和拍保持在身体前方。", joints: ["r_elbow", "l_ankle"] },
    { from: 0.55, to: 0.7, name: "落地外旋击球", cue: "右腿前迈落地的同时拇指往上推、小臂外旋，在拍子摆平的过程中击球，球在身前或身侧。", joints: ["r_ankle", "r_wrist", "racket"] },
    { from: 0.7, to: 1.2, name: "压腕送出、转身回位", cue: "继续推送，拇指食指一推、后三指一夹压腕；打完转身面向球网回位。", joints: ["r_wrist"] },
  ],
  shuttle: { contact: 0.64, from: [0.6, 3.2, 3.4], to: [0.3, 3.0, 8.5], arcIn: 1.1, arcOut: 2.0, inDur: 0.55, outDur: 0.6 },
};

const backhandDrive: TechniqueDemo = {
  id: "backhand-low-drive",
  name: "反手被动低点平抽（陶菲克式）",
  group: "中场与防守",
  summary: "球过身时换斜面握法；低架拍、肘尖朝球；抬右腿时左手后拉、肩先过球，弓箭步脚尖略朝后、弯腿平行迈出，落地瞬间推拇指转臂外旋，横向 45 度抽出。",
  strokes: ["drive", "defense"],
  aspects: ["technique", "grip", "footwork"],
  sources: [src("BV1EEga62EMt", "陶菲克被动反手低点平抽")],
  mistakes: [
    "仍用拇指顶宽面，球过身后拍面朝外、肘部疼。",
    "在高点抢平抽，肘朝上变成平高球。",
    "拍子竖直击球，球往上飘或切球减速。",
  ],
  camera: { yaw: 200, pitch: 14 },
  view: { cx: -0.5, cy: 0.85, cz: 0, size: 3.0 },
  keys: [
    { t: 0, pose: READY },
    {
      t: 0.25,
      pose: {
        root: { x: -0.25, z: 0, h: 0.8, yaw: -75 },
        trunk: { pitch: 12, roll: 0, twist: -10 },
        feet: { l: [-0.3, 0.0, 0, -60], r: [0.05, 0.05, 0.18, -40] },
        rh: { hand: [-0.12, -0.15, 0.25], elbow: [0.3, 0.2, 1] },
        lh: { hand: [-0.3, -0.1, -0.2], elbow: [-1, 0, 0] },
        racket: { dir: [0.0, 0.5, -0.85], face: 180 },
        head: { pitch: 5, yaw: -15 },
      },
    },
    {
      t: 0.45,
      pose: {
        root: { x: -0.6, z: -0.05, h: 0.66, yaw: -100 },
        trunk: { pitch: 15, roll: 0, twist: -15 },
        feet: { l: [-0.15, 0.05, 0.05, -40], r: [-1.0, -0.15, 0, -125] },
        rh: { hand: [-0.05, -0.2, 0.25], elbow: [0, 0.2, 1] },
        lh: { hand: [-0.3, -0.15, -0.25], elbow: [-1, 0, 0] },
        racket: { dir: [0, 0.4, -0.9], face: 180 },
      },
    },
    { t: 0.55, pose: { rh: { hand: [0.0, -0.15, 0.5], elbow: [0, 0.2, 1] }, racket: { dir: [0.1, 0.0, 1], face: 160 } } },
    { t: 0.75, pose: { rh: { hand: [0.2, -0.1, 0.45], elbow: [0.3, 0.2, 1] }, racket: { dir: [0.8, 0.1, 0.55], face: 120 } } },
    { t: 1.15, pose: { ...READY, root: { x: -0.3, z: 0, h: 0.8, yaw: -20 }, feet: { l: [-0.55, 0.0, 0, -30], r: [-0.05, 0.05, 0, 0] } } },
  ],
  phases: [
    { from: 0, to: 0.25, name: "换握法、低架拍", cue: "从拇指顶宽面换到斜面；在胸到肋骨的高度立拍，离开球，肘尖朝向来球。", joints: ["r_elbow", "r_wrist"] },
    { from: 0.25, to: 0.45, name: "抬右腿转身", cue: "抬右腿时左手往后拉，让肩先过球，左手不要放。", joints: ["l_wrist", "l_shoulder"] },
    { from: 0.45, to: 0.6, name: "弓箭步落地外旋", cue: "弯腿平行迈出、脚尖略朝后、脚跟过球；落地瞬间边推拇指边转臂带腕外旋。", joints: ["r_ankle", "r_toe", "racket"] },
    { from: 0.6, to: 1.15, name: "横向 45 度抽出", cue: "在网带高度横向 45 度抽，拍子不要竖直；打完推回中位。", joints: ["r_wrist"] },
  ],
  shuttle: { contact: 0.55, from: [0.6, 1.4, 3.5], to: [0.2, 1.65, 6.5], arcIn: 0.15, arcOut: 0.25, inDur: 0.45, outDur: 0.45 },
};

const NET_LUNGE: PosePatch = {
  root: { x: 0.05, z: 0.95, h: 0.66, yaw: -5 },
  trunk: { pitch: 22, roll: 0, twist: 0 },
  feet: { l: [-0.12, 0.35, 0.06, -30], r: [0.18, 1.45, 0, 0] },
  lh: { hand: [-0.1, -0.2, -0.4], elbow: [-0.7, -0.2, 0.3] },
  head: { pitch: 10, yaw: 0 },
};

const netFake: TechniqueDemo = {
  id: "net-fake",
  name: "网前假推真放：高举伸拍卖点",
  group: "网前",
  summary: "假动作骗的是对手的启动时机：上网时就把拍伸到下巴到脑门的高度，像要推或扑；手臂舒展着等球真正到拍面，再往下拉到胸口出真动作（放网、推、勾）。",
  strokes: ["net_shot", "push", "lift"],
  aspects: ["deception", "technique"],
  sources: [src("BV1wBnG6tEhG", "假推真放 / 假放真推"), src("BV1mS4y187pc", "网前技术要点")],
  mistakes: [
    "为了假而做夸张花哨的动作，对手根本不会被骗。",
    "提前做完假动作再出球，没有突然性。",
    "铺垫时手在胸口弯着，球到时太贴身，没有空间发力或控制。",
  ],
  camera: { yaw: 105, pitch: 10 },
  view: { cx: 0.05, cy: 0.9, cz: 0.9, size: 2.9 },
  keys: [
    { t: 0, pose: { ...READY, root: { x: 0, z: 0.35, h: 0.82, yaw: 0 }, feet: { l: [-0.28, 0.35, 0, -15], r: [0.28, 0.4, 0, 15] } } },
    { t: 0.35, pose: { ...NET_LUNGE, rh: { hand: [0.05, 0.32, 0.5], elbow: [0.7, -0.3, -0.3] }, racket: { dir: [0, 0.75, 0.65], face: 10 } } },
    { t: 0.6, pose: { rh: { hand: [0.05, 0.3, 0.55], elbow: [0.7, -0.3, -0.3] } } },
    { t: 0.74, pose: { trunk: { pitch: 24, roll: 0, twist: 8 }, rh: { hand: [0.05, 0.0, 0.48], elbow: [0.8, -0.4, -0.2] }, racket: { dir: [0, 0.25, 1], face: 30 } } },
    { t: 0.84, pose: { rh: { hand: [0.05, 0.04, 0.5], elbow: [0.8, -0.4, -0.2] }, racket: { dir: [0, 0.32, 0.95], face: 50 } } },
    { t: 1.25, pose: { root: { x: 0.05, z: 0.55, h: 0.8, yaw: 0 }, trunk: { pitch: 15, roll: 0, twist: 0 }, feet: { l: [-0.2, 0.3, 0, -15], r: [0.2, 0.85, 0, 0] }, rh: { hand: [0.12, -0.05, 0.4], elbow: [0.7, -0.5, -0.2] }, racket: { dir: [0.15, 0.8, 0.6], face: 0 } } },
  ],
  phases: [
    { from: 0, to: 0.35, name: "上网即高举伸拍", cue: "上网过程中就把拍伸到下巴到脑门的高度，拍面略立，像要推或扑。", joints: ["r_wrist", "racket"] },
    { from: 0.35, to: 0.62, name: "舒展着等球", cue: "手臂保持舒展，不要提前动；等球真正接近拍面，对手已经按“推/扑”去启动。", joints: ["r_elbow"] },
    { from: 0.62, to: 0.86, name: "下拉到胸口出真动作", cue: "球到了再往下拉到胸口高度出真动作；正手往下放时转一点身，避免肘往里夹。", joints: ["r_wrist", "racket"] },
    { from: 0.86, to: 1.25, name: "回动", cue: "后腿收回、前脚蹬回，准备下一拍。", joints: ["r_ankle"] },
  ],
  shuttle: { contact: 0.84, from: [0.3, 2.2, 4.0], to: [0.15, 1.45, 2.05], arcIn: 0.4, arcOut: 0.18, inDur: 0.55, outDur: 0.35 },
};

const netCross: TechniqueDemo = {
  id: "net-cross",
  name: "正手勾对角：肘往外绕，匀速带送",
  group: "网前",
  summary: "球偏外侧时换成劈吊式握法；手腕和小臂连成一体，肘往外绕到和手腕一条平线，整条手臂像内旋一样翻转、自然压腕；碰球后不停顿，匀速把球带向对角。低点要到球底下，多翻一点往上带。",
  strokes: ["net_shot"],
  aspects: ["technique", "deception"],
  sources: [src("BV1tUEY6WE8u", "正手被动勾球"), src("BV1mS4y187pc", "网前技术要点")],
  mistakes: [
    "用手臂横着拉，球又高又远。",
    "握法没换，只靠压手腕，球慢且飘。",
    "沉肘或收肘去勾，拍面朝上，容易被对手扑。",
    "碰到球就停或突然发力，球飘起来。",
  ],
  camera: { yaw: 150, pitch: 28 },
  view: { cx: 0.1, cy: 0.8, cz: 1.3, size: 3.4 },
  keys: [
    { t: 0, pose: { ...READY, root: { x: 0, z: 0.35, h: 0.82, yaw: 0 }, feet: { l: [-0.28, 0.35, 0, -15], r: [0.28, 0.4, 0, 15] } } },
    {
      t: 0.38,
      pose: {
        ...NET_LUNGE,
        root: { x: 0.4, z: 0.95, h: 0.66, yaw: 5 },
        feet: { l: [0.0, 0.35, 0.06, -30], r: [0.65, 1.45, 0, 25] },
        rh: { hand: [0.28, 0.18, 0.5], elbow: [0.8, -0.5, 0] },
        racket: { dir: [0.35, 0.45, 0.82], face: 0 },
      },
    },
    { t: 0.58, pose: { rh: { hand: [0.36, 0.14, 0.5], elbow: [1, 0.05, 0] }, racket: { dir: [0.55, 0.25, 0.8], face: 25 } } },
    { t: 0.7, pose: { rh: { hand: [0.3, 0.14, 0.55], elbow: [1, 0.05, 0] }, racket: { dir: [-0.1, 0.25, 0.96], face: 60 } } },
    { t: 0.86, pose: { rh: { hand: [0.22, 0.14, 0.56], elbow: [1, 0, 0] }, racket: { dir: [-0.55, 0.2, 0.8], face: 80 } } },
    { t: 1.3, pose: { root: { x: 0.2, z: 0.55, h: 0.8, yaw: 0 }, trunk: { pitch: 15, roll: 0, twist: 0 }, feet: { l: [-0.1, 0.3, 0, -15], r: [0.45, 0.85, 0, 10] }, rh: { hand: [0.12, -0.05, 0.4], elbow: [0.7, -0.5, -0.2] }, racket: { dir: [0.15, 0.8, 0.6], face: 0 } } },
  ],
  phases: [
    { from: 0, to: 0.4, name: "换握法、伸拍到位", cue: "球偏外侧时换成劈吊式握法（拍柄靠虎口），舒展伸拍；高点击球让球在拍面上方。", joints: ["r_wrist", "racket"] },
    { from: 0.4, to: 0.62, name: "肘往外绕", cue: "手腕和小臂连成一体，肘往外绕到和手腕差不多一条平线；不是收肘，也不是往下压。", joints: ["r_elbow", "r_wrist"] },
    { from: 0.62, to: 0.88, name: "转臂、匀速带送", cue: "整条手臂像内旋一样翻转，自然带出压腕；碰到球不停顿，匀速往对角带过去，球才平、贴网。", joints: ["r_wrist", "racket"] },
    { from: 0.88, to: 1.3, name: "回动", cue: "后腿收回、前脚蹬回，准备对手的挑球或放网。", joints: ["r_ankle"] },
  ],
  shuttle: { contact: 0.7, from: [0.6, 2.3, 4.2], to: [-1.9, 1.15, 2.6], arcIn: 0.4, arcOut: 0.12, inDur: 0.55, outDur: 0.55 },
};

const flickLift: TechniqueDemo = {
  id: "flick-lift",
  name: "弹挑（快挑）：短引拍但环节不省",
  group: "网前",
  summary: "准备时手前伸、拍头约 40 度朝下；立腕、肘往上绕、小臂后拉的引拍很短，肘朝上让小臂往前上方舒展，舒展快结束时拇指一推、小臂外旋把球弹出去，击球点保持在胸口以上。",
  strokes: ["lift"],
  aspects: ["technique", "deception"],
  sources: [src("BV1KS2yBDEuf", "弹挑 / 快挑")],
  mistakes: [
    "一想使劲引拍就变大，失去突然性。",
    "只靠放松抓紧和拇指推，没有立腕、绕肘、舒展这些基本环节。",
    "舒展刚开始就外旋，拍子绕半圈切球。",
  ],
  camera: { yaw: 105, pitch: 10 },
  view: { cx: 0.05, cy: 0.9, cz: 0.9, size: 2.9 },
  keys: [
    { t: 0, pose: { ...READY, root: { x: 0, z: 0.35, h: 0.82, yaw: 0 }, feet: { l: [-0.28, 0.35, 0, -15], r: [0.28, 0.4, 0, 15] } } },
    { t: 0.35, pose: { ...NET_LUNGE, rh: { hand: [0.03, 0.06, 0.5], elbow: [0.7, -0.3, -0.3] }, racket: { dir: [0, -0.45, 0.9], face: 0 } } },
    { t: 0.52, pose: { rh: { hand: [0.05, 0.02, 0.38], elbow: [0.4, 1, 0] }, racket: { dir: [0, -0.8, 0.5], face: 30 } } },
    { t: 0.62, pose: { rh: { hand: [0.05, 0.06, 0.52], elbow: [0.3, 1, 0] }, racket: { dir: [0, -0.3, 0.95], face: 40 } } },
    { t: 0.68, pose: { rh: { hand: [0.05, 0.1, 0.53], elbow: [0.3, 1, 0] }, racket: { dir: [0, 0.6, 0.8], face: 80 } } },
    { t: 0.85, pose: { racket: { dir: [0, 0.95, 0.3], face: 90 } } },
    { t: 1.25, pose: { root: { x: 0.05, z: 0.55, h: 0.8, yaw: 0 }, trunk: { pitch: 15, roll: 0, twist: 0 }, feet: { l: [-0.2, 0.3, 0, -15], r: [0.2, 0.85, 0, 0] }, rh: { hand: [0.12, -0.05, 0.4], elbow: [0.7, -0.5, -0.2] }, racket: { dir: [0.15, 0.8, 0.6], face: 0 } } },
  ],
  phases: [
    { from: 0, to: 0.38, name: "上网伸拍", cue: "手往前伸，拍头和拍面大约 40 度朝下，击球点保持在胸口以上。", joints: ["r_wrist"] },
    { from: 0.38, to: 0.55, name: "短引拍", cue: "立腕、肘往上绕、小臂往后拉，手停在胸前中间；幅度小但环节一个不省。", joints: ["r_elbow", "r_wrist"] },
    { from: 0.55, to: 0.72, name: "舒展快结束才外旋", cue: "肘朝上，小臂往前上方舒展；快舒展完时拇指一推、小臂外旋，把球弹出去。", joints: ["r_wrist", "racket"] },
    { from: 0.72, to: 1.25, name: "收拍回动", cue: "拍子自然上扬收住，后腿收回、蹬回中场。", joints: ["r_ankle"] },
  ],
  shuttle: { contact: 0.68, from: [0.3, 2.0, 3.8], to: [0.3, 1.2, 9.0], arcIn: 0.35, arcOut: 3.6, inDur: 0.5, outDur: 0.6 },
};

const DEF_STANCE: PosePatch = {
  root: { x: 0, z: 0, h: 0.72, yaw: 0 },
  trunk: { pitch: 28, roll: 0, twist: 0 },
  feet: { l: [-0.38, 0.08, 0, -20], r: [0.38, -0.05, 0, 20] },
  rh: { hand: [-0.05, -0.2, 0.42], elbow: [0.6, -0.6, 0] },
  lh: { hand: [-0.2, -0.25, 0.3], elbow: [-0.6, -0.6, 0] },
  racket: { dir: [-0.5, 0.55, 0.65], face: 180 },
  head: { pitch: -5, yaw: 0 },
};

const doublesDefense: TechniqueDemo = {
  id: "doubles-defense-block",
  name: "双打接杀：低重心挡网 / 挡对角",
  group: "双打",
  summary: "握拍别太紧，两脚站开、屁股后坐、身体前倾，手放在胸口到肚子之间的身体前方；来球时小引拍平推一点点，拍面略斜帮助减速，挑哪边就站哪边给挡对角留空间。",
  strokes: ["defense", "net_shot"],
  aspects: ["technique", "grip", "tactics"],
  sources: [src("BV1idUjBfELZ", "接杀分球反攻"), src("BV1dVG766EtN", "遇到暴力进攻")],
  mistakes: [
    "紧张握得太紧，挡网失控挡高。",
    "站得很直、手往前伸，拍面朝上把球挡高。",
    "手贴着身体架拍，没有控制空间。",
  ],
  camera: { yaw: 150, pitch: 12 },
  view: { cx: 0, cy: 0.85, cz: 0.2, size: 2.6 },
  keys: [
    { t: 0, pose: DEF_STANCE },
    { t: 0.3, pose: { root: { x: -0.05, z: 0, h: 0.7, yaw: -5 }, rh: { hand: [-0.22, -0.15, 0.46], elbow: [0.6, -0.5, 0] }, racket: { dir: [-0.6, 0.4, 0.7], face: 170 } } },
    { t: 0.4, pose: { rh: { hand: [-0.2, -0.12, 0.56], elbow: [0.6, -0.5, 0] }, racket: { dir: [-0.45, 0.45, 0.77], face: 150 } } },
    { t: 0.62, pose: { rh: { hand: [-0.12, -0.15, 0.5], elbow: [0.6, -0.6, 0] }, racket: { dir: [-0.4, 0.55, 0.73], face: 160 } } },
    { t: 1.0, pose: DEF_STANCE },
  ],
  phases: [
    { from: 0, to: 0.3, name: "低重心准备", cue: "两脚站开、屁股往后坐、上身前倾；反手握法拇指顶宽面但不握紧，拍在胸口到肚子高度的身体前方。", joints: ["l_hip", "r_hip", "r_wrist"] },
    { from: 0.3, to: 0.45, name: "小引拍平推", cue: "来球只做很小的引拍，平推一点点；拍面略斜可以帮球减速，挡到对角或网前。", joints: ["r_wrist", "racket"] },
    { from: 0.45, to: 1.0, name: "回到防守姿势", cue: "推完马上回到低重心，准备下一拍或上网反攻。", joints: ["l_knee", "r_knee"] },
  ],
  shuttle: { contact: 0.4, from: [0.4, 2.8, 5.5], to: [0.9, 1.2, 2.3], arcIn: 0.1, arcOut: 0.25, inDur: 0.3, outDur: 0.45 },
};

const shortServe: TechniqueDemo = {
  id: "doubles-short-serve",
  name: "双打反手发网前球",
  group: "双打",
  summary: "右脚在前、重心在右腿；捏球的左手伸直放在左腿前方腰的高度，让右手能伸直；右手稍回拉、拍头约 45 度朝下，匀速平推让球平飞刚好过网。",
  strokes: ["serve_short"],
  aspects: ["technique", "grip"],
  sources: [src("BV1FMmpY9Eao", "双打发网前球入门")],
  mistakes: [
    "持球手放在身体右侧，右手伸不直导致发高。",
    "拍子抬太高，超过发球限高。",
    "“打”出去而不是匀速平推，球飞高飞远。",
  ],
  camera: { yaw: 120, pitch: 10 },
  view: { cx: 0, cy: 0.9, cz: 0.3, size: 2.4 },
  keys: [
    {
      t: 0,
      pose: {
        root: { x: 0, z: 0.05, h: 0.86, yaw: -5 },
        trunk: { pitch: 10, roll: 0, twist: 0 },
        feet: { l: [-0.2, -0.15, 0.03, -20], r: [0.12, 0.25, 0, 0] },
        lh: { hand: [0.12, -0.38, 0.3], elbow: [-0.6, -0.4, 0] },
        rh: { hand: [-0.2, -0.3, 0.38], elbow: [0.8, 0.3, 0] },
        racket: { dir: [-0.55, -0.7, 0.45], face: 180 },
        head: { pitch: 10, yaw: 0 },
      },
    },
    { t: 0.4, pose: { rh: { hand: [-0.24, -0.3, 0.3], elbow: [0.8, 0.3, 0] } } },
    { t: 0.8, pose: { rh: { hand: [-0.17, -0.28, 0.46], elbow: [0.8, 0.3, 0] }, racket: { dir: [-0.5, -0.65, 0.57], face: 175 } } },
    { t: 1.1, pose: { lh: { hand: [-0.15, -0.3, 0.2], elbow: [-0.6, -0.5, 0] }, rh: { hand: [-0.1, -0.1, 0.45], elbow: [0.7, -0.3, 0] }, racket: { dir: [-0.2, 0.7, 0.68], face: 180 } } },
  ],
  phases: [
    { from: 0, to: 0.4, name: "站位与持球", cue: "右脚在前、重心在右腿；捏球的左手伸直放在左腿前方、腰的高度。", joints: ["l_wrist", "r_ankle"] },
    { from: 0.4, to: 0.8, name: "稍回拉、匀速平推", cue: "右手伸直后稍回拉微屈，拍头约 45 度朝下、肘略抬，匀速往前平推。", joints: ["r_wrist", "r_elbow"] },
    { from: 0.8, to: 1.1, name: "举拍封网", cue: "发完立即把拍举到身前，准备封对手的推和扑。", joints: ["racket"] },
  ],
  shuttle: { contact: 0.8, from: [0.05, 1.0, 0.55], to: [0.1, 1.6, 2.2], arcIn: 0.0, arcOut: 0.25, inDur: 0.05, outDur: 0.5 },
};

const lungeSteps: TechniqueDemo = {
  id: "quick-steps-lunge",
  name: "快速步上网：小碎步 + 蹬胯弓箭步",
  group: "步法",
  summary: "比赛跑不到位，是最后一步前的步子太大。启动后的第一步和并步要小，尽早把重心压到左腿，左腿蹬、右腿跨出大弓箭步；跨的时候左手往后顶到肩胛骨，落地才稳。",
  strokes: ["net_shot", "drop", "defense"],
  aspects: ["footwork", "split_step"],
  sources: [src("BV18xxw6WEzd", "快速步"), src("BV1eDyQBLEed", "移动中启动"), src("BV1FmMP6KEDF", "连贯性")],
  mistakes: [
    "启动后第一步迈得很大，落地时球已经落了。",
    "弓箭步只是跨腿，重心不在左腿，跨不远也站不稳。",
    "跨步时左手只是打开，不往后顶，落地不稳、回动慢。",
  ],
  camera: { yaw: 100, pitch: 12 },
  view: { cx: 0, cy: 0.85, cz: 0.7, size: 3.3 },
  keys: [
    { t: 0, pose: READY },
    { t: 0.18, pose: { root: { x: 0, z: 0, h: 0.86, yaw: 0 }, feet: { l: [-0.24, 0, 0.05, -15], r: [0.24, 0.05, 0.05, 15] } } },
    { t: 0.3, pose: { root: { x: 0, z: 0, h: 0.78, yaw: 0 }, feet: { l: [-0.33, 0, 0, -20], r: [0.33, 0.05, 0, 20] } } },
    { t: 0.42, pose: { root: { x: 0.03, z: 0.15, h: 0.8, yaw: 0 }, feet: { r: [0.25, 0.35, 0, 0] } } },
    { t: 0.54, pose: { root: { x: -0.02, z: 0.42, h: 0.78, yaw: 0 }, feet: { l: [-0.05, 0.42, 0, -10] }, trunk: { pitch: 18, roll: -3, twist: 0 } } },
    {
      t: 0.78,
      pose: {
        root: { x: 0.05, z: 0.95, h: 0.62, yaw: -10 },
        trunk: { pitch: 22, roll: 0, twist: 0 },
        feet: { l: [-0.12, 0.45, 0.06, -35], r: [0.22, 1.55, 0, 0] },
        rh: { hand: [0.05, 0.02, 0.55], elbow: [0.7, -0.3, -0.3] },
        lh: { hand: [-0.12, -0.2, -0.42], elbow: [-0.7, -0.2, 0.3] },
        racket: { dir: [0, 0.35, 0.95], face: 10 },
      },
    },
    { t: 1.0, pose: {} },
    { t: 1.3, pose: { ...READY, root: { x: 0.05, z: 0.6, h: 0.8, yaw: 0 }, feet: { l: [-0.15, 0.4, 0, -15], r: [0.22, 1.0, 0, 0] } } },
  ],
  phases: [
    { from: 0, to: 0.3, name: "启动", cue: "对手出球时小跳启动，双脚同时落地、宽于肩，用前脚掌。", joints: ["l_ankle", "r_ankle"] },
    { from: 0.3, to: 0.56, name: "小步衔接", cue: "启动后的第一步、并步都要小：前面的步子越小，越早能站稳去蹬跨。", joints: ["r_ankle", "l_ankle"] },
    { from: 0.56, to: 0.8, name: "压左腿、蹬胯跨出", cue: "先把重心压到左腿，左腿蹬、右腿跨；弓箭步是蹬胯不是跨腿，最后一步可以很大。", joints: ["l_knee", "r_knee"] },
    { from: 0.8, to: 1.05, name: "左手后顶稳住", cue: "左手往后顶到肩胛骨，像有人拉住你，落地稳才能击球和回动。", joints: ["l_wrist", "l_shoulder"] },
    { from: 1.05, to: 1.3, name: "收腿回动", cue: "收左腿、前脚蹬回，下一拍从移动中启动。", joints: ["r_ankle"] },
  ],
};

const rearFootwork: TechniqueDemo = {
  id: "rear-footwork",
  name: "后退步：原地启动 → 侧身 → 并步 → 确认步",
  group: "步法",
  summary: "挡网后前后站；被挑后场时第一步是重心往后挪半步的原地启动，右脚后撤立即侧身，并步后退，球到可击高度就做脚尖略朝前、前脚掌着地的确认步架拍，靠后躺够球。",
  strokes: ["clear", "smash"],
  aspects: ["footwork", "split_step"],
  sources: [src("BV1uKaK6LET9", "后退步慢的三个原因"), src("BV1nf1pzcEE2", "接发偷后场")],
  mistakes: [
    "挡网后平行站，被挑后场两步到不了位。",
    "把后退的第一步做成并步，落地无法马上再启动。",
    "总想退到球在身前落下才打，结果来不及。",
  ],
  camera: { yaw: 95, pitch: 14 },
  view: { cx: 0.1, cy: 0.95, cz: 0, size: 3.6 },
  keys: [
    {
      t: 0,
      pose: { ...READY, root: { x: 0, z: 0.8, h: 0.8, yaw: 0 }, feet: { l: [-0.15, 0.55, 0, -20], r: [0.15, 1.05, 0, 0] }, trunk: { pitch: 18, roll: 0, twist: 0 } },
    },
    { t: 0.22, pose: { root: { x: 0, z: 0.66, h: 0.84, yaw: 0 }, feet: { l: [-0.15, 0.5, 0.04, -20], r: [0.15, 0.98, 0.04, 0] } } },
    { t: 0.34, pose: { root: { x: 0, z: 0.62, h: 0.8, yaw: 10 }, feet: { l: [-0.15, 0.45, 0, -20], r: [0.2, 0.85, 0, 30] }, head: { pitch: -20 } } },
    {
      t: 0.52,
      pose: {
        root: { x: 0.05, z: 0.4, h: 0.84, yaw: 70 },
        trunk: { pitch: 5, roll: 5, twist: 10 },
        feet: { r: [0.25, 0.0, 0, 75] },
        rh: { hand: [0.26, 0.15, 0.05], elbow: [1, -0.2, 0] },
        lh: { hand: [-0.15, 0.2, 0.3], elbow: [-1, 0, 0.2] },
        racket: { dir: [0.15, 1, -0.2], face: -60 },
        head: { pitch: -30, yaw: -20 },
      },
    },
    { t: 0.7, pose: { root: { x: 0.1, z: 0.05, h: 0.86, yaw: 80 }, feet: { l: [0.12, 0.12, 0.05, 60] } } },
    { t: 0.86, pose: { root: { x: 0.15, z: -0.4, h: 0.86, yaw: 85 }, feet: { r: [0.25, -0.75, 0, 60], l: [0.1, -0.15, 0, 55] } } },
    { t: 1.04, pose: { ...OVERHEAD_SET, root: { x: 0.18, z: -0.72, h: 0.88, yaw: 90 }, feet: { r: [0.25, -1.05, 0.03, 50], l: [0.12, -0.35, 0, 40] }, trunk: { pitch: -12, roll: 14, twist: 12 } } },
    { t: 1.35, pose: { trunk: { pitch: -16, roll: 16, twist: 14 } } },
  ],
  phases: [
    { from: 0, to: 0.2, name: "挡网后前后站", cue: "挡网后不要平行站，前后站更容易往后启动；挡得越贴网越可以站前。", joints: ["l_ankle", "r_ankle"] },
    { from: 0.2, to: 0.4, name: "原地启动", cue: "第一步是把重心往后挪半步的原地启动，对手击球时双脚落地，而不是先并一步。", joints: ["l_hip", "r_hip"] },
    { from: 0.4, to: 0.6, name: "右脚后撤即侧身", cue: "看到挑后场，右脚后撤的同时马上侧身，抬头看球。", joints: ["r_ankle", "nose"] },
    { from: 0.6, to: 0.95, name: "并步后退", cue: "侧身并步往后，步子不要太大，随时可以转入确认步。", joints: ["l_ankle", "r_ankle"] },
    { from: 0.95, to: 1.35, name: "确认步架拍后躺", cue: "球到可击高度就做确认步：脚尖略朝前、前脚掌着地；侧身架拍、挺胸后躺，在转体中才过球。", joints: ["r_toe", "r_elbow", "l_wrist"] },
  ],
};

const dive: TechniqueDemo = {
  id: "dive",
  name: "鱼跃：先压低再横向舒展",
  group: "中场与防守",
  summary: "鱼跃不是往下摔，而是防守时先把重心压到和来球一样低，启动转腰后横向舒展、持拍手先碰球；着地时张开手掌往前撑、身体平着往前趴，再像波比跳一样收腿起身。",
  strokes: ["defense"],
  aspects: ["footwork", "injury_prevention", "technique"],
  sources: [src("BV1fH8W6gEMq", "鱼跃")],
  mistakes: [
    "往下扑着去接球，手肘和膝盖擦伤。",
    "会扑下去但起不来，用手腕硬撑受伤。",
    "防守重心太高，往下伸手时手来不及打开。",
  ],
  camera: { yaw: 175, pitch: 16 },
  view: { cx: 0.7, cy: 0.6, cz: 0.1, size: 3.4 },
  keys: [
    { t: 0, pose: { ...DEF_STANCE, racket: { dir: [0.3, 0.6, 0.75], face: 0 }, rh: { hand: [0.1, -0.2, 0.42], elbow: [0.6, -0.6, 0] } } },
    {
      t: 0.25,
      pose: {
        root: { x: 0.3, z: 0.05, h: 0.58, yaw: 30 },
        trunk: { pitch: 30, roll: 25, twist: 15 },
        feet: { l: [-0.3, 0.0, 0, 0], r: [0.75, 0.1, 0, 70] },
        rh: { hand: [0.42, 0.3, 0.2], elbow: [0.3, -1, 0] },
        racket: { dir: [0.7, 0.6, 0.3], face: 0 },
        lh: { hand: [-0.3, -0.2, 0.0], elbow: [-1, 0, 0] },
      },
    },
    {
      t: 0.45,
      pose: {
        root: { x: 0.75, z: 0.08, h: 0.45, yaw: 20 },
        trunk: { pitch: 20, roll: 65, twist: 10 },
        feet: { l: [-0.15, 0.0, 0.25, 0], r: [0.95, 0.12, 0, 90] },
        rh: { hand: [0.15, 0.55, 0.15], elbow: [1, 0, 0] },
        racket: { dir: [0.25, 1, 0.25], face: 10 },
        lh: { hand: [0.3, -0.05, 0.4], elbow: [-1, 0, 0] },
      },
    },
    {
      t: 0.68,
      pose: {
        root: { x: 1.15, z: 0.1, h: 0.36, yaw: 20 },
        trunk: { pitch: 30, roll: 78, twist: 5 },
        feet: { l: [0.25, -0.05, 0.12, 0], r: [0.45, 0.12, 0.1, 0] },
        rh: { hand: [0.25, 0.48, 0.25], elbow: [1, 0, 0] },
        lh: { hand: [0.45, 0.05, 0.3], elbow: [-1, 0, 0] },
      },
    },
    {
      t: 0.95,
      pose: {
        root: { x: 1.2, z: 0.1, h: 0.52, yaw: 10 },
        trunk: { pitch: 55, roll: 20, twist: 0 },
        feet: { l: [1.0, -0.15, 0, 0], r: [1.35, -0.05, 0, 20] },
        rh: { hand: [0.2, -0.35, 0.3], elbow: [1, 0, 0] },
        lh: { hand: [-0.05, -0.35, 0.3], elbow: [-1, 0, 0] },
        racket: { dir: [0.3, 0.85, 0.45], face: 0 },
      },
    },
    { t: 1.3, pose: { ...DEF_STANCE, root: { x: 1.15, z: 0.0, h: 0.74, yaw: 0 }, feet: { l: [0.8, 0.05, 0, -20], r: [1.5, -0.05, 0, 20] }, rh: { hand: [0.1, -0.2, 0.42], elbow: [0.6, -0.6, 0] }, racket: { dir: [0.3, 0.6, 0.75], face: 0 } } },
  ],
  phases: [
    { from: 0, to: 0.25, name: "敢于压低重心", cue: "防守时把重心大胆压低，和来球差不多高，鱼跃才做得出来。", joints: ["l_hip", "r_hip"] },
    { from: 0.25, to: 0.5, name: "转腰横向舒展", cue: "启动转腰，持拍手横向伸到最远先碰球；是横着舒展出去，不是往下扑。", joints: ["r_wrist", "racket"] },
    { from: 0.5, to: 0.75, name: "张开手掌往前撑", cue: "两手张开手掌往前撑，身体平着往前趴，不要用手腕或膝盖去硬接地。", joints: ["l_wrist"] },
    { from: 0.75, to: 1.3, name: "波比跳起身", cue: "像波比跳一样收腿起身，用前脚掌落地，准备下一拍。", joints: ["l_knee", "r_knee"] },
  ],
  shuttle: { contact: 0.45, from: [0.2, 2.0, 5.0], to: [1.4, 1.8, 6.5], arcIn: 0.2, arcOut: 1.2, inDur: 0.45, outDur: 0.6 },
};

const doublesReceive: TechniqueDemo = {
  id: "doubles-receive",
  name: "双打接发：抢“人的高点”",
  group: "双打",
  summary: "抢高点不是把手举高去够网带，而是迈步时后腿下沉压低重心，让来球保持在脑门前；立腕、拍面斜朝上往下打，挡网轻碰、推腰略发力、压底线接近球再推。",
  strokes: ["push", "net_shot", "net_kill"],
  aspects: ["technique", "tactics", "deception"],
  sources: [src("BV12JsvzXEBL", "双打接发抢高点"), src("BV1mqJ2zGEQr", "接发后封网")],
  mistakes: [
    "以为抢高点就是手举高去抢网带高度。",
    "站得太直，球落到下巴以下才接，拍面朝上全打高。",
    "压重心时前腿下蹲、屁股翘起。",
  ],
  camera: { yaw: 105, pitch: 10 },
  view: { cx: 0.05, cy: 0.95, cz: 0.4, size: 2.8 },
  keys: [
    {
      t: 0,
      pose: {
        root: { x: 0, z: 0, h: 0.84, yaw: -20 },
        trunk: { pitch: 18, roll: 0, twist: 0 },
        feet: { l: [-0.2, -0.22, 0.05, -30], r: [0.12, 0.3, 0, -10] },
        rh: { hand: [0.05, 0.2, 0.45], elbow: [0.8, -0.3, -0.2] },
        lh: { hand: [-0.15, 0.1, 0.35], elbow: [-0.8, -0.3, 0] },
        racket: { dir: [0.05, 0.8, 0.6], face: 0 },
        head: { pitch: 0, yaw: 0 },
      },
    },
    {
      t: 0.3,
      pose: {
        root: { x: 0.03, z: 0.42, h: 0.7, yaw: -10 },
        trunk: { pitch: 14, roll: 0, twist: 0 },
        feet: { l: [-0.15, -0.05, 0.08, -30], r: [0.15, 0.85, 0, -5] },
        rh: { hand: [0.05, 0.28, 0.5], elbow: [0.8, -0.3, -0.2] },
        racket: { dir: [0, 0.75, 0.65], face: 10 },
      },
    },
    { t: 0.42, pose: { rh: { hand: [0.05, 0.24, 0.56], elbow: [0.8, -0.3, -0.2] }, racket: { dir: [0, 0.55, 0.84], face: 0 } } },
    { t: 0.75, pose: { rh: { hand: [0.05, 0.22, 0.5], elbow: [0.8, -0.3, -0.2] }, racket: { dir: [0.05, 0.8, 0.6], face: 0 } } },
    { t: 1.05, pose: { root: { x: 0.03, z: 0.35, h: 0.8, yaw: -10 }, feet: { l: [-0.15, 0.05, 0, -30], r: [0.15, 0.7, 0, -5] } } },
  ],
  phases: [
    { from: 0, to: 0.3, name: "斜对发球人、拍举在前", cue: "身体斜对发球人，手和网带同高往前伸，随时可以下压。", joints: ["r_wrist", "racket"] },
    { from: 0.3, to: 0.45, name: "后腿下沉迎球", cue: "迈步时后腿下沉压重心（不是前腿下蹲），让球保持在脑门前；立腕、拍面斜朝上往下打。", joints: ["l_knee", "r_wrist"] },
    { from: 0.45, to: 1.05, name: "举拍封下一拍", cue: "推完拍子留在身前，准备封对手的回球。", joints: ["racket"] },
  ],
  shuttle: { contact: 0.42, from: [0.2, 1.15, 3.9], to: [0.4, 0.5, 6.5], arcIn: 0.25, arcOut: 0.05, inDur: 0.45, outDur: 0.4 },
};

export const DEMOS: TechniqueDemo[] = [
  overheadClear, fastSmash, sliceDrop, passiveForehand, backhandClear,
  netFake, netCross, flickLift,
  backhandDrive, dive,
  lungeSteps, rearFootwork, smashToNet,
  doublesDefense, doublesReceive, shortServe,
];
