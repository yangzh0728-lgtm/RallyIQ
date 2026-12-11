// DOM view around DemoPlayer: canvas + controls + phase cues + joint read-outs.
// Framework-free so the React page and the offline HTML page share one implementation.

import { DemoPlayer, JOINT_LABEL } from "./player";
import type { TechniqueDemo } from "./types";

const CSS = `
.tq{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(0,1fr);gap:14px;color:#e5ecf4;font:14px Inter,"PingFang SC","Microsoft YaHei",system-ui,sans-serif}
@media (max-width:760px){.tq{grid-template-columns:1fr}}
.tq-stage{position:relative;background:#0b0f14;border:1px solid #243041;border-radius:8px;overflow:hidden}
.tq-stage canvas{display:block;width:100%;height:440px;cursor:grab;touch-action:none}
.tq-stage canvas:active{cursor:grabbing}
.tq-hud{position:absolute;left:10px;top:8px;font-size:12px;color:#8b9bb0;pointer-events:none;line-height:1.6}
.tq-hud b{color:#f59e0b;font-weight:600}
.tq-ctl{display:flex;flex-wrap:wrap;gap:6px;align-items:center;padding:8px;border-top:1px solid #243041;background:#121821}
.tq-ctl button{background:#18202b;border:1px solid #243041;border-radius:6px;color:#e5ecf4;padding:4px 9px;cursor:pointer;font:inherit;font-size:12px}
.tq-ctl button.on{border-color:#38bdf8;color:#38bdf8}
.tq-ctl input[type=range]{flex:1;min-width:120px;accent-color:#38bdf8}
.tq-ctl .sep{width:1px;height:18px;background:#243041;margin:0 2px}
.tq-side h3{margin:0 0 4px;font-size:15px}
.tq-side .sum{color:#8b9bb0;font-size:13px;margin:0 0 10px;line-height:1.55}
.tq-ph{list-style:none;margin:0;padding:0;display:grid;gap:6px}
.tq-ph li{border:1px solid #243041;border-radius:6px;padding:7px 9px;cursor:pointer;line-height:1.5}
.tq-ph li.cur{border-color:#f59e0b;background:#1b1a14}
.tq-ph li .n{font-weight:600;font-size:13px}
.tq-ph li .c{font-size:12.5px;color:#c9d4e1}
.tq-ph li .j{font-size:11px;color:#f59e0b}
.tq-ang{display:grid;grid-template-columns:repeat(3,1fr);gap:4px;margin:10px 0;font-size:12px}
.tq-ang div{background:#121821;border:1px solid #243041;border-radius:6px;padding:4px 6px}
.tq-ang b{display:block;font-size:14px;font-variant-numeric:tabular-nums}
.tq-mis{margin:8px 0 0;padding-left:18px;font-size:12.5px;color:#c9d4e1;line-height:1.55}
.tq-src{font-size:12px;color:#8b9bb0;margin-top:8px;line-height:1.7}
.tq-src a{color:#38bdf8;text-decoration:none}
`;

let cssDone = false;
function ensureCss() {
  if (cssDone || typeof document === "undefined") return;
  const s = document.createElement("style");
  s.textContent = CSS;
  document.head.appendChild(s);
  cssDone = true;
}

const h = <K extends keyof HTMLElementTagNameMap>(tag: K, attrs: Record<string, string> = {}, ...kids: (Node | string)[]) => {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  for (const k of kids) el.append(k);
  return el;
};

// yaw 0 = camera on the net side looking at the player; 90 = from the player's right; 180 = from behind.
const VIEWS: [string, number, number][] = [["从球网看", 0, 8], ["从右侧看", 90, 6], ["从身后看", 180, 8], ["从左侧看", 270, 6], ["俯视", 150, 65]];

export function mountDemoView(root: HTMLElement, demo: TechniqueDemo, opts: { at?: number; camera?: { yaw: number; pitch: number } } = {}): () => void {
  ensureCss();
  root.innerHTML = "";
  const canvas = h("canvas");
  const hud = h("div", { class: "tq-hud" });
  const stage = h("div", { class: "tq-stage" }, canvas, hud);
  const ctl = h("div", { class: "tq-ctl" });
  const left = h("div", {}, stage, ctl);
  const side = h("div", { class: "tq-side" });
  const box = h("div", { class: "tq" }, left, side);
  root.append(box);

  const phList = h("ol", { class: "tq-ph" });
  const ang = h("div", { class: "tq-ang" });
  side.append(h("h3", {}, demo.name), h("p", { class: "sum" }, demo.summary), phList, ang);
  if (demo.mistakes.length) {
    const ul = h("ul", { class: "tq-mis" });
    for (const m of demo.mistakes) ul.append(h("li", {}, m));
    side.append(h("div", { class: "tq-src" }, "常见错误："), ul);
  }
  const src = h("div", { class: "tq-src" }, "来源：李宇轩教练 B 站教学 ");
  demo.sources.forEach((s, i) => {
    src.append(i ? " · " : "", h("a", { href: `https://www.bilibili.com/video/${s.bv}/`, target: "_blank", rel: "noopener" }, s.label));
  });
  src.append(h("br"), "动作为示意动画（右手持拍），按笔记要点手工编排，不是动作捕捉。");
  side.append(src);

  const phaseEls = demo.phases.map((p, i) => {
    const li = h("li", {}, h("div", { class: "n" }, `${i + 1}. ${p.name}`), h("div", { class: "c" }, p.cue));
    if (p.joints?.length) li.append(h("div", { class: "j" }, "看：" + p.joints.map((j) => JOINT_LABEL[j]).join("、")));
    li.addEventListener("click", () => {
      player.playing = false;
      player.seek(p.from + 0.001);
      sync();
    });
    phList.append(li);
    return li;
  });

  const angEls = {
    rElbow: h("b"), rKnee: h("b"), lKnee: h("b"), hipShoulder: h("b"), trunkLean: h("b"),
  };
  ang.append(
    h("div", {}, "右肘角", angEls.rElbow), h("div", {}, "右膝角", angEls.rKnee), h("div", {}, "左膝角", angEls.lKnee),
    h("div", { title: "俯视时肩连线和髋连线的夹角" }, "髋肩分离", angEls.hipShoulder), h("div", { title: "脊柱偏离竖直的角度" }, "躯干前倾", angEls.trunkLean),
  );

  let lastPhase = -1;
  let scrubbing = false;
  const slider = h("input", { type: "range", min: "0", max: "1000", value: "0" }) as HTMLInputElement;
  const player = new DemoPlayer(canvas, demo, {
    onFrame: ({ t, phase, rig }) => {
      if (phase !== lastPhase) {
        phaseEls.forEach((el, i) => el.classList.toggle("cur", i === phase));
        lastPhase = phase;
      }
      const p = demo.phases[phase];
      hud.innerHTML = `<b>${phase + 1}. ${p.name}</b><br>动作时间 ${t.toFixed(2)} s · 播放 ${player.speed}×`;
      angEls.rElbow.textContent = `${Math.round(rig.angles.rElbow)}°`;
      angEls.rKnee.textContent = `${Math.round(rig.angles.rKnee)}°`;
      angEls.lKnee.textContent = `${Math.round(rig.angles.lKnee)}°`;
      angEls.hipShoulder.textContent = `${Math.round(rig.angles.hipShoulder)}°`;
      angEls.trunkLean.textContent = `${Math.round(rig.angles.trunkLean)}°`;
      if (!scrubbing) slider.value = String(Math.round((t / player.duration) * 1000));
    },
  });

  const btn = (label: string, on: () => void, cls = "") => {
    const b = h("button", cls ? { class: cls } : {}, label);
    b.addEventListener("click", on);
    ctl.append(b);
    return b;
  };
  const playBtn = btn("暂停", () => {
    player.playing = !player.playing;
    sync();
  });
  btn("◀ 上一阶段", () => { player.stepPhase(-1); sync(); });
  btn("下一阶段 ▶", () => { player.stepPhase(1); sync(); });
  slider.addEventListener("input", () => {
    scrubbing = true;
    player.playing = false;
    player.seek((Number(slider.value) / 1000) * player.duration);
    sync();
  });
  slider.addEventListener("change", () => (scrubbing = false));
  ctl.append(slider);
  ctl.append(h("span", { class: "sep" }));
  const speedBtns = [0.25, 0.5, 1].map((s) =>
    btn(`${s}×`, () => {
      player.speed = s;
      sync();
    }),
  );
  ctl.append(h("span", { class: "sep" }));
  const home = player.camera;
  btn("默认视角", () => {
    player.camera = home;
    sync();
  });
  const viewBtns = VIEWS.map(([name, yaw, pitch]) =>
    btn(name, () => {
      player.camera = { yaw, pitch };
      sync();
    }),
  );
  ctl.append(h("span", { class: "sep" }));
  const trailBtn = btn("拍头轨迹", () => { player.trail = !player.trail; sync(); });
  const ghostBtn = btn("关键帧残影", () => { player.ghosts = !player.ghosts; sync(); });

  function sync() {
    playBtn.textContent = player.playing ? "暂停" : "播放";
    speedBtns.forEach((b, i) => b.classList.toggle("on", [0.25, 0.5, 1][i] === player.speed));
    viewBtns.forEach((b, i) => b.classList.toggle("on", VIEWS[i][1] === player.camera.yaw && VIEWS[i][2] === player.camera.pitch));
    trailBtn.classList.toggle("on", player.trail);
    ghostBtn.classList.toggle("on", player.ghosts);
    if (!player.playing) player.draw();
  }

  // drag to orbit
  let drag: { x: number; y: number; yaw: number; pitch: number } | null = null;
  canvas.addEventListener("pointerdown", (e) => {
    drag = { x: e.clientX, y: e.clientY, yaw: player.camera.yaw, pitch: player.camera.pitch };
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!drag) return;
    player.camera = { yaw: drag.yaw - (e.clientX - drag.x) * 0.5, pitch: Math.max(-5, Math.min(80, drag.pitch + (e.clientY - drag.y) * 0.3)) };
    sync();
  });
  canvas.addEventListener("pointerup", () => (drag = null));

  if (opts.camera) player.camera = opts.camera;
  if (opts.at !== undefined) {
    player.playing = false;
    player.seek(opts.at);
  }
  sync();
  player.start();
  return () => player.stop();
}
