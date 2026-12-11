// Offline page of all technique demos (docs/technique-demos/index.html).
import { DEMOS } from "../lib/technique/demos";
import { mountDemoView } from "../lib/technique/view";

const CSS = `
body{margin:0;background:#0b0f14;color:#e5ecf4;font:14px Inter,"PingFang SC","Microsoft YaHei",system-ui,sans-serif}
.wrap{max-width:1200px;margin:0 auto;padding:18px 16px 40px}
h1{font-size:20px;margin:0 0 4px}
.lead{color:#8b9bb0;margin:0 0 14px;font-size:13px;line-height:1.6}
.tabs{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:14px}
.tabs .g{width:100%;font-size:12px;color:#8b9bb0;margin-top:6px}
.tabs a{border:1px solid #243041;border-radius:999px;padding:4px 11px;color:#c9d4e1;text-decoration:none;font-size:13px;background:#121821}
.tabs a.on{border-color:#f59e0b;color:#f59e0b}
`;

function main() {
  const style = document.createElement("style");
  style.textContent = CSS;
  document.head.appendChild(style);
  const q = new URLSearchParams(location.search);
  const wrap = document.createElement("div");
  wrap.className = "wrap";
  wrap.innerHTML = `<h1>动作演示 · 火柴人关节动画</h1><p class="lead">根据李宇轩教练 B 站教学视频整理的技术要点，用 RallyIQ 骨架（COCO-17 关节）手工编排的示意动画。拖动画面可旋转视角，点右侧阶段可定格查看。</p>`;
  const tabs = document.createElement("div");
  tabs.className = "tabs";
  const host = document.createElement("div");
  wrap.append(tabs, host);
  document.body.append(wrap);

  let stop: (() => void) | null = null;
  const show = (id: string) => {
    const demo = DEMOS.find((d) => d.id === id) ?? DEMOS[0];
    stop?.();
    const at = q.get("t");
    const cam = q.get("cam");
    stop = mountDemoView(host, demo, {
      at: at !== null ? Number(at) : undefined,
      camera: cam ? { yaw: Number(cam.split(",")[0]), pitch: Number(cam.split(",")[1] ?? 10) } : undefined,
    });
    tabs.querySelectorAll("a").forEach((a) => a.classList.toggle("on", a.dataset.id === demo.id));
    if (location.hash.slice(1) !== demo.id) history.replaceState(null, "", `${location.pathname}#${demo.id}`);
  };
  let group = "";
  for (const d of DEMOS) {
    if (d.group !== group) {
      group = d.group;
      const g = document.createElement("div");
      g.className = "g";
      g.textContent = group;
      tabs.append(g);
    }
    const a = document.createElement("a");
    a.href = `#${d.id}`;
    a.dataset.id = d.id;
    a.textContent = d.name.split("：")[0];
    a.title = d.name;
    a.addEventListener("click", (e) => {
      e.preventDefault();
      show(d.id);
    });
    tabs.append(a);
  }
  show(q.get("demo") || location.hash.slice(1) || DEMOS[0].id);
  window.addEventListener("hashchange", () => show(location.hash.slice(1)));
}

main();
