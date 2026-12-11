// Inline the standalone technique-demo bundle into one offline HTML page.
//   npx vite build --config vite.standalone.config.ts && node scripts/build-technique-demos.mjs
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
const js = readFileSync(new URL("../dist-standalone/techniques.js", import.meta.url), "utf8");
const out = new URL("../../docs/technique-demos/", import.meta.url);
mkdirSync(out, { recursive: true });
const html = `<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RallyIQ 动作演示 · 李宇轩教学要点</title><meta name="claude:search" content="羽毛球技术动作的火柴人关节动画合集：选一个动作后可以播放、慢放、按阶段定格，拖动画面旋转视角，查看肘角和膝角读数、要点提示与常见错误。深色背景上的蓝色骨架线条和球拍、球的轨迹，类似动作捕捉骨架回放或技术示意动画。"></head><body>
<script>${js.replace(/<\/script/g, "<\\/script")}</script>
</body></html>
`;
writeFileSync(new URL("index.html", out), html);
console.log("wrote docs/technique-demos/index.html", html.length, "bytes");
