// How much of the video the workbench timeline shows, and what fits at that scale.

/** `all` is the whole video, `5m` / `1m` a window that follows the playhead, `rally` the current rally. */
export type TimelineView = "all" | "5m" | "1m" | "rally";

export const VIEW_LABEL: Record<TimelineView, string> = { all: "全场", "5m": "5 分钟", "1m": "1 分钟", rally: "当前回合" };

const WINDOW_MS: Partial<Record<TimelineView, number>> = { "5m": 300_000, "1m": 60_000 };

/** Length of a following window in ms, or null for the views that do not follow the playhead. */
export const windowSpan = (view: TimelineView): number | null => WINDOW_MS[view] ?? null;

/** A window is only offered when it is clearly shorter than the video. */
export function viewsFor(durationMs: number): TimelineView[] {
  const views: TimelineView[] = ["all"];
  if (durationMs > 450_000) views.push("5m");
  if (durationMs > 90_000) views.push("1m");
  views.push("rally");
  return views;
}

/**
 * A clip opens showing everything. A full match opens in a window, because over a whole match a rally is a few
 * pixels wide and its shots touch: five minutes where the page is wide enough for that, otherwise one.
 */
export function defaultView(durationMs: number, pageWidthPx = 1440): TimelineView {
  if (durationMs <= 450_000) return "all";
  return pageWidthPx >= 1100 ? "5m" : "1m";
}

/** Where a window of `span` starts so the playhead sits a tenth of the way in, kept inside the video. */
export function windowStart(t: number, span: number, durationMs: number): number {
  return Math.max(0, Math.min(durationMs - span, t - span * 0.1));
}

/** Below this many pixels per second neighbouring shots touch: they are drawn as hairlines and stop taking clicks. */
export const DENSE_PX_PER_S = 3;
/** From this many pixels per second there is room for a stroke name under each shot. */
export const TYPES_PX_PER_S = 36;

/**
 * How a rally block `widthPx` wide shows its number: with its normal padding, centred edge to edge, or not at
 * all. A digit is about 7 px wide in the block's type.
 */
export function rallyLabelRoom(widthPx: number, no: number): "roomy" | "snug" | "none" {
  const digits = 7 * String(no).length;
  return widthPx >= digits + 12 ? "roomy" : widthPx >= digits + 4 ? "snug" : "none";
}

/** Ruler steps in seconds, each with how many unlabelled subdivisions it gets. */
const RULER_STEPS: [number, number][] = [
  [0.1, 1], [0.2, 2], [0.5, 5], [1, 5], [2, 4], [5, 5], [10, 5], [15, 3], [30, 3], [60, 4], [120, 4], [300, 5], [600, 5], [900, 3], [1800, 3], [3600, 4],
];
const MAX_LABELS = 12;

function tickLabel(ms: number, fine: boolean): string {
  const m = Math.floor(ms / 60000);
  const s = (ms - m * 60000) / 1000;
  return fine ? `${m}:${s.toFixed(1).padStart(4, "0")}` : `${m}:${String(Math.round(s)).padStart(2, "0")}`;
}

/** Labelled ticks on a "nice" step (at most about MAX_LABELS across the visible range) plus minor ticks between them. */
export function rulerTicks(v0: number, v1: number): { major: { ms: number; label: string }[]; minor: number[] } {
  const span = v1 - v0;
  if (!(span > 0)) return { major: [], minor: [] };
  const [stepS, parts] = RULER_STEPS.find(([s]) => span / (s * 1000) <= MAX_LABELS) ?? RULER_STEPS[RULER_STEPS.length - 1];
  const step = Math.round(stepS * 1000);
  const sub = step / parts;
  const major: { ms: number; label: string }[] = [];
  const minor: number[] = [];
  for (let k = Math.ceil(v0 / sub - 1e-6); k * sub <= v1 + 1e-6; k++) {
    const ms = Math.round(k * sub);
    if (k % parts === 0) major.push({ ms, label: tickLabel(ms, stepS < 1) });
    else minor.push(ms);
  }
  return { major, minor };
}
