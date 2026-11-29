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
 * The widest view in which single shots can still be picked on a lane `laneWidthPx` wide: the whole video when
 * that is not dense (a clip), otherwise the longest window that is not (five minutes of a full match on a
 * laptop, one minute on a narrow lane). When every offered view is dense, the closest one.
 */
export function defaultView(durationMs: number, laneWidthPx = 1300): TimelineView {
  const options = viewsFor(durationMs).filter((v) => v !== "rally");
  return options.find((v) => (laneWidthPx / (windowSpan(v) ?? durationMs)) * 1000 >= DENSE_PX_PER_S) ?? options[options.length - 1];
}

/**
 * The rally the "当前回合" view shows: the one under the playhead, or between two rallies the nearer one (the
 * next one on a tie). It depends only on where the playhead is, so a jump across the match, or deleting the
 * rally under the playhead, lands on a rally next to the playhead instead of one visited earlier.
 */
export function focusRallyId(rallies: { rally_id: string; start_ms: number; end_ms: number }[], t: number): string | null {
  let best: string | null = null;
  let bestGap = Infinity;
  for (const r of rallies) {
    const gap = t < r.start_ms ? r.start_ms - t : t > r.end_ms ? t - r.end_ms : 0;
    if (gap < bestGap || (gap === bestGap && gap > 0)) {
      best = r.rally_id;
      bestGap = gap;
    }
  }
  return best;
}

/** Where a window of `span` starts so the playhead sits a tenth of the way in, kept inside the video. */
export function windowStart(t: number, span: number, durationMs: number): number {
  return Math.max(0, Math.min(durationMs - span, t - span * 0.1));
}

/** Below this many pixels per second neighbouring shots touch: they are drawn as hairlines and stop taking clicks. */
export const DENSE_PX_PER_S = 3;
/** From this many pixels per second there is room for a stroke name under each shot. */
export const TYPES_PX_PER_S = 36;

/** A shot marker is this wide, and takes clicks up to this far to either side of it when nothing else is near. */
export const SHOT_PX = 3;
export const SHOT_SLOP_PX = 5;

/**
 * How far to either side of its bar a shot marker takes clicks: the full slop when it stands alone, less when
 * the nearest shot is close, so that a click on one bar never lands on its neighbour's hit area.
 */
export function shotSlop(gapToNearestPx: number): number {
  return Math.max(0, Math.min(SHOT_SLOP_PX, (gapToNearestPx - SHOT_PX) / 2));
}

/** Which labels (centre `x` and width `w` in px, left to right) to draw so that none runs into the one before it. */
export function fitLabels(labels: { x: number; w: number }[], gapPx = 2): boolean[] {
  let right = -Infinity;
  return labels.map(({ x, w }) => {
    if (x - w / 2 < right + gapPx) return false;
    right = x + w / 2;
    return true;
  });
}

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
