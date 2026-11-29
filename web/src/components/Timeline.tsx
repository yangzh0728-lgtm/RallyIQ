import { useEffect, useLayoutEffect, useRef, useState, type CSSProperties, type MouseEvent } from "react";
import type { PlaybackClock } from "../lib/clock";
import { formatMs } from "../lib/corrections";
import { colorOf } from "../lib/players";
import { SHOT_TYPE_COLOR, SHOT_TYPE_ZH, typeLabel } from "../lib/strokes";
import { DENSE_PX_PER_S, defaultView, rallyLabelRoom, rulerTicks, TYPES_PX_PER_S, VIEW_LABEL, viewsFor, windowSpan, windowStart, type TimelineView } from "../lib/timeline";
import type { Rally, ShotEvent } from "../lib/types";
import { useClockMs, useClockPlaying, useClockRate } from "../lib/useClock";
import { Icon } from "./ui";

interface Props {
  durationMs: number;
  rallies: Rally[];
  shots: ShotEvent[];
  clock: PlaybackClock;
  selectedRallyId: string | null;
  selectedShotId: string | null;
  onSelectRally: (id: string) => void;
  onSelectShot: (id: string) => void;
  rallyNo: (id: string) => number;
  fps: number;
}

const RATES = [0.25, 0.5, 1, 2];

/**
 * Transport and timeline. Only the timecode and the playheads follow the clock frame by frame; the lanes are
 * laid out again only when the visible range, the selection or the data changes, so a full match with a
 * thousand shots plays as smoothly as a clip.
 */
export function Timeline(p: Props) {
  const playing = useClockPlaying(p.clock);
  const rate = useClockRate(p.clock);
  const views = viewsFor(p.durationMs);
  const [view, setView] = useState<TimelineView>(() => defaultView(p.durationMs, window.innerWidth));

  // The rally view keeps showing the last rally while the playhead is between two rallies.
  const lastRally = useRef<string | null>(null);
  if (p.selectedRallyId) lastRally.current = p.selectedRallyId;
  const focus = p.rallies.find((r) => r.rally_id === lastRally.current);

  const span = windowSpan(view);
  const start = useFollowStart(p.clock, span, p.durationMs);
  const [v0, v1] =
    span !== null
      ? [start, Math.min(p.durationMs, start + span)]
      : view === "rally" && focus
        ? [Math.max(0, focus.start_ms - 1000), Math.min(p.durationMs, focus.end_ms + 1000)]
        : [0, p.durationMs];
  const partial = v0 > 0 || v1 < p.durationMs;

  const lane = useRef<HTMLDivElement>(null);
  const laneW = useWidth(lane);
  const pxPerS = (laneW / (v1 - v0)) * 1000;
  const dense = pxPerS < DENSE_PX_PER_S;
  const showTypes = pxPerS >= TYPES_PX_PER_S;

  const pct = (ms: number) => `${((ms - v0) / (v1 - v0)) * 100}%`;
  const ofAll = (ms: number) => `${(ms / p.durationMs) * 100}%`;
  const inView = (ms: number) => ms >= v0 && ms <= v1;
  const frameMs = 1000 / p.fps;
  const ticks = rulerTicks(v0, v1);
  // A label needs room to its right; the last few percent of the ruler only get the tick mark.
  const roomForLabel = (ms: number) => (ms - v0) / (v1 - v0) < 0.975;
  const seekIn = (from: number, to: number) => (e: MouseEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    p.clock.seek(from + ((e.clientX - r.left) / r.width) * (to - from));
  };

  return (
    <div className="tl-wrap">
      <div className="transport">
        <button className="play" aria-label={playing ? "暂停" : "播放"} title={playing ? "暂停（空格）" : "播放（空格）"} onClick={() => p.clock.toggle()}>
          <Icon name={playing ? "pause" : "play"} />
        </button>
        <div className="step-btns">
          <button className="icon-btn" title="上一帧 (←)" aria-label="上一帧" onClick={() => p.clock.seek(p.clock.ms - frameMs)}>
            <Icon name="stepBack" />
          </button>
          <button className="icon-btn" title="下一帧 (→)" aria-label="下一帧" onClick={() => p.clock.seek(p.clock.ms + frameMs)}>
            <Icon name="stepForward" />
          </button>
        </div>
        <Timecode clock={p.clock} durationMs={p.durationMs} />
        <div className="seg" role="group" aria-label="播放速度" title="播放速度">
          {RATES.map((r) => (
            <button key={r} className={rate === r ? "on" : ""} aria-pressed={rate === r} onClick={() => p.clock.setRate(r)}>
              {r}×
            </button>
          ))}
        </div>
        <div className="seg" role="group" aria-label="时间轴范围" title="时间轴显示多长一段；5 分钟和 1 分钟会跟着播放位置翻页">
          {views.map((v) => (
            <button key={v} className={view === v ? "on" : ""} aria-pressed={view === v} disabled={v === "rally" && !focus} onClick={() => setView(v)}>
              {VIEW_LABEL[v]}
            </button>
          ))}
        </div>
        <span className="spacer" />
        <div className="keys">
          <span>
            <kbd>空格</kbd>播放
          </span>
          <span>
            <kbd>←</kbd>
            <kbd>→</kbd>逐帧
          </span>
          <span>
            <kbd>J</kbd>
            <kbd>K</kbd>上/下一拍
          </span>
          <span>
            <kbd>[</kbd>
            <kbd>]</kbd>上/下回合
          </span>
        </div>
      </div>
      <div className={`tl${showTypes ? " typed" : ""}`}>
        {partial && (
          <>
            <span className="tl-lane" aria-hidden="true">
              全场
            </span>
            <div className="tl-overview" title="整场比赛：亮框是下方显示的范围，点击跳转" onClick={seekIn(0, p.durationMs)}>
              {p.rallies.map((r) => (
                <i key={r.rally_id} className={`${r.status} ${r.source}`} style={{ left: ofAll(r.start_ms), width: ofAll(r.end_ms - r.start_ms) }} />
              ))}
              <div className="win" style={{ left: ofAll(v0), width: ofAll(v1 - v0) }} />
              <Playhead clock={p.clock} v0={0} v1={p.durationMs} />
            </div>
          </>
        )}
        <span />
        <div className="tl-ruler" aria-hidden="true">
          {ticks.minor.map((ms) => (
            <i key={ms} style={{ left: pct(ms) }} />
          ))}
          {ticks.major.map((m) => (
            <span key={m.ms} style={{ left: pct(m.ms) }}>
              {roomForLabel(m.ms) ? m.label : ""}
            </span>
          ))}
        </div>
        <div className="tl-lanes" aria-hidden="true">
          <span>回合</span>
          <span>击球</span>
        </div>
        <div ref={lane} className={`timeline${dense ? " dense" : ""}`} onClick={seekIn(v0, v1)}>
          {p.rallies
            .filter((r) => r.end_ms >= v0 && r.start_ms <= v1)
            .map((r) => {
              const from = Math.max(v0, r.start_ms);
              const to = Math.min(v1, r.end_ms);
              const no = p.rallyNo(r.rally_id);
              const room = rallyLabelRoom(((to - from) / 1000) * pxPerS, no);
              return (
                <div
                  key={r.rally_id}
                  className={`tl-rally ${r.status} ${r.source}${r.rally_id === p.selectedRallyId ? " selected" : ""}${room === "roomy" ? "" : ` ${room === "snug" ? "snug" : "slim"}`}`}
                  style={{ left: pct(from), width: `${((to - from) / (v1 - v0)) * 100}%`, ...(r.winner ? { "--wc": colorOf(r.winner) } : null) } as CSSProperties}
                  title={`回合 ${no} · ${formatMs(r.start_ms)}–${formatMs(r.end_ms)}${r.status === "needs_review" ? " · 待复核" : ""}`}
                  onClick={(e) => {
                    e.stopPropagation();
                    p.onSelectRally(r.rally_id);
                  }}
                >
                  {room === "none" ? "" : no}
                </div>
              );
            })}
          {p.shots
            .filter((s) => inView(s.t_ms))
            .map((s) => (
              <div
                key={s.shot_id}
                className={`tl-shot ${s.status}${s.shot_id === p.selectedShotId ? " selected" : ""}`}
                style={{ left: pct(s.t_ms), background: colorOf(s.hitter) }}
                title={`${formatMs(s.t_ms)} · ${s.hitter ?? "击球者未知"} · 置信度 ${Math.round(s.confidence * 100)}%${
                  s.stroke ? ` · ${typeLabel(s.shot_type)}${s.stroke.source === "model" && s.stroke.status !== "ok" ? "（类型待复核）" : ""}` : ""
                }`}
                onClick={(e) => {
                  e.stopPropagation();
                  p.onSelectShot(s.shot_id);
                }}
              />
            ))}
          {showTypes &&
            p.shots
              .filter((s) => inView(s.t_ms) && s.shot_type)
              .map((s) => (
                <span key={`t-${s.shot_id}`} className="tl-type" style={{ left: pct(s.t_ms), color: SHOT_TYPE_COLOR[s.shot_type!] }}>
                  {SHOT_TYPE_ZH[s.shot_type!]}
                </span>
              ))}
          <Playhead clock={p.clock} v0={v0} v1={v1} />
        </div>
      </div>
    </div>
  );
}

function Timecode({ clock, durationMs }: { clock: PlaybackClock; durationMs: number }) {
  const t = useClockMs(clock);
  return (
    <span className="timecode" aria-label="当前时间 / 总时长">
      {formatMs(t)} <span>/ {formatMs(durationMs)}</span>
    </span>
  );
}

function Playhead({ clock, v0, v1 }: { clock: PlaybackClock; v0: number; v1: number }) {
  const t = useClockMs(clock);
  if (t < v0 || t > v1) return null;
  return <div className="tl-head" style={{ left: `${((t - v0) / (v1 - v0)) * 100}%` }} />;
}

/**
 * Start of a `span`-long window that follows the playhead. It moves only when the playhead leaves it (playing
 * past the end, or a jump), so the lanes stay put between page turns. Null span: no window, always 0.
 */
function useFollowStart(clock: PlaybackClock, span: number | null, durationMs: number): number {
  const [, turnPage] = useState(0);
  const win = useRef<{ span: number | null; start: number }>({ span: null, start: 0 });
  // Placed while rendering, so a new span or a jump never shows one frame of the old window.
  if (span === null) win.current = { span, start: 0 };
  else {
    const t = clock.ms;
    const w = win.current;
    if (w.span !== span || t < w.start || t > w.start + span) win.current = { span, start: windowStart(t, span, durationMs) };
  }
  useEffect(() => {
    if (span === null) return;
    return clock.subscribe(() => {
      const t = clock.ms;
      const w = win.current;
      if (t < w.start || t > w.start + span) turnPage((n) => n + 1);
    });
  }, [clock, span]);
  return win.current.start;
}

/** Width of an element in CSS pixels, kept current as it resizes. Before the first measurement it assumes a typical lane. */
function useWidth(ref: { current: HTMLElement | null }): number {
  const [w, setW] = useState(1000);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const read = () => setW(Math.max(1, el.clientWidth));
    read();
    const ro = new ResizeObserver(read);
    ro.observe(el);
    return () => ro.disconnect();
  }, [ref]);
  return w;
}
