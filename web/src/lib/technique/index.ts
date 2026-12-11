import { DEMOS } from "./demos";
import type { TechniqueDemo } from "./types";

export { DEMOS };
export type { TechniqueDemo };

export const demoById = (id: string): TechniqueDemo | undefined => DEMOS.find((d) => d.id === id);

/** Demos that illustrate a coaching note (note ids look like `liyuxuan-bili-<BV>`). */
export function demosForNote(noteId: string): TechniqueDemo[] {
  const bv = noteId.split("-").pop() ?? "";
  return DEMOS.filter((d) => d.sources.some((s) => s.bv === bv));
}

/** Demos for a list of coaching note ids, de-duplicated, in note order. */
export function demosForNotes(noteIds: string[]): TechniqueDemo[] {
  const out: TechniqueDemo[] = [];
  for (const id of noteIds) for (const d of demosForNote(id)) if (!out.includes(d)) out.push(d);
  return out;
}

export const demoHref = (d: TechniqueDemo) => `#/techniques/${d.id}`;
