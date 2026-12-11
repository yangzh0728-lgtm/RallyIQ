import { useEffect, useRef } from "react";
import type { TechniqueDemo as Demo } from "../lib/technique";
import { mountDemoView } from "../lib/technique/view";

/** Stick-figure demo of one technique (canvas + phase cues), see lib/technique. */
export function TechniqueDemo({ demo }: { demo: Demo }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => (ref.current ? mountDemoView(ref.current, demo) : undefined), [demo]);
  return <div ref={ref} />;
}
