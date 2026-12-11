import { TechniqueDemo } from "../components/TechniqueDemo";
import { DEMOS, demoById, demoHref } from "../lib/technique";

/** #/techniques[/<id>]: stick-figure demos of the coaching techniques. */
export function Techniques({ id }: { id: string | null }) {
  const demo = (id && demoById(id)) || DEMOS[0];
  const groups = [...new Set(DEMOS.map((d) => d.group))];
  return (
    <main className="page wide">
      <div className="card">
        <h2>动作演示 · 火柴人关节动画</h2>
        <p className="muted small" style={{ marginTop: 0 }}>
          根据李宇轩教练 B 站教学视频整理的技术要点，用和工作台一样的骨架（COCO-17 关节）手工编排的示意动画。拖动画面可旋转视角，点右侧阶段可定格。
        </p>
        <div className="technique-tabs">
          {groups.map((g) => (
            <div key={g} className="row">
              <span className="muted small" style={{ width: 70 }}>
                {g}
              </span>
              {DEMOS.filter((d) => d.group === g).map((d) => (
                <a key={d.id} className={`chip${d.id === demo.id ? " active" : ""}`} href={demoHref(d)} title={d.name}>
                  {d.name.split("：")[0]}
                </a>
              ))}
            </div>
          ))}
        </div>
      </div>
      <div className="card">
        <TechniqueDemo key={demo.id} demo={demo} />
      </div>
    </main>
  );
}
