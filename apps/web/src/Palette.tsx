import { PORT_DEFS, TEMPLATES, type LayerKind } from "@neuroforge/shared";

const LAYERS: { kind: LayerKind; label: string; group: string }[] = [
  { kind: "input", label: "Input", group: "Core" },
  { kind: "dense", label: "Dense", group: "Core" },
  { kind: "dropout", label: "Dropout", group: "Core" },
  { kind: "flatten", label: "Flatten", group: "Core" },
  { kind: "output", label: "Output", group: "Core" },
  { kind: "conv2d", label: "Conv2D", group: "Vision" },
  { kind: "embedding", label: "Embedding", group: "Text" },
  { kind: "lstm", label: "LSTM", group: "Text" },
  { kind: "multiHeadAttention", label: "Multi-Head Attention", group: "Text" },
  { kind: "addAndNorm", label: "Add & Norm", group: "Text" },
  { kind: "feedForward", label: "Feed Forward", group: "Text" },
  { kind: "transformerBlock", label: "Transformer Block", group: "Text" },
];

export function Palette({ onAdd, onTemplate }: { onAdd: (k: LayerKind) => void; onTemplate: (id: string) => void }) {
  const groups = [...new Set(LAYERS.map((l) => l.group))];
  return (
    <aside className="palette">
      <h2>Layers</h2>
      {groups.map((g) => (
        <section key={g}>
          <h3>{g}</h3>
          <div className="palette-grid">
            {LAYERS.filter((l) => l.group === g).map((l) => (
              <button key={l.kind} className="palette-item" onClick={() => onAdd(l.kind)} title={PORT_DEFS[l.kind].inputs.length ? "Drag to connect inputs" : "Data entry point"}>
                {l.label}
              </button>
            ))}
          </div>
        </section>
      ))}
      <h2>Templates</h2>
      <div className="template-list">
        {TEMPLATES.map((t) => (
          <button key={t.id} className="template-item" onClick={() => onTemplate(t.id)} title={t.description}>
            <strong>{t.title}</strong>
            <span>{t.description}</span>
          </button>
        ))}
      </div>
    </aside>
  );
}
