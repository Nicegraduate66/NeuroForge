import { useState } from "react";
import { TEMPLATES, type LayerKind } from "@neuroforge/shared";

const LAYERS: { kind: LayerKind; label: string; group: string; icon: string; description: string }[] = [
  { kind: "input", label: "Input", group: "Core", icon: "in", description: "Where data enters the model" },
  { kind: "dense", label: "Dense", group: "Core", icon: "D", description: "Fully connected layer" },
  { kind: "dropout", label: "Dropout", group: "Core", icon: "⤫", description: "Regularization" },
  { kind: "flatten", label: "Flatten", group: "Core", icon: "≡", description: "Reshape to a flat vector" },
  { kind: "output", label: "Output", group: "Core", icon: "out", description: "Final prediction" },
  { kind: "conv2d", label: "Conv2D", group: "Vision", icon: "▦", description: "Convolution for images" },
  { kind: "embedding", label: "Embedding", group: "Text", icon: "E", description: "Turn tokens into vectors" },
  { kind: "lstm", label: "LSTM", group: "Text", icon: "↻", description: "Recurrent sequence layer" },
  { kind: "multiHeadAttention", label: "Multi-Head Attention", group: "Text", icon: "MHA", description: "Attention mechanism" },
  { kind: "addAndNorm", label: "Add & Norm", group: "Text", icon: "+N", description: "Residual connection + norm" },
  { kind: "feedForward", label: "Feed Forward", group: "Text", icon: "FF", description: "Position-wise network" },
  { kind: "transformerBlock", label: "Transformer Block", group: "Text", icon: "TB", description: "Full transformer block" },
];

interface PaletteProps {
  onAdd: (k: LayerKind, position?: { x: number; y: number }) => void;
  onTemplate: (id: string, position?: { x: number; y: number }) => void;
}

export function Palette({ onAdd, onTemplate }: PaletteProps) {
  const [query, setQuery] = useState("");
  const q = query.trim().toLowerCase();
  const matches = LAYERS.filter((l) => !q || l.label.toLowerCase().includes(q) || l.group.toLowerCase().includes(q));
  const templates = TEMPLATES.filter(
    (t) => !q || t.title.toLowerCase().includes(q) || t.description.toLowerCase().includes(q),
  );
  const groups = [...new Set(matches.map((l) => l.group))];

  const dragLayer = (e: React.DragEvent, payload: string) => {
    e.dataTransfer.setData("application/neuroforge", payload);
    e.dataTransfer.effectAllowed = "copy";
  };

  return (
    <aside className="palette">
      <div className="palette-search">
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Search layers..."
          aria-label="Search layers"
        />
        {q && <button onClick={() => setQuery("")} title="Clear search">×</button>}
      </div>

      <h2>Layers <span className="count">{matches.length}</span></h2>
      {groups.map((g) => (
        <section key={g}>
          <h3>{g}</h3>
          <div className="palette-grid">
            {matches.filter((l) => l.group === g).map((l) => (
              <button
                key={l.kind}
                className="palette-item"
                draggable
                onDragStart={(e) => dragLayer(e, JSON.stringify({ type: "layer", kind: l.kind }))}
                onClick={() => onAdd(l.kind)}
                title={`${l.description} - click or drag onto canvas`}
              >
                <span className="item-icon">{l.icon}</span>
                {l.label}
              </button>
            ))}
          </div>
        </section>
      ))}

      <h2>Templates <span className="count">{templates.length}</span></h2>
      <p className="muted small">Templates drop in pre-connected. Every node stays editable.</p>
      <div className="template-list">
        {templates.map((t) => (
          <button
            key={t.id}
            className="template-item"
            draggable
            onDragStart={(e) => dragLayer(e, JSON.stringify({ type: "template", id: t.id }))}
            onClick={() => onTemplate(t.id)}
            title={`${t.description} - click or drag onto canvas`}
          >
            <span className="template-head">
              <strong>{t.title}</strong>
              <span className="wired-badge">wired</span>
            </span>
            <span>{t.description}</span>
          </button>
        ))}
      </div>
    </aside>
  );
}
