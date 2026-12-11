import { TEMPLATES, type LayerKind, type ParamValue } from "@neuroforge/shared";
import type { Forge } from "./useForge";

const NUMERIC_HINTS: Record<string, { min: number; max: number; step: number }> = {
  features: { min: 1, max: 10000, step: 1 },
  units: { min: 1, max: 4096, step: 1 },
  filters: { min: 1, max: 1024, step: 1 },
  kernel: { min: 1, max: 11, step: 1 },
  rate: { min: 0, max: 0.9, step: 0.05 },
  vocabSize: { min: 1, max: 1000000, step: 1 },
  dim: { min: 1, max: 2048, step: 1 },
  heads: { min: 1, max: 32, step: 1 },
  keyDim: { min: 1, max: 512, step: 1 },
  hidden: { min: 1, max: 4096, step: 1 },
  learningRate: { min: 0.000001, max: 1, step: 0.0001 },
  epochs: { min: 1, max: 1000, step: 1 },
  batchSize: { min: 1, max: 1024, step: 1 },
  validationSplit: { min: 0, max: 0.9, step: 0.05 },
};

export function Inspector({ forge }: { forge: Forge }) {
  const { selected, updateParam, updateLabel, updateTraining, spec, setSelectedId, deleteSelected, ungroup, ports } = forge;

  if (!selected) {
    return (
      <aside className="inspector empty">
        <h2>Inspector</h2>
        <p>Click a node on the canvas to edit its settings.</p>
        <div className="tip">
          <strong>Tip</strong>
          <span>Drag from a node's right-hand dot to another node's left-hand dot to connect layers.</span>
        </div>
      </aside>
    );
  }

  const groupNodes = selected.groupId ? spec.nodes.filter((n) => n.groupId === selected.groupId) : [];
  const template = TEMPLATES.find((t) => t.id === selected.templateId);

  return (
    <aside className="inspector">
      <h2>Inspector</h2>
      <div className="inspector-head">
        <span className="badge">{selected.kind}</span>
        {selected.groupId && <span className="badge group">part of {template?.title ?? "template"}</span>}
        <div className="node-actions">
          {selected.groupId && <button className="small" onClick={ungroup} title="Detach this node from its template group">Ungroup</button>}
          <button className="small danger" onClick={deleteSelected} title="Delete this node and its connections">Delete</button>
        </div>
      </div>
      {ports && (ports.inputs.length > 0 || ports.outputs.length > 0) && (
        <div className="port-guide">
          <span>
            <strong>In:</strong> {ports.inputs.map((p) => p.label).join(", ") || "none"}
          </span>
          <span>
            <strong>Out:</strong> {ports.outputs.map((p) => p.label).join(", ") || "none"}
          </span>
        </div>
      )}
      <label className="field">
        <span>Name</span>
        <input value={selected.label} onChange={(e) => updateLabel(selected.id, e.target.value)} />
      </label>

      {groupNodes.length > 1 && (
        <div className="subcomponents">
          <h3>Inside this group</h3>
          <p className="muted">Click a sub-component to edit its own settings.</p>
          {groupNodes.map((n) => (
            <button
              key={n.id}
              className={`subcomponent${n.id === selected.id ? " active" : ""}`}
              onClick={() => setSelectedId(n.id)}
            >
              <span>{n.label}</span>
              <span className="badge">{n.kind}</span>
            </button>
          ))}
        </div>
      )}

      <h3>Parameters</h3>
      {Object.entries(selected.params).length === 0 && <p className="muted">No parameters for this layer.</p>}
      {Object.entries(selected.params).map(([key, value]) => (
        <ParamField key={key} name={key} value={value} onChange={(v) => updateParam(selected.id, key, v)} />
      ))}

      <div className="training-panel">
        <h3>Training</h3>
        <label className="field">
          <span>Task</span>
          <select value={spec.training.task} onChange={(e) => updateTraining({ task: e.target.value as "classification" | "regression" })}>
            <option value="classification">Classification</option>
            <option value="regression">Regression</option>
          </select>
        </label>
        <label className="field">
          <span>Optimizer</span>
          <select
            value={spec.training.optimizer}
            onChange={(e) => updateTraining({ optimizer: e.target.value as "adam" | "sgd" | "adamw" })}
          >
            <option value="adam">Adam</option>
            <option value="sgd">SGD</option>
            <option value="adamw">AdamW</option>
          </select>
        </label>
        {(["learningRate", "epochs", "batchSize", "validationSplit"] as const).map((key) => (
          <ParamField
            key={key}
            name={key}
            value={spec.training[key]}
            onChange={(v) => updateTraining({ [key]: Number(v) })}
          />
        ))}
      </div>
    </aside>
  );
}

function ParamField({
  name,
  value,
  onChange,
}: {
  name: string;
  value: ParamValue;
  onChange: (v: ParamValue) => void;
}) {
  const label = name.replace(/([A-Z])/g, " $1").replace(/^./, (c) => c.toUpperCase());
  if (typeof value === "boolean") {
    return (
      <label className="field row">
        <span>{label}</span>
        <input type="checkbox" checked={value} onChange={(e) => onChange(e.target.checked)} />
      </label>
    );
  }
  if (typeof value === "number") {
    const hint = NUMERIC_HINTS[name] ?? { min: 0, max: 100000, step: 1 };
    return (
      <label className="field">
        <span>{label}</span>
        <input
          type="number"
          min={hint.min}
          max={hint.max}
          step={hint.step}
          value={value}
          onChange={(e) => onChange(Number(e.target.value))}
        />
      </label>
    );
  }
  if (Array.isArray(value)) {
    return (
      <label className="field">
        <span>{label} (comma separated)</span>
        <input value={value.join(", ")} onChange={(e) => onChange(e.target.value.split(",").map((x) => Number(x.trim())))} />
      </label>
    );
  }
  return (
    <label className="field">
      <span>{label}</span>
      <input value={value} onChange={(e) => onChange(e.target.value)} />
    </label>
  );
}

export function kindLabel(kind: LayerKind): string {
  return kind.replace(/([A-Z])/g, " $1");
}
