import { Handle, Position, type Node, type NodeProps } from "@xyflow/react";
import { PORT_DEFS } from "@neuroforge/shared";
import type { LayerNodeData } from "./useForge";

const ACCENTS: Record<string, string> = {
  input: "#22c55e",
  output: "#f97316",
  dense: "#38bdf8",
  conv2d: "#38bdf8",
  flatten: "#94a3b8",
  dropout: "#a78bfa",
  embedding: "#f472b6",
  lstm: "#fbbf24",
  multiHeadAttention: "#c084fc",
  addAndNorm: "#c084fc",
  feedForward: "#c084fc",
  transformerBlock: "#c084fc",
};

export function LayerNode({ data, selected }: NodeProps<Node<LayerNodeData>>) {
  const defs = PORT_DEFS[data.kind];
  const accent = ACCENTS[data.kind] ?? "#64748b";
  const glow = data.activated > 0.05;
  return (
    <div
      className={`layer-node${selected ? " selected" : ""}${glow ? " glow" : ""}`}
      style={{ "--accent": accent, "--glow": data.activated } as React.CSSProperties}
    >
      {defs.inputs.map((p, i) => (
        <Handle
          key={p.id}
          type="target"
          position={Position.Left}
          id={p.id}
          style={{ top: `${28 + i * 20}px` }}
          title={p.label}
        />
      ))}
      <div className="node-kind">
        {data.kind.replace(/([A-Z])/g, " $1")}
        {data.groupId && <span className="group-tag" title="Part of a template group">grouped</span>}
      </div>
      <div className="node-label">{data.label}</div>
      {data.shape && <div className="node-shape">{data.shape}</div>}
      {data.issue && <div className="node-issue" title={data.issue}>!</div>}
      {defs.outputs.map((p, i) => (
        <Handle
          key={p.id}
          type="source"
          position={Position.Right}
          id={p.id}
          style={{ top: `${28 + i * 20}px` }}
          title={p.label}
        />
      ))}
    </div>
  );
}
