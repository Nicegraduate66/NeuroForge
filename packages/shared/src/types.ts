export type Shape = number[];

export type DataKind = "tabular" | "image" | "text";

export type LayerKind =
  | "input"
  | "dense"
  | "conv2d"
  | "flatten"
  | "dropout"
  | "embedding"
  | "lstm"
  | "multiHeadAttention"
  | "addAndNorm"
  | "feedForward"
  | "transformerBlock"
  | "output";

export type ParamValue = string | number | boolean | number[];

export interface PortDef {
  id: string;
  label: string;
}

export interface NodeDef {
  id: string;
  kind: LayerKind;
  label: string;
  params: Record<string, ParamValue>;
  position: { x: number; y: number };
  templateId?: string;
  groupId?: string;
}

export interface EdgeDef {
  id: string;
  source: string;
  sourcePort: string;
  target: string;
  targetPort: string;
}

export interface TrainingConfig {
  task: "classification" | "regression";
  optimizer: "adam" | "sgd" | "adamw";
  learningRate: number;
  epochs: number;
  batchSize: number;
  loss: string;
  validationSplit: number;
}

export type TargetKind = "local" | "remote" | "colab";

export interface GraphSpec {
  version: 1;
  name: string;
  dataKind: DataKind;
  nodes: NodeDef[];
  edges: EdgeDef[];
  training: TrainingConfig;
  target: TargetKind;
  remoteUrl?: string;
}

export interface ValidationIssue {
  level: "error" | "warning";
  nodeId?: string;
  message: string;
}

export interface ValidationResult {
  ok: boolean;
  shapes: Record<string, { input: Shape | null; output: Shape | null }>;
  issues: ValidationIssue[];
}

export const PORT_DEFS: Record<LayerKind, { inputs: PortDef[]; outputs: PortDef[] }> = {
  input: { inputs: [], outputs: [{ id: "out", label: "data" }] },
  dense: { inputs: [{ id: "in", label: "in" }], outputs: [{ id: "out", label: "out" }] },
  conv2d: { inputs: [{ id: "in", label: "in" }], outputs: [{ id: "out", label: "out" }] },
  flatten: { inputs: [{ id: "in", label: "in" }], outputs: [{ id: "out", label: "out" }] },
  dropout: { inputs: [{ id: "in", label: "in" }], outputs: [{ id: "out", label: "out" }] },
  embedding: { inputs: [{ id: "in", label: "tokens" }], outputs: [{ id: "out", label: "out" }] },
  lstm: { inputs: [{ id: "in", label: "seq" }], outputs: [{ id: "out", label: "out" }] },
  multiHeadAttention: {
    inputs: [
      { id: "q", label: "query" },
      { id: "kv", label: "key/value" },
    ],
    outputs: [{ id: "out", label: "out" }],
  },
  addAndNorm: {
    inputs: [
      { id: "a", label: "residual" },
      { id: "b", label: "branch" },
    ],
    outputs: [{ id: "out", label: "out" }],
  },
  feedForward: { inputs: [{ id: "in", label: "in" }], outputs: [{ id: "out", label: "out" }] },
  transformerBlock: { inputs: [{ id: "in", label: "seq" }], outputs: [{ id: "out", label: "out" }] },
  output: { inputs: [{ id: "in", label: "in" }], outputs: [] },
};
