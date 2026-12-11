import { defaultParams } from "./validate.ts";
import { PORT_DEFS, type EdgeDef, type GraphSpec, type LayerKind, type NodeDef } from "./types.ts";

let counter = 0;
export function nextId(prefix = "n"): string {
  counter += 1;
  return `${prefix}_${Date.now().toString(36)}_${counter.toString(36)}`;
}

export interface TemplateDef {
  id: string;
  title: string;
  description: string;
  layers: { kind: LayerKind; label: string }[];
}

export const TEMPLATES: TemplateDef[] = [
  {
    id: "transformer-block",
    title: "Transformer Block",
    description: "Attention + residual connections + feed-forward. Click each inner node to edit it.",
    layers: [
      { kind: "multiHeadAttention", label: "Multi-Head Attention" },
      { kind: "addAndNorm", label: "Add & Norm" },
      { kind: "feedForward", label: "Feed Forward" },
      { kind: "addAndNorm", label: "Add & Norm" },
    ],
  },
  {
    id: "encoder",
    title: "Encoder",
    description: "Embedding followed by two transformer blocks.",
    layers: [
      { kind: "embedding", label: "Embedding" },
      { kind: "transformerBlock", label: "Transformer Block 1" },
      { kind: "transformerBlock", label: "Transformer Block 2" },
    ],
  },
  {
    id: "classifier-head",
    title: "Classifier Head",
    description: "Flatten, dropout and an output layer.",
    layers: [
      { kind: "flatten", label: "Flatten" },
      { kind: "dropout", label: "Dropout" },
      { kind: "output", label: "Output" },
    ],
  },
];

export function makeNode(kind: LayerKind, label?: string, position = { x: 0, y: 0 }): NodeDef {
  return {
    id: nextId(kind),
    kind,
    label: label ?? kind,
    params: defaultParams(kind),
    position,
  };
}

export interface InstantiatedTemplate {
  nodes: NodeDef[];
  edges: EdgeDef[];
}

function edge(source: NodeDef, sourcePort: string, target: NodeDef, targetPort: string): EdgeDef {
  return {
    id: `e_${source.id}_${target.id}_${sourcePort}_${targetPort}_${nextId("e")}`,
    source: source.id,
    sourcePort,
    target: target.id,
    targetPort,
  };
}

function firstInputPort(kind: LayerKind): string {
  return PORT_DEFS[kind].inputs[0]?.id ?? "in";
}

export function instantiateTemplate(templateId: string, position: { x: number; y: number }): InstantiatedTemplate {
  const template = TEMPLATES.find((t) => t.id === templateId);
  if (!template) return { nodes: [], edges: [] };
  const groupId = nextId("group");
  const nodes = template.layers.map((layer, i) => ({
    ...makeNode(layer.kind, layer.label, { x: position.x + i * 210, y: position.y }),
    templateId,
    groupId,
  }));
  const edges = connectTemplateNodes(templateId, nodes);
  return { nodes, edges };
}

/** Pre-wire a template's internal nodes. Returns only edges between nodes in `nodes`. */
export function connectTemplateNodes(templateId: string, nodes: NodeDef[]): EdgeDef[] {
  const edges: EdgeDef[] = [];
  const firstInput = (n: NodeDef) => firstInputPort(n.kind);

  if (templateId === "transformer-block") {
    const [attention, norm1, ff, norm2] = nodes;
    if (attention && norm1 && ff && norm2) {
      edges.push(edge(attention, "out", norm1, "b"));
      edges.push(edge(norm1, "out", ff, firstInput(ff)));
      edges.push(edge(ff, "out", norm2, "b"));
    }
  } else if (templateId === "encoder") {
    for (let i = 0; i < nodes.length - 1; i += 1) {
      edges.push(edge(nodes[i]!, "out", nodes[i + 1]!, firstInput(nodes[i + 1]!)));
    }
  } else if (templateId === "classifier-head") {
    for (let i = 0; i < nodes.length - 1; i += 1) {
      edges.push(edge(nodes[i]!, "out", nodes[i + 1]!, firstInput(nodes[i + 1]!)));
    }
  }
  return edges;
}

export function blankSpec(): GraphSpec {
  const input = makeNode("input", "Input", { x: 40, y: 160 });
  const output = makeNode("output", "Output", { x: 620, y: 160 });
  return {
    version: 1,
    name: "Untitled model",
    dataKind: "tabular",
    nodes: [input, output],
    edges: [],
    training: {
      task: "classification",
      optimizer: "adam",
      learningRate: 0.001,
      epochs: 10,
      batchSize: 32,
      loss: "cross_entropy",
      validationSplit: 0.2,
    },
    target: "local",
  };
}
