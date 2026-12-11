import { PORT_DEFS, type GraphSpec, type LayerKind, type Shape, type ValidationIssue, type ValidationResult } from "./types.ts";

const DEFAULT_PARAMS: Record<LayerKind, Record<string, number | string | boolean>> = {
  input: { features: 4 },
  dense: { units: 32, activation: "relu" },
  conv2d: { filters: 32, kernel: 3 },
  flatten: {},
  dropout: { rate: 0.2 },
  embedding: { vocabSize: 1000, dim: 64 },
  lstm: { units: 64 },
  multiHeadAttention: { heads: 4, keyDim: 16 },
  addAndNorm: {},
  feedForward: { hidden: 128 },
  transformerBlock: { heads: 4, keyDim: 16, hidden: 128 },
  output: { units: 2, activation: "softmax" },
};

export function defaultParams(kind: LayerKind): Record<string, number | string | boolean> {
  return { ...DEFAULT_PARAMS[kind] };
}

function incoming(spec: GraphSpec, nodeId: string, port: string): string | undefined {
  return spec.edges.find((e) => e.target === nodeId && e.targetPort === port)?.source;
}

function transform(kind: LayerKind, params: Record<string, unknown>, input: Shape | null): Shape | null {
  const n = (k: string, fallback: number) => Number(params[k] ?? fallback);
  if (kind === "input") {
    const explicit = params["shape"];
    return Array.isArray(explicit) ? (explicit as Shape) : [n("features", 4)];
  }
  if (input === null) return null;
  switch (kind) {
    case "dense":
      return input.length === 1 ? [n("units", 32)] : [input[0], n("units", 32)];
    case "conv2d":
      return input.length === 3
        ? [input[0] - (n("kernel", 3) - 1), input[1] - (n("kernel", 3) - 1), n("filters", 32)]
        : input;
    case "flatten":
      return [input.reduce((a, b) => a * b, 1)];
    case "dropout":
      return input;
    case "embedding":
      return [...input, n("dim", 64)];
    case "lstm":
      return input.length >= 2 ? [input[0], n("units", 64)] : [n("units", 64)];
    case "multiHeadAttention":
      return input;
    case "addAndNorm":
      return input;
    case "feedForward":
      return input.length >= 2 ? [input[0], n("hidden", 128)] : [n("hidden", 128)];
    case "transformerBlock":
      return input;
    case "output":
      return [n("units", 2)];
  }
}

export function validate(spec: GraphSpec): ValidationResult {
  const issues: ValidationIssue[] = [];
  const shapes: ValidationResult["shapes"] = {};
  const byId = new Map(spec.nodes.map((n) => [n.id, n]));
  const inputs = spec.nodes.filter((n) => n.kind === "input");
  const outputs = spec.nodes.filter((n) => n.kind === "output");

  if (inputs.length === 0) issues.push({ level: "error", message: "Add an Input node - every model needs an entry point." });
  if (outputs.length === 0) issues.push({ level: "error", message: "Add an Output node - every model needs a prediction." });

  for (const node of spec.nodes) {
    const defs = PORT_DEFS[node.kind];
    for (const port of defs.inputs) {
      const src = incoming(spec, node.id, port.id);
      if (!src) {
        issues.push({
          level: "error",
          nodeId: node.id,
          message: `${node.label}: "${port.label}" input is not connected. Drag from an output port to connect it.`,
        });
      }
    }
  }

  const visiting = new Set<string>();
  const memo = new Map<string, Shape | null>();
  const resolve = (id: string): Shape | null => {
    const node = byId.get(id);
    if (!node) return null;
    if (memo.has(id)) return memo.get(id)!;
    if (visiting.has(id)) {
      issues.push({ level: "error", nodeId: id, message: `${node.label}: cycle detected in the graph.` });
      return null;
    }
    visiting.add(id);
    const defs = PORT_DEFS[node.kind];
    let input: Shape | null = null;
    if (node.kind === "input") {
      input = transform(node.kind, node.params, null);
    } else {
      const first = defs.inputs[0];
      const src = first ? incoming(spec, id, first.id) : undefined;
      input = src ? resolve(src) : null;
      if (node.kind === "dense" && input && input.length !== 1) {
        issues.push({
          level: "error",
          nodeId: id,
          message: `${node.label}: Dense needs a flattened input. Add a Flatten node before it.`,
        });
      }
      if (node.kind === "conv2d" && input && input.length !== 3) {
        issues.push({
          level: "error",
          nodeId: id,
          message: `${node.label}: Conv2D expects image data shaped [height, width, channels].`,
        });
      }
      if (node.kind === "output" && input && input.length !== 1) {
        issues.push({
          level: "error",
          nodeId: id,
          message: `${node.label}: Output expects a flat vector. Add a Flatten node first.`,
        });
      }
    }
    const output = transform(node.kind, node.params, input);
    visiting.delete(id);
    memo.set(id, output);
    shapes[id] = { input, output };
    return output;
  };

  for (const node of spec.nodes) resolve(node.id);

  return { ok: !issues.some((i) => i.level === "error"), shapes, issues };
}
