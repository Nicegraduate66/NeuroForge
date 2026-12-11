import assert from "node:assert/strict";
import test from "node:test";
import { blankSpec, instantiateTemplate, makeNode, validate, type GraphSpec } from "../src/index.ts";

function connect(spec: GraphSpec, from: string, to: string, toPort = "in") {
  spec.edges.push({ id: `e_${from}_${to}_${toPort}`, source: from, sourcePort: "out", target: to, targetPort: toPort });
}

test("blank spec reports missing connections", () => {
  const result = validate(blankSpec());
  assert.equal(result.ok, false);
  assert.ok(result.issues.some((i) => i.message.includes("not connected")));
});

test("valid dense pipeline passes and infers shapes", () => {
  const spec = blankSpec();
  const dense = makeNode("dense", "Hidden", { x: 330, y: 160 });
  spec.nodes.splice(1, 0, dense);
  connect(spec, spec.nodes[0].id, dense.id);
  connect(spec, dense.id, spec.nodes[2].id);
  const result = validate(spec);
  assert.equal(result.ok, true, JSON.stringify(result.issues));
  assert.deepEqual(result.shapes[dense.id].output, [32]);
});

test("dense after non-flattened data is explained", () => {
  const spec = blankSpec();
  spec.nodes[0].params = { shape: [28, 28, 1] };
  const conv = makeNode("conv2d", "Conv", { x: 200, y: 160 });
  const dense = makeNode("dense", "Dense", { x: 400, y: 160 });
  spec.nodes = [spec.nodes[0], conv, dense, spec.nodes[1]];
  connect(spec, spec.nodes[0].id, conv.id);
  connect(spec, conv.id, dense.id);
  const result = validate(spec);
  assert.ok(result.issues.some((i) => i.message.includes("Flatten")));
});

test("transformer template expands into editable grouped nodes with internal edges", () => {
  const { nodes, edges } = instantiateTemplate("transformer-block", { x: 0, y: 0 });
  assert.equal(nodes.length, 4);
  assert.equal(nodes[0].kind, "multiHeadAttention");
  assert.ok(nodes.every((n) => n.groupId && n.groupId === nodes[0].groupId));
  assert.equal(edges.length, 3);
  assert.ok(edges.every((e) => nodes.some((n) => n.id === e.source) && nodes.some((n) => n.id === e.target)));
  assert.ok(edges.some((e) => e.targetPort === "b"), "residual connections target the Add & Norm branch port");
});

test("classifier head template pre-connects flatten -> dropout -> output", () => {
  const { nodes, edges } = instantiateTemplate("classifier-head", { x: 0, y: 0 });
  assert.equal(nodes.length, 3);
  assert.equal(edges.length, 2);
  assert.equal(edges[0]!.source, nodes[0]!.id);
  assert.equal(edges[1]!.target, nodes[2]!.id);
});
