import { type Connection, type Edge, type EdgeChange, type Node, type NodeChange } from "@xyflow/react";
import { useCallback, useMemo, useState } from "react";
import {
  blankSpec,
  instantiateTemplate,
  makeNode,
  PORT_DEFS,
  validate,
  type GraphSpec,
  type LayerKind,
  type NodeDef,
  type ParamValue,
  type TrainingConfig,
  type ValidationResult,
  type TargetKind,
} from "@neuroforge/shared";

export interface LayerNodeData extends Record<string, unknown> {
  kind: LayerKind;
  label: string;
  params: Record<string, ParamValue>;
  groupId?: string;
  templateId?: string;
  shape?: string;
  issue?: string;
  activated: number;
}

export interface TrainEvent {
  type: "status" | "metric" | "log" | "activation" | "done" | "error";
  message?: string;
  epoch?: number;
  loss?: number;
  accuracy?: number;
  nodeId?: string;
  value?: number;
}

export interface MetricPoint {
  epoch: number;
  loss: number;
  accuracy: number;
}

export function useForge() {
  const initial = useMemo(() => blankSpec(), []);
  const [spec, setSpec] = useState<GraphSpec>(initial);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [menuOpen, setMenuOpen] = useState(false);
  const [target, setTarget] = useState<TargetKind>("local");
  const [remoteUrl, setRemoteUrl] = useState("http://localhost:8000");
  const [metrics, setMetrics] = useState<MetricPoint[]>([]);
  const [logs, setLogs] = useState<string[]>([]);
  const [status, setStatus] = useState<string>("Idle - build your graph, then hit Train");
  const [training, setTraining] = useState(false);
  const [activations, setActivations] = useState<Record<string, number>>({});

  const validation: ValidationResult = useMemo(() => validate(spec), [spec]);

  const nodes: Node<LayerNodeData>[] = useMemo(
    () =>
      spec.nodes.map((n) => {
        const issue = validation.issues.find((i) => i.nodeId === n.id);
        const shape = validation.shapes[n.id]?.output;
        return {
          id: n.id,
          type: "layer",
          position: n.position,
          data: {
            kind: n.kind,
            label: n.label,
            params: n.params,
            groupId: n.groupId,
            templateId: n.templateId,
            shape: shape ? `[${shape.join(", ")}]` : undefined,
            issue: issue?.message,
            activated: activations[n.id] ?? 0,
          },
        };
      }),
    [spec.nodes, validation, activations],
  );

  const edges: Edge[] = useMemo(
    () =>
      spec.edges.map((e) => ({
        id: e.id,
        source: e.source,
        sourceHandle: e.sourcePort,
        target: e.target,
        targetHandle: e.targetPort,
        animated: true,
      })),
    [spec.edges],
  );

  const onNodesChange = useCallback(
    (changes: NodeChange<Node<LayerNodeData>>[]) => {
      const moves = changes.filter(
        (c): c is Extract<NodeChange<Node<LayerNodeData>>, { type: "position" }> => c.type === "position" && !!c.position,
      );
      if (moves.length === 0) return;
      setSpec((s) => ({
        ...s,
        nodes: s.nodes.map((n) => {
          const move = moves.find((m) => m.id === n.id);
          return move ? { ...n, position: move.position! } : n;
        }),
      }));
    },
    [],
  );

  const onEdgesChange = useCallback(
    (changes: EdgeChange<Edge>[]) => {
      const removes = changes.filter((c) => c.type === "remove").map((c) => c.id);
      if (removes.length === 0) return;
      setSpec((s) => ({ ...s, edges: s.edges.filter((e) => !removes.includes(e.id)) }));
    },
    [],
  );

  const onConnect = useCallback((c: Connection) => {
    const exists = spec.edges.some(
      (e) => e.source === c.source && e.target === c.target && e.sourcePort === c.sourceHandle && e.targetPort === c.targetHandle,
    );
    if (exists || !c.source || !c.target) return;
    const edge = {
      id: `e_${c.source}_${c.target}_${c.sourceHandle}_${c.targetHandle}_${Math.random().toString(36).slice(2, 7)}`,
      source: c.source,
      sourcePort: c.sourceHandle ?? "out",
      target: c.target,
      targetPort: c.targetHandle ?? "in",
    };
    setSpec((s) => ({ ...s, edges: [...s.edges, edge] }));
  }, [spec.edges]);

  const addLayer = useCallback((kind: LayerKind, position?: { x: number; y: number }) => {
    const count = spec.nodes.filter((n) => n.kind === kind).length;
    const node = makeNode(kind, `${kind}${count ? ` ${count + 1}` : ""}`, {
      x: position?.x ?? 120 + (spec.nodes.length % 4) * 180,
      y: position?.y ?? 380 + Math.floor(spec.nodes.length / 4) * 110,
    });
    setSpec((s) => ({ ...s, nodes: [...s.nodes, node] }));
    setSelectedId(node.id);
  }, [spec.nodes]);

  const addTemplate = useCallback((templateId: string, position?: { x: number; y: number }) => {
    const added = instantiateTemplate(templateId, position ?? { x: 120 + (spec.nodes.length % 3) * 200, y: 380 });
    setSpec((s) => ({ ...s, nodes: [...s.nodes, ...added.nodes], edges: [...s.edges, ...added.edges] }));
    if (added.nodes[0]) setSelectedId(added.nodes[0].id);
  }, [spec.nodes.length]);

  const updateParam = useCallback((id: string, key: string, value: ParamValue) => {
    setSpec((s) => ({
      ...s,
      nodes: s.nodes.map((n) => (n.id === id ? { ...n, params: { ...n.params, [key]: value } } : n)),
    }));
  }, []);

  const updateLabel = useCallback((id: string, label: string) => {
    setSpec((s) => ({ ...s, nodes: s.nodes.map((n) => (n.id === id ? { ...n, label } : n)) }));
  }, []);

  const updateTraining = useCallback((patch: Partial<TrainingConfig>) => {
    setSpec((s) => ({ ...s, training: { ...s.training, ...patch } }));
  }, []);

  const deleteSelected = useCallback(() => {
    if (!selectedId) return;
    setSpec((s) => ({
      ...s,
      nodes: s.nodes.filter((n) => n.id !== selectedId),
      edges: s.edges.filter((e) => e.source !== selectedId && e.target !== selectedId),
    }));
    setSelectedId(null);
  }, [selectedId]);

  const ungroup = useCallback(() => {
    const node = spec.nodes.find((n) => n.id === selectedId);
    if (!node?.groupId) return;
    const group = node.groupId;
    setSpec((s) => ({
      ...s,
      nodes: s.nodes.map((n) =>
        n.groupId === group ? { ...n, groupId: undefined, templateId: undefined } : n,
      ),
    }));
  }, [spec.nodes, selectedId]);

  const handleEvent = useCallback((e: TrainEvent) => {
    if (e.type === "status") setStatus(e.message ?? "Training");
    if (e.type === "log") setLogs((l) => [...l.slice(-199), e.message ?? ""]);
    if (e.type === "metric" && e.epoch !== undefined) {
      setMetrics((m) => [...m, { epoch: e.epoch!, loss: e.loss ?? 0, accuracy: e.accuracy ?? 0 }]);
    }
    if (e.type === "activation" && e.nodeId) {
      setActivations((a) => ({ ...a, [e.nodeId!]: e.value ?? 0 }));
    }
    if (e.type === "error") {
      setStatus(e.message ?? "Training failed");
      setTraining(false);
    }
    if (e.type === "done") {
      setStatus("Training complete");
      setTraining(false);
    }
  }, []);

  const selected: NodeDef | undefined = spec.nodes.find((n) => n.id === selectedId);
  const ports = selected ? PORT_DEFS[selected.kind] : null;

  return {
    spec, setSpec, nodes, edges, onNodesChange, onEdgesChange, onConnect,
    addLayer, addTemplate, updateParam, updateLabel, updateTraining, deleteSelected, ungroup,
    selectedId, setSelectedId, selected, ports,
    validation, menuOpen, setMenuOpen, target, setTarget, remoteUrl, setRemoteUrl,
    metrics, setMetrics, logs, setLogs, status, training, setTraining, activations, setActivations, handleEvent,
  };
}

export type Forge = ReturnType<typeof useForge>;
