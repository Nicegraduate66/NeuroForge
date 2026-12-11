import { Background, Controls, MiniMap, ReactFlow, ReactFlowProvider, useReactFlow } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { useCallback, useEffect, useRef, useState } from "react";
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Inspector } from "./Inspector";
import { LayerNode } from "./LayerNode";
import { Palette } from "./Palette";
import { useForge, type TrainEvent } from "./useForge";

const nodeTypes = { layer: LayerNode };

function Canvas({ forge }: { forge: ReturnType<typeof useForge> }) {
  const { screenToFlowPosition } = useReactFlow();
  return (
    <ReactFlow
      nodes={forge.nodes}
      edges={forge.edges}
      nodeTypes={nodeTypes}
      onNodesChange={forge.onNodesChange}
      onEdgesChange={forge.onEdgesChange}
      onConnect={forge.onConnect}
      onNodeClick={(_, node) => forge.setSelectedId(node.id)}
      onDrop={(event) => {
        event.preventDefault();
        const raw = event.dataTransfer.getData("application/neuroforge");
        if (!raw) return;
        try {
          const payload = JSON.parse(raw) as { type: string; kind?: string; id?: string };
          const position = screenToFlowPosition({ x: event.clientX, y: event.clientY });
          if (payload.type === "layer" && payload.kind) forge.addLayer(payload.kind as never, position);
          if (payload.type === "template" && payload.id) forge.addTemplate(payload.id, position);
        } catch {
          forge.handleEvent({ type: "log", message: "Could not read the dragged item." });
        }
      }}
      onDragOver={(event) => {
        event.preventDefault();
        event.dataTransfer.dropEffect = "copy";
      }}
      onPaneClick={() => forge.setSelectedId(null)}
      fitView
      proOptions={{ hideAttribution: true }}
    >
      <Background />
      <Controls />
      <MiniMap />
    </ReactFlow>
  );
}

function AppInner() {
  const forge = useForge();
  const [dataSources, setDataSources] = useState<string[]>([]);
  const [scrapeUrl, setScrapeUrl] = useState("");
  const wsRef = useRef<WebSocket | null>(null);

  const connectWs = useCallback(() => {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${location.host}/ws/train`);
    ws.onmessage = (event) => {
      try {
        forge.handleEvent(JSON.parse(event.data) as TrainEvent);
      } catch {
        forge.handleEvent({ type: "log", message: event.data });
      }
    };
    wsRef.current = ws;
    return ws;
  }, [forge]);

  useEffect(() => {
    connectWs();
    return () => wsRef.current?.close();
  }, [connectWs]);

  const startTraining = async () => {
    if (!forge.validation.ok) {
      forge.handleEvent({ type: "error", message: "Fix the graph errors before training (see the issue panel)." });
      return;
    }
    forge.setTraining(true);
    forge.setMetrics([]);
    forge.setLogs([]);
    forge.setActivations({});
    forge.handleEvent({ type: "status", message: "Starting training..." });
    try {
      const res = await fetch("/api/train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          spec: { ...forge.spec, target: forge.target, remoteUrl: forge.remoteUrl },
          sources: dataSources,
        }),
      });
      if (!res.ok) {
        const text = await res.text();
        forge.handleEvent({ type: "error", message: `Trainer rejected the job: ${text}` });
        return;
      }
      const data = await res.json();
      forge.handleEvent({ type: "status", message: `Job ${data.job_id} accepted on ${forge.target}` });
    } catch (err) {
      forge.handleEvent({ type: "error", message: `Could not reach trainer: ${String(err)}` });
    }
  };

  const addLocalData = async () => {
    type PickerWithDirectory = typeof window & { showDirectoryPicker?: () => Promise<FileSystemDirectoryHandle> };
    const picker = (window as PickerWithDirectory).showDirectoryPicker;
    if (!picker) {
      forge.handleEvent({ type: "log", message: "Your browser lacks the File System Access API. Use Chrome or Edge, or mount a folder in Docker." });
      return;
    }
    try {
      const handle = await picker.call(window);
      setDataSources((s) => [...s, `local:${handle.name}`]);
    } catch {
      forge.handleEvent({ type: "log", message: "Folder selection cancelled." });
    }
  };

  const addScrape = async () => {
    if (!scrapeUrl.trim()) return;
    try {
      const res = await fetch("/api/sources", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url: scrapeUrl.trim() }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail ?? "fetch failed");
      setDataSources((s) => [...s, `web:${scrapeUrl.trim()}`]);
      setScrapeUrl("");
      forge.handleEvent({ type: "log", message: `Added ${data.records} records from ${data.source}` });
    } catch (err) {
      forge.handleEvent({ type: "error", message: `Could not add source: ${String(err)}` });
    }
  };

  const issues = forge.validation.issues;
  const errors = issues.filter((i) => i.level === "error");

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="logo">NF</span>
          <div>
            <strong>NeuroForge</strong>
            <small>Build AI without code</small>
          </div>
        </div>
        <input
          className="model-name"
          value={forge.spec.name}
          onChange={(e) => forge.setSpec((s) => ({ ...s, name: e.target.value }))}
          aria-label="Model name"
        />
        <div className="topbar-actions">
          <button className="menu-trigger" onClick={() => forge.setMenuOpen(!forge.menuOpen)}>
            Train target: <strong>{forge.target}</strong> ▾
          </button>
          <button className="train-button" onClick={startTraining} disabled={forge.training}>
            {forge.training ? "Training..." : "Train"}
          </button>
        </div>
        {forge.menuOpen && (
          <div className="target-menu">
            <h3>Where should training run?</h3>
            {(["local", "remote", "colab"] as const).map((t) => (
              <button
                key={t}
                className={forge.target === t ? "active" : ""}
                onClick={() => {
                  forge.setTarget(t);
                  forge.setMenuOpen(false);
                }}
              >
                <strong>{t === "local" ? "Local Docker" : t === "remote" ? "Remote trainer" : "Google Colab"}</strong>
                <span>
                  {t === "local"
                    ? "Train on this machine in the container"
                    : t === "remote"
                      ? "Send the job to a trainer URL"
                      : "Open a one-click notebook link"}
                </span>
              </button>
            ))}
            {forge.target === "remote" && (
              <input value={forge.remoteUrl} onChange={(e) => forge.setRemoteUrl(e.target.value)} placeholder="http://host:8000" />
            )}
            {forge.target === "colab" && (
              <a className="colab-link" href="https://colab.research.google.com/" target="_blank" rel="noreferrer">
                Open Colab ↗
              </a>
            )}
          </div>
        )}
      </header>

      <div className="workspace">
        <Palette onAdd={forge.addLayer} onTemplate={forge.addTemplate} />

        <main className="canvas-area">
          <div className="canvas">
            <ReactFlowProvider>
              <Canvas forge={forge} />
            </ReactFlowProvider>
          </div>

          <div className="bottom-panels">
            <section className="panel validation-panel">
              <div className="panel-head">
                <h3>Graph check</h3>
                <span className={errors.length ? "status bad" : "status good"}>{errors.length ? `${errors.length} issue(s)` : "Ready"}</span>
              </div>
              <ul>
                {issues.length === 0 && <li className="muted">No issues. Your graph is ready to train.</li>}
                {issues.map((i, idx) => (
                  <li key={idx} className={i.level}>
                    {i.message}
                  </li>
                ))}
              </ul>
            </section>

            <section className="panel data-panel">
              <div className="panel-head">
                <h3>Training data</h3>
                <button className="small" onClick={addLocalData}>Add local folder</button>
              </div>
              <div className="scrape-row">
                <input
                  value={scrapeUrl}
                  onChange={(e) => setScrapeUrl(e.target.value)}
                  placeholder="https://en.wikipedia.org/wiki/... or GitHub repo URL"
                />
                <button className="small" onClick={addScrape}>Fetch</button>
              </div>
              <p className="muted">Only Creative Commons / public sources. Attribution is recorded with each dataset.</p>
              <ul className="sources">
                {dataSources.length === 0 && <li className="muted">No data source yet.</li>}
                {dataSources.map((s, i) => (
                  <li key={i}>{s}</li>
                ))}
              </ul>
            </section>

            <section className="panel metrics-panel">
              <div className="panel-head">
                <h3>Live training</h3>
                <span className="status">{forge.status}</span>
              </div>
              <div className="chart">
                {forge.metrics.length === 0 ? (
                  <p className="muted">Metrics will appear here once training starts.</p>
                ) : (
                  <ResponsiveContainer width="100%" height={150}>
                    <AreaChart data={forge.metrics}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="epoch" />
                      <YAxis />
                      <Tooltip />
                      <Area type="monotone" dataKey="loss" stroke="#f87171" fill="#f8717133" />
                      <Area type="monotone" dataKey="accuracy" stroke="#4ade80" fill="#4ade8033" />
                    </AreaChart>
                  </ResponsiveContainer>
                )}
              </div>
              <details className="logs">
                <summary>Logs ({forge.logs.length})</summary>
                <pre>{forge.logs.slice(-40).join("\n")}</pre>
              </details>
              <label className="field row">
                <span>Glow activated nodes</span>
                <input
                  type="checkbox"
                  checked={Object.values(forge.activations).some((v) => v > 0)}
                  onChange={(e) => {
                    if (!e.target.checked) forge.setActivations({});
                    else forge.handleEvent({ type: "log", message: "Activation glow follows inference/debug events from the trainer." });
                  }}
                />
              </label>
            </section>
          </div>
        </main>

        <Inspector forge={forge} />
      </div>
    </div>
  );
}

export default function App() {
  return <AppInner />;
}
