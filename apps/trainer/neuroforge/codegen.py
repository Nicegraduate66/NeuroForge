"""Translate a NeuroForge GraphSpec into a standalone PyTorch training script.

The JSON graph is the single source of truth. Generated Python is an execution
artifact users may read for learning, but the graph is what they edit.
"""

from __future__ import annotations

import json
from typing import Any

LAYER_TEMPLATES: dict[str, str] = {
    "input": "layers.append(_FlattenKeep())",
    "dense": "layers.append(nn.Linear(_dim({in_dim}), {units})); layers.append(nn.{act}())",
    "conv2d": "layers.append(nn.Conv2d(_conv_in(), {filters}, {kernel}, padding={kernel}//2)); layers.append(_FlattenKeep())",
    "flatten": "layers.append(_FlattenKeep())",
    "dropout": "layers.append(nn.Dropout({rate}))",
    "embedding": "layers.append(nn.Embedding({vocabSize}, {dim})); layers.append(_FlattenKeep())",
    "lstm": "layers.append(nn.LSTM(_dim({in_dim}), {units}, batch_first=True)); layers.append(_TakeLast())",
    "multiHeadAttention": "layers.append(nn.MultiheadAttention({keyDim}*{heads}, {heads}, batch_first=True)); layers.append(_FlattenKeep())",
    "addAndNorm": "layers.append(nn.LayerNorm(_dim({in_dim})))",
    "feedForward": "layers.append(nn.Linear(_dim({in_dim}), {hidden})); layers.append(nn.ReLU())",
    "transformerBlock": "layers.append(nn.TransformerEncoderLayer({keyDim}*{heads}, {heads}, {hidden}, batch_first=True)); layers.append(_FlattenKeep())",
    "output": "layers.append(nn.Linear(_dim({in_dim}), {units})); layers.append(nn.{act}())",
}

ACTIVATIONS = {"relu": "ReLU", "sigmoid": "Sigmoid", "tanh": "Tanh", "softmax": "Softmax", "none": "Identity"}


def _fmt(kind: str, params: dict[str, Any]) -> str:
    template = LAYER_TEMPLATES.get(kind)
    if template is None:
        raise ValueError(f"Unsupported layer kind: {kind}")
    values = dict(params)
    values["act"] = ACTIVATIONS.get(str(params.get("activation", "relu")).lower(), "ReLU")
    if kind == "output" and values["act"] == "Softmax":
        values["act"] = "Identity"
    return template.format(**values)


def generate_source(spec: dict[str, Any], sources: list[str]) -> str:
    training = spec["training"]
    nodes = spec["nodes"]
    edges = spec["edges"]

    ordered = _topological_order(nodes, edges)
    in_features = _first_param(nodes, "input", "features", 4)
    out_features = _first_param(nodes, "output", "units", 2)
    dims = _infer_dims(ordered)
    layer_lines = []
    for node in ordered:
        params = dict(node.get("params", {}))
        params["in_dim"] = dims.get(node["id"], in_features)
        layer_lines.append(f"        # {node['label']} ({node['kind']})")
        layer_lines.append(f"        {_fmt(node['kind'], params)}")

    loss = "nn.CrossEntropyLoss()" if training["task"] == "classification" else "nn.MSELoss()"
    optimizer = {
        "adam": "optim.Adam(model.parameters(), lr=LR)",
        "sgd": "optim.SGD(model.parameters(), lr=LR)",
        "adamw": "optim.AdamW(model.parameters(), lr=LR)",
    }[training["optimizer"]]

    replacements = {
        "@@NAME@@": json.dumps(spec.get("name", "model")),
        "@@IN@@": str(in_features),
        "@@OUT@@": str(out_features),
        "@@LAYERS@@": "\n".join(layer_lines),
        "@@EPOCHS@@": str(training["epochs"]),
        "@@BATCH@@": str(training["batchSize"]),
        "@@LR@@": str(training["learningRate"]),
        "@@VAL@@": str(training["validationSplit"]),
        "@@LOSS@@": loss,
        "@@OPT@@": optimizer,
        "@@TASK@@": repr(training["task"]),
        "@@SOURCES@@": json.dumps(sources),
    }
    result = SCRIPT_TEMPLATE
    for token, value in replacements.items():
        result = result.replace(token, value)
    return result


def _infer_dims(ordered: list[dict]) -> dict[str, int]:
    """Best-effort feature-dimension propagation for Linear layers."""
    dims: dict[str, int] = {}
    current = None
    for node in ordered:
        kind = node["kind"]
        params = node.get("params", {})
        if kind == "input":
            current = int(params.get("features", 4))
        elif kind in ("dense", "feedForward", "output"):
            key = {"dense": "units", "feedForward": "hidden", "output": "units"}[kind]
            dims[node["id"]] = current or int(params.get(key, 4))
            current = int(params.get(key, 32))
        elif kind == "embedding":
            current = int(params.get("dim", 64))
        elif kind == "conv2d":
            current = current or int(params.get("filters", 32))
        elif kind in ("lstm", "transformerBlock"):
            dims[node["id"]] = current or 4
            current = int(params.get("units", params.get("hidden", 64)))
        elif kind in ("flatten", "dropout", "multiHeadAttention", "addAndNorm"):
            dims[node["id"]] = current or 4
    return dims


def _first_param(nodes: list[dict], kind: str, key: str, default: Any) -> Any:
    for node in nodes:
        if node["kind"] == kind:
            return node.get("params", {}).get(key, default)
    return default


def _topological_order(nodes: list[dict], edges: list[dict]) -> list[dict]:
    by_id = {n["id"]: n for n in nodes}
    indegree = {n["id"]: 0 for n in nodes}
    adj: dict[str, list[str]] = {n["id"]: [] for n in nodes}
    for e in edges:
        if e["source"] in adj and e["target"] in indegree:
            adj[e["source"]].append(e["target"])
            indegree[e["target"]] += 1
    queue = [nid for nid, d in indegree.items() if d == 0]
    order: list[dict] = []
    while queue:
        nid = queue.pop(0)
        order.append(by_id[nid])
        for nxt in adj[nid]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)
    if len(order) != len(nodes):
        raise ValueError("Graph contains a cycle")
    return order


SCRIPT_TEMPLATE = '''"""Generated by NeuroForge. Edit the graph, not this file."""
import json, random, sys, urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

NAME = @@NAME@@
IN_FEATURES = @@IN@@
OUT_FEATURES = @@OUT@@
LR = @@LR@@
SOURCES = @@SOURCES@@
TASK = @@TASK@@


class _TakeLast(nn.Module):
    def forward(self, x):
        return x[:, -1, :] if isinstance(x, tuple) else x[:, -1, :]


class _FlattenKeep(nn.Module):
    def forward(self, x):
        return x.reshape(x.shape[0], -1) if x.ndim > 2 else x


def _dim(size): return IN_FEATURES if size is None else size
def _conv_in(): return 1


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
@@LAYERS@@
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def _emit(event, **fields):
    print(json.dumps({"event": event, **fields}), flush=True)


def _load_data():
    """Load CSV/JSON from mounted data dir, or synthesize demo data."""
    data_dir = Path("/data")
    files = [p for p in data_dir.rglob("*") if p.suffix.lower() in (".csv", ".json", ".jsonl")] if data_dir.exists() else []
    rows, labels = [], []
    for path in files[:20]:
        try:
            _emit("log", message=f"Reading {path.name}")
            if path.suffix == ".csv":
                import csv
                with path.open(newline="") as f:
                    for row in csv.DictReader(f):
                        vals = [float(v) for v in row.values() if _is_number(v)]
                        if len(vals) >= IN_FEATURES + 1:
                            rows.append(vals[:IN_FEATURES]); labels.append(vals[-1])
            else:
                for line in path.read_text().splitlines():
                    obj = json.loads(line)
                    vals = [float(obj[k]) for k in list(obj)[:IN_FEATURES]]
                    rows.append(vals)
        except Exception as exc:
            _emit("log", message=f"Skipped {path.name}: {exc}")
    if not rows:
        _emit("log", message="No dataset found in /data; using synthetic demo data.")
        rng = np.random.default_rng(7)
        rows = rng.normal(size=(256, IN_FEATURES)).tolist()
        labels = (np.argmax(rows, axis=1) if TASK == "classification" else np.sum(rows, axis=1)).tolist()
    x = torch.tensor(rows, dtype=torch.float32)
    if len(labels) == len(rows):
        y = torch.tensor(labels, dtype=torch.long if TASK == "classification" else torch.float32)
    else:
        y = torch.randint(0, OUT_FEATURES, (len(rows),))
    if TASK == "classification" and y.max() >= OUT_FEATURES:
        y = y % OUT_FEATURES
    return x, y


def _is_number(value):
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def main():
    torch.manual_seed(42)
    x, y = _load_data()
    model = Model()
    criterion = @@LOSS@@
    optimizer = @@OPT@@
    n_val = max(1, int(len(x) * @@VAL@@))
    x_train, y_train, x_val, y_val = x[n_val:], y[n_val:], x[:n_val], y[:n_val]
    for epoch in range(1, @@EPOCHS@@ + 1):
        model.train()
        perm = torch.randperm(len(x_train))
        total_loss, correct, count = 0.0, 0, 0
        for start in range(0, len(perm), @@BATCH@@):
            idx = perm[start:start + @@BATCH@@]
            optimizer.zero_grad()
            out = model(x_train[idx])
            loss = criterion(out, y_train[idx] if TASK == "regression" or out.shape[1] == 1 else y_train[idx].long())
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)
            if TASK == "classification" and out.ndim > 1:
                correct += (out.argmax(1) == y_train[idx]).sum().item()
            count += len(idx)
        model.eval()
        with torch.no_grad():
            val_out = model(x_val)
            val_loss = criterion(val_out, y_val if TASK == "regression" or val_out.shape[1] == 1 else y_val.long()).item()
            val_acc = (val_out.argmax(1) == y_val).float().mean().item() if TASK == "classification" and val_out.ndim > 1 else 0.0
        metrics = dict(epoch=epoch, loss=total_loss / max(count, 1), val_loss=val_loss,
                       accuracy=correct / max(count, 1), val_accuracy=val_acc)
        _emit("metric", **metrics)
        _emit("status", message=f"Epoch {epoch}/@@EPOCHS@@: loss {metrics['loss']:.4f}, accuracy {metrics['accuracy']:.3f}")
    _emit("done", message="Training complete")


if __name__ == "__main__":
    main()
'''
