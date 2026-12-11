import json
import subprocess
import sys

from neuroforge.codegen import generate_source


def spec():
    return {
        "version": 1,
        "name": "test model",
        "target": "local",
        "training": {
            "task": "classification",
            "optimizer": "adam",
            "learningRate": 0.01,
            "epochs": 2,
            "batchSize": 16,
            "loss": "cross_entropy",
            "validationSplit": 0.2,
        },
        "nodes": [
            {"id": "i", "kind": "input", "label": "Input", "params": {"features": 5}, "position": {"x": 0, "y": 0}},
            {"id": "d", "kind": "dense", "label": "Hidden", "params": {"units": 8, "activation": "relu"}, "position": {"x": 0, "y": 0}},
            {"id": "o", "kind": "output", "label": "Output", "params": {"units": 3, "activation": "softmax"}, "position": {"x": 0, "y": 0}},
        ],
        "edges": [
            {"id": "e1", "source": "i", "sourcePort": "out", "target": "d", "targetPort": "in"},
            {"id": "e2", "source": "d", "sourcePort": "out", "target": "o", "targetPort": "in"},
        ],
    }


def test_generated_code_contains_chained_layers_and_no_helpers_from_spec():
    source = generate_source(spec(), [])
    assert "nn.Linear(_dim(5), 8)" in source
    assert "nn.Linear(_dim(8), 3)" in source
    assert "# Hidden (dense)" in source


def test_generated_script_trains_and_emits_metrics(tmp_path):
    source = generate_source(spec(), [])
    script = tmp_path / "train.py"
    script.write_text(source)
    proc = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=tmp_path,
        env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip().startswith("{")]
    assert sum(1 for e in events if e.get("event") == "metric") == 2
    assert any(e.get("event") == "done" for e in events)
    assert all(e.get("epoch") in (1, 2) for e in events if e.get("event") == "metric")
