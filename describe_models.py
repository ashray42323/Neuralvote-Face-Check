"""Read the facts about the two ready-made CNNs from their ONNX files and save them to models/cnn_report.json.

Run:   pip install -r requirements-dev.txt
       python describe_models.py
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import onnx

from neuralvote.pipeline import load_config

ROOT = Path(__file__).resolve().parent
# Inputs of each operator that hold trained weights. Left out: the running mean and variance of batch
# normalisation, and the shape constants of Resize and Reshape.
WEIGHT_INPUTS = {"Conv": (1, 2), "Gemm": (1, 2), "BatchNormalization": (1, 2), "PRelu": (1,)}


def describe(path: Path) -> dict:
    graph = onnx.load(str(path)).graph
    sizes = {}
    for t in graph.initializer:
        n = 1
        for d in t.dims:
            n *= d
        sizes[t.name] = n
    shape = lambda v: [d.dim_value for d in v.type.tensor_type.shape.dim]
    ops = Counter(n.op_type for n in graph.node)
    used = {n.input[k] for n in graph.node for k in WEIGHT_INPUTS.get(n.op_type, ()) if k < len(n.input)}
    return {"file": path.name, "size_mb": round(path.stat().st_size / 1e6, 2),
            "input": next(shape(i) for i in graph.input if i.name not in sizes),
            "conv_layers": ops["Conv"], "fully_connected_layers": ops["Gemm"],
            "parameters": sum(sizes[name] for name in used if name in sizes),
            "outputs": {o.name: shape(o) for o in graph.output}}


def main() -> None:
    models = load_config()["models"]
    report = {"YuNet": describe(ROOT / models["detector"]), "SFace": describe(ROOT / models["recognizer"])}
    out = ROOT / "models" / "cnn_report.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
