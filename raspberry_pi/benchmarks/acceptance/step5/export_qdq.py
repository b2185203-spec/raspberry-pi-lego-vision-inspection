"""Export a QDQ candidate from Pi-generated CHW tensors."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static,
)


class Boards(CalibrationDataReader):
    def __init__(self, directory, name):
        self.paths = sorted(directory.glob("*.f32"))
        if not 100 <= len(self.paths) <= 300:
            raise ValueError("Expected 100-300 calibration tensors")
        self.name = name
        self.set_range(0, len(self))

    def __len__(self):
        return len(self.paths)

    def set_range(self, start_index, end_index):
        self.items = iter(self.paths[start_index:end_index])

    def get_next(self):
        path = next(self.items, None)
        if path is None:
            return None
        print("calibrate", path.name, flush=True)
        return {self.name: np.fromfile(path, dtype=np.float32).reshape(1, 3, 640, 640)}


def main(source, directory, target):
    print("ORT", ort.__version__, "ONNX", onnx.__version__, flush=True)
    model = onnx.load(source)
    if next(s.version for s in model.opset_import if not s.domain) < 13:
        raise ValueError("Convert to opset 13 and verify against FP32 before per-channel QDQ")
    reader = Boards(directory, model.graph.input[0].name)
    # High-resolution classification branch only. Keep regression, scores
    # after sigmoid, and the mixed-unit final concatenation in FP32.
    selected = [n.name for n in model.graph.node
                if n.op_type == "Conv" and n.name.startswith("/model.22/cv3.0/")]
    if len(selected) != 3:
        raise ValueError("Unexpected detection head")
    print("P3 classification INT8", selected, flush=True)
    quantize_static(
        nodes_to_quantize=selected, op_types_to_quantize=["Conv"],
        model_input=str(source), model_output=str(target), calibration_data_reader=reader, quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
        per_channel=True, calibrate_method=CalibrationMethod.MinMax,
        calibration_providers=["CPUExecutionProvider"],
        extra_options={"CalibStridedMinMax": 5 if len(reader) % 5 == 0 else 1},
    )
    # ORT may redirect unselected consumers of a shared feature map to DQ.
    # Keep all consumers outside P3 on the original FP32 tensor.
    q = onnx.load(target)
    original = {node.name: node for node in model.graph.node}
    shared = original[selected[0]].input[0]
    for node in q.graph.node:
        if node.name in original and node.name not in selected:
            for index, value in enumerate(original[node.name].input):
                if value == shared:
                    node.input[index] = shared
    producers = {out: n.op_type for n in q.graph.node for out in n.output}
    if producers[q.graph.output[0].name] != "Concat":
        raise ValueError("Expected floating point output concat")
    quantized = {n.name for n in q.graph.node if n.op_type == "Conv"
                 and producers.get(n.input[1]) == "DequantizeLinear"}
    if quantized != set(selected):
        raise ValueError(quantized)
    onnx.checker.check_model(q)
    onnx.save(q, target)
    counts = Counter(node.op_type for node in onnx.load(target).graph.node)
    if not counts["QuantizeLinear"] or not counts["DequantizeLinear"]:
        raise ValueError("Missing QDQ nodes")
    print(counts, source.stat().st_size, target.stat().st_size)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
