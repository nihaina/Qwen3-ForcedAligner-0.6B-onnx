"""Convert the official v1.1.0 folded FP32 graphs to INT8 without loading a 3.67GB buffer."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh


def hash_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def convert(source, dest):
    if hash_file(source) != "414d5221807ba2ebedac0553a3d486d4b19bc9e806328975d1e2ecb58f13f80d":
        raise ValueError("Use the folded v1.1.0 graph")
    dat = Path(str(source) + ".data")
    if hash_file(dat) != "b3ff3947b0a61189772509bdb088f5007a112c34540be944c4d74503486e7471":
        raise ValueError("Wrong external weights")
    m = onnx.load(source, load_external_data=False)
    dest.parent.mkdir(parents=True, exist_ok=True)
    g = m.graph
    init = {z.name: z for z in g.initializer}
    nodes = []
    converted = set()

    def read(t):
        spec = {v.key: v.value for v in t.external_data}
        return np.memmap(dat, mode="r", dtype="<f4", offset=int(spec["offset"]), shape=tuple(t.dims))

    def add(key, x):
        v = np.asarray(x)
        if v.nbytes < 16384:
            g.initializer.append(nh.from_array(v, key))
        else:
            z = T(
                name=key,
                data_type=h.np_dtype_to_tensor_dtype(v.dtype),
                dims=list(v.shape),
                data_location=T.EXTERNAL,
            )
            out.write(b"\0" * (-out.tell() % 64))
            for n, k in [
                ("location", dest.name + ".data"),
                ("offset", out.tell()),
                ("length", v.nbytes),
            ]:
                z.external_data.add(key=n, value=str(k))
            v.tofile(out)
            g.initializer.append(z)
        return key

    def op(kind, inputs, outputs, **kwargs):
        nodes.append(h.make_node(kind, inputs, outputs, name=outputs[0] + "_quant", **kwargs))
        return outputs[0]

    with Path(str(dest) + ".data").open("wb") as out:
        del g.initializer[:]
        add("aligner.zero", np.int8(0))
        for i, node in enumerate(g.node):
            kind = node.op_type
            key = (
                node.input[0 if kind == "Gather" else 1]
                if kind in ("Gather", "Gemm", "MatMul")
                else None
            )
            if key not in init or len(init[key].dims) != 2:
                nodes.append(node)
                continue
            if key in converted:
                raise ValueError("Repeated input: " + key)
            converted.add(key)
            w = read(init[key])
            if kind == "Gemm":
                attrs = {k.name: h.get_attribute_value(k) for k in node.attribute}
                assert (
                    attrs.get("transB") == 1
                    and not attrs.get("transA", 0)
                    and attrs.get("alpha", 1) == attrs.get("beta", 1) == 1
                )
            if kind == "MatMul":
                w = w.T
            quant = np.empty(w.shape, np.int8)
            scale = np.empty(len(w), np.float32)
            for j in range(0, len(w), 1024):
                block = w[j : j + 1024]
                s = np.maximum(np.max(np.abs(block), axis=1) / np.float32(127), np.float32(1e-12))
                scale[j : j + len(s)] = s
                quant[j : j + len(s)] = np.rint(block / s[:, None]).clip(-127, 127).astype(np.int8)
            p = "qa_" + str(i) + "_"
            if kind == "Gather":
                ids = node.input[1]
                op("Gather", [add(p + "qw", quant), ids], [p + "encoded"], axis=0)
                op("Cast", [p + "encoded"], [p + "rows"], to=T.FLOAT)
                op("Gather", [add(p + "scale", scale[:, None]), ids], [p + "factors"], axis=0)
                op("Mul", [p + "rows", p + "factors"], list(node.output))
            else:
                op("DynamicQuantizeLinear", [node.input[0]], [p + "x", p + "xs", p + "xz"])
                op(
                    "MatMulInteger",
                    [p + "x", add(p + "qw", quant.T), p + "xz", "aligner.zero"],
                    [p + "mat"],
                )
                op("Cast", [p + "mat"], [p + "float"], to=T.FLOAT)
                op("Mul", [p + "xs", add(p + "scale", scale)], [p + "factors"])
                bias = len(node.input) > 2 and node.input[2]
                op("Mul", [p + "float", p + "factors"], [p + "scaled"] if bias else list(node.output))
                if bias:
                    op("Add", [p + "scaled", bias], list(node.output))
        if len(converted) != 345:
            raise ValueError("Unexpected parameter count")
        for key, tensor in init.items():
            if key not in converted:
                add(key, read(tensor))
    del g.node[:]
    g.node.extend(nodes)
    m.metadata_props.add(
        key="weight_quantization", value="Dynamic INT8 per output channel, embedding per row"
    )
    onnx.save(m, dest)
    onnx.checker.check_model(str(dest))
    print(dest, len(converted), "quantized tensors")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    convert(a.source, a.dest)
