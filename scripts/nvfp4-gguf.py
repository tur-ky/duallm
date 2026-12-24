#!/usr/bin/env python3
"""Rewrite selected tensors of a BF16/F16/F32 GGUF as NVFP4 and copy everything else unchanged.

llama-quantize refuses NVFP4 because the format needs a weight scale it does not compute. This
script computes it. The output is an intermediate file: run llama-quantize on it afterwards for the
remaining tensors, naming the NVFP4 ones with the same --tensor-type pattern so they are passed
through (quantize-blackwell.ps1 does both steps).

Scale contract: the block scales are UE4M3 (largest finite value 448) and the largest E2M1 value is
6, so each matrix is divided by amax / (6 * 448) before quantizing. That divisor is stored in
"<name>.scale": one value for a 2D weight, one per expert for a 3D weight. Gemma 4 already ships a
per-expert "ffn_down_exps.scale" (its router's per_expert_scale) which llama.cpp applies in the same
place, so an existing scale is multiplied in, not replaced.

No activation scales are written; llama.cpp then derives them per block at run time.
"""
import argparse
import ctypes
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

E2M1_MAX = 6.0
UE4M3_MAX = 448.0
ROWS_PER_JOB = 512


def load_ggml(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    lib.ggml_quantize_chunk.restype = ctypes.c_size_t
    lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    lib.ggml_row_size.restype = ctypes.c_size_t
    lib.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
    lib.ggml_type_name.restype = ctypes.c_char_p
    lib.ggml_type_name.argtypes = [ctypes.c_int]
    return lib


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tensors", required=True, help="regex; matching .weight matrices become NVFP4")
    parser.add_argument("--ggml-base", required=True, type=Path, help="ggml-base.dll or libggml-base.so of the llama.cpp build in use")
    parser.add_argument("--gguf-py", required=True, type=Path, help="gguf-py folder of the same llama.cpp checkout")
    parser.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()

    sys.path.insert(0, str(args.gguf_py))
    import gguf

    float_types = {gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.BF16}
    nvfp4 = gguf.GGMLQuantizationType.NVFP4
    lib = load_ggml(args.ggml_base)
    if lib.ggml_type_name(int(nvfp4)) != b"nvfp4":
        sys.exit(f"{args.ggml_base} does not match this gguf-py: type {int(nvfp4)} is not nvfp4")

    if args.output.exists():
        sys.exit(f"{args.output} already exists")
    reader = gguf.GGUFReader(args.input)
    tensors = {t.name: t for t in reader.tensors}
    pattern = re.compile(args.tensors)
    block = gguf.GGML_QUANT_SIZES[nvfp4][0]
    selected = [t for t in reader.tensors if t.name.endswith(".weight") and pattern.search(t.name)
                and len(t.shape) in (2, 3) and t.tensor_type in float_types and int(t.shape[0]) % block == 0]
    if not selected:
        sys.exit(f"no unquantized matrix with a row length divisible by {block} matches {args.tensors!r}")

    def matrices(tensor) -> np.ndarray:
        """[n_expert or 1, rows, cols] view of the raw data in its stored type."""
        cols, rows = int(tensor.shape[0]), int(tensor.shape[1])
        raw = tensor.data.reshape(-1).view({gguf.GGMLQuantizationType.F32: np.float32, gguf.GGMLQuantizationType.F16: np.float16,
                                            gguf.GGMLQuantizationType.BF16: np.uint16}[tensor.tensor_type])
        return raw.reshape(-1, rows, cols)

    def to_f32(part: np.ndarray, tensor_type) -> np.ndarray:
        if tensor_type == gguf.GGMLQuantizationType.BF16:
            return (part.astype(np.uint32) << 16).view(np.float32)
        return part.astype(np.float32)

    scales: dict[str, np.ndarray] = {}
    with ThreadPoolExecutor(args.threads) as pool:
        for t in selected:
            parts = matrices(t)
            amax = np.array(list(pool.map(lambda m: float(np.abs(to_f32(m, t.tensor_type)).max()), parts)), dtype=np.float32)
            if not np.isfinite(amax).all():
                sys.exit(f"{t.name} contains non-finite values")
            scales[t.name] = np.where(amax > 0, amax / (E2M1_MAX * UE4M3_MAX), 1.0).astype(np.float32)

        writer = gguf.GGUFWriter(args.output, reader.get_field("general.architecture").contents(), use_temp_file=False)
        writer.data_alignment = reader.alignment
        for field in reader.fields.values():
            if field.name == "general.architecture" or field.name.startswith("GGUF."):
                continue
            value_type = field.types[0]
            writer.add_key_value(field.name, field.contents(), value_type,
                                 sub_type=field.types[-1] if value_type == gguf.GGUFValueType.ARRAY else None)

        def scale_name(weight_name: str) -> str:
            return weight_name.removesuffix(".weight") + ".scale"

        replaced_scales = {scale_name(t.name) for t in selected}
        plan: list[tuple[str, object]] = []
        for t in reader.tensors:
            if t.name in replaced_scales:
                continue
            if t.name in scales:
                rows, cols = int(np.prod(t.shape[1:])), int(t.shape[0])
                n_bytes = rows * lib.ggml_row_size(int(nvfp4), cols)
                byte_shape = (*[int(d) for d in reversed(t.shape[1:])], n_bytes // rows)
                writer.add_tensor_info(t.name, byte_shape, np.dtype(np.uint8), n_bytes, raw_dtype=nvfp4)
                plan.append(("nvfp4", t))
                scale = scales[t.name]
                old = tensors.get(scale_name(t.name))
                if old is not None:
                    scale = scale * old.data.astype(np.float32).reshape(-1)
                writer.add_tensor_info(scale_name(t.name), scale.shape, scale.dtype, scale.nbytes)
                plan.append(("raw", scale))
            else:
                writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, raw_dtype=t.tensor_type)
                plan.append(("raw", t.data))

        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()

        def quantize_rows(job) -> bytes:
            part, tensor_type, scale = job
            source = np.ascontiguousarray(to_f32(part, tensor_type) / scale)
            rows, cols = source.shape
            packed = np.empty(rows * lib.ggml_row_size(int(nvfp4), cols), np.uint8)
            lib.ggml_quantize_chunk(int(nvfp4), source.ctypes.data, packed.ctypes.data, 0, rows, cols, None)
            return packed

        for kind, item in plan:
            if kind == "raw":
                writer.write_tensor_data(item)
                continue
            parts = matrices(item)
            jobs = ((parts[e, r:r + ROWS_PER_JOB], item.tensor_type, scales[item.name][e])
                    for e in range(parts.shape[0]) for r in range(0, parts.shape[1], ROWS_PER_JOB))
            writer.write_tensor_data(np.concatenate(list(pool.map(quantize_rows, jobs))))
            print(f"{item.name}: NVFP4", flush=True)
        writer.close()
    print(f"wrote {args.output} ({args.output.stat().st_size / 2**30:.2f} GiB), {len(selected)} NVFP4 tensors")


if __name__ == "__main__":
    main()
