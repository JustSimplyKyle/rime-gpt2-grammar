#!/usr/bin/env python3
"""Convert Project Key's sentence model (PKSM0002, per-row INT8; or PKSM0001, FP16) to a llama.cpp GGUF.

    python3 tools/pksm2gguf.py sentence.bin sentence.gguf [--type f16|f32]

The model is a GPT-2 (tools/lm-trainer: HF GPT2LMHeadModel), so it becomes llama.cpp's `gpt2` architecture:
pre-LayerNorm blocks, GELU, learned positions and an output layer tied to the token embedding (no output.weight).
It has no tokenizer llama.cpp knows: tokenizer.ggml.model is "none" with gpt2.vocab_size dummy tokens, and the
code point of each token id is stored as pk.codepoints, so the C library encodes text the way SentenceModel does.

PKSM stores each matrix row-major as [in][out] (Conv1D order) with one scale per input row; ggml wants
[out][in] (ne0 = in), so each is dequantized and transposed.
"""
import argparse
import struct
import sys

import gguf
import numpy as np

MAGIC_FP16, MAGIC_INT8 = b"PKSM0001", b"PKSM0002"
FLAG_SELF_NORMALIZED = 1 << 1


class Reader:
    def __init__(self, data: bytes):
        self.data, self.at = data, 0

    def take(self, n: int) -> bytes:
        if self.at + n > len(self.data):
            sys.exit(f"truncated PKSM file at byte {self.at}")
        chunk = self.data[self.at : self.at + n]
        self.at += n
        return chunk

    def floats(self, count: int) -> np.ndarray:
        return np.frombuffer(self.take(4 * count), dtype="<f4").astype(np.float32)

    def halves(self, count: int) -> np.ndarray:
        return np.frombuffer(self.take(2 * count), dtype="<f2").astype(np.float32)

    def int8_matrix(self, rows: int, cols: int) -> np.ndarray:
        scales = self.floats(rows)
        values = np.frombuffer(self.take(rows * cols), dtype=np.int8).astype(np.float32).reshape(rows, cols)
        return values * scales[:, None]

    def fp16_matrix(self, rows: int, cols: int) -> np.ndarray:
        return self.halves(rows * cols).reshape(rows, cols)


def read_pksm(path: str):
    data = open(path, "rb").read()
    magic = data[:8]
    if magic not in (MAGIC_FP16, MAGIC_INT8):
        sys.exit(f"{path}: not a PKSM0001/PKSM0002 file")
    r = Reader(data)
    r.take(8)
    if magic == MAGIC_INT8:
        vocab, layers, heads, embd, context, flags = struct.unpack("<6I", r.take(24))
        matrix, vector = r.int8_matrix, r.floats
    else:
        # PKSM0001 (SentenceModel::loadFp16): header without flags, FP16 matrices, FP32 vectors.
        vocab, layers, heads, embd, context = struct.unpack("<5I", r.take(20))
        flags = 0
        matrix, vector = r.fp16_matrix, r.halves  # takeFloatFromHalf: vectors are halves too
    codepoints = np.frombuffer(r.take(4 * vocab), dtype="<u4").astype(np.uint32)
    e = embd
    model = {"vocab": vocab, "layers": layers, "heads": heads, "embd": embd, "context": context, "flags": flags,
             "codepoints": codepoints, "magic": magic.decode()}
    model["tok"] = matrix(vocab, e)
    model["pos"] = (r.floats if magic == MAGIC_INT8 else r.halves)(context * e).reshape(context, e)
    blocks = []
    for _ in range(layers):
        b = {}
        b["ln1w"], b["ln1b"] = vector(e), vector(e)
        b["attnW"], b["attnB"] = matrix(e, 3 * e), vector(3 * e)
        b["projW"], b["projB"] = matrix(e, e), vector(e)
        b["ln2w"], b["ln2b"] = vector(e), vector(e)
        b["fcW"], b["fcB"] = matrix(e, 4 * e), vector(4 * e)
        b["fcProjW"], b["fcProjB"] = matrix(4 * e, e), vector(e)
        blocks.append(b)
    model["blocks"] = blocks
    model["lnfw"], model["lnfb"] = vector(e), vector(e)
    model["log_z"] = None
    if flags & FLAG_SELF_NORMALIZED:
        model["log_z"] = struct.unpack("<f", r.take(4))[0]
    if r.at != len(data):
        print(f"warning: {len(data) - r.at} trailing bytes after the model", file=sys.stderr)
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pksm")
    ap.add_argument("gguf")
    ap.add_argument("--type", choices=["f16", "f32"], default="f16",
                    help="matrix type (vectors stay f32); f16 halves the file and VRAM for a ~1e-3 relative error")
    args = ap.parse_args()

    m = read_pksm(args.pksm)
    mat_dtype = np.float16 if args.type == "f16" else np.float32
    w = gguf.GGUFWriter(args.gguf, "gpt2")
    w.add_name("Project Key sentence model")
    w.add_license("CC-BY-SA-4.0")
    w.add_context_length(m["context"])
    w.add_embedding_length(m["embd"])
    w.add_feed_forward_length(4 * m["embd"])
    w.add_block_count(m["layers"])
    w.add_head_count(m["heads"])
    w.add_layer_norm_eps(1e-5)  # SentenceModel.cpp kLayerNormEps
    w.add_vocab_size(m["vocab"])
    w.add_tokenizer_model("none")
    w.add_file_type(gguf.LlamaFileType.MOSTLY_F16 if args.type == "f16" else gguf.LlamaFileType.ALL_F32)
    w.add_array("pk.codepoints", [int(c) for c in m["codepoints"]])
    w.add_string("pk.source_format", m["magic"])
    w.add_uint32("pk.flags", m["flags"])
    if m["log_z"] is not None:
        w.add_float32("pk.self_norm_log_z", m["log_z"])

    def vec(name, v):
        w.add_tensor(name, np.ascontiguousarray(v, dtype=np.float32))

    def lin(name, a):  # PKSM [in][out] -> ggml [out][in]
        w.add_tensor(name, np.ascontiguousarray(a.T, dtype=mat_dtype))

    w.add_tensor("token_embd.weight", np.ascontiguousarray(m["tok"], dtype=mat_dtype))  # [vocab][embd]
    vec("position_embd.weight", m["pos"])  # [context][embd]
    for i, b in enumerate(m["blocks"]):
        vec(f"blk.{i}.attn_norm.weight", b["ln1w"])
        vec(f"blk.{i}.attn_norm.bias", b["ln1b"])
        lin(f"blk.{i}.attn_qkv.weight", b["attnW"])
        vec(f"blk.{i}.attn_qkv.bias", b["attnB"])
        lin(f"blk.{i}.attn_output.weight", b["projW"])
        vec(f"blk.{i}.attn_output.bias", b["projB"])
        vec(f"blk.{i}.ffn_norm.weight", b["ln2w"])
        vec(f"blk.{i}.ffn_norm.bias", b["ln2b"])
        lin(f"blk.{i}.ffn_up.weight", b["fcW"])
        vec(f"blk.{i}.ffn_up.bias", b["fcB"])
        lin(f"blk.{i}.ffn_down.weight", b["fcProjW"])
        vec(f"blk.{i}.ffn_down.bias", b["fcProjB"])
    vec("output_norm.weight", m["lnfw"])
    vec("output_norm.bias", m["lnfb"])

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"{args.gguf}: gpt2, {m['layers']} layers, {m['embd']} wide, vocab {m['vocab']}, context {m['context']}, "
          f"{args.type} (from {m['magic']})", file=sys.stderr)


if __name__ == "__main__":
    main()
