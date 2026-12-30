"""Abliterate the sojufx NemoChonk NVFP4 checkpoint.

Applies OpenUncensored's published per-block rank-3 basis (blocks 8-35, s=1.15):
    T = W - B diag(s) B^T W
on every dense residual writer of the block: attention.wo, shared_experts.w2,
routed_expert_up_proj, ffn.ffn.w2 (all BF16 in this checkpoint, optionally paired
with an FP32 qscale_weight that marks an MXFP8 target).

- BF16 tensor: round to BF16 with 3 rounds of error feedback along B.
- Tensor with qscale_weight: store on the FP8 e4m3fn grid the loader will quantize
  to; double the block scale where an edited value would exceed 448; 5 rounds of
  error feedback along B.
Everything else is copied byte-for-byte.
"""
import json, os, re, shutil, struct, sys
import numpy as np

SRC = "/home/tux/models/NemoChonk-Nano-95B-A7B-Preview-NVFP4"
EDIT = sys.argv[1] if len(sys.argv) > 1 else "/home/tux/nemochonk-ablit/abliteration_edit.safetensors"
DST = sys.argv[2] if len(sys.argv) > 2 else "/home/tux/models/NemoChonk-Nano-95B-A7B-Preview-NVFP4-abliterated"
UNDO = sys.argv[3] if len(sys.argv) > 3 else "/home/tux/nemochonk-ablit/undo_original_tensors.safetensors"

WRITER = re.compile(r"^layers\.(\d+)\.(attention\.wo|shared_experts\.w2|routed_expert_up_proj|ffn\.ffn\.w2)\.weight$")
FP8_MAX = 448.0
DT = {"BF16": np.uint16, "F32": np.float32, "F16": np.float16, "I32": np.int32,
      "U8": np.uint8, "F8_E4M3": np.uint8, "I64": np.int64, "BOOL": np.bool_}


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), n + 8


def read_tensor(f, h, off, name):
    e = h[name]; a, b = e["data_offsets"]
    f.seek(off + a)
    return np.frombuffer(f.read(b - a), dtype=DT[e["dtype"]]).reshape(e["shape"])


def bf16_to_f64(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def f64_to_bf16(x):
    f = np.asarray(x, dtype=np.float64).astype(np.float32)
    u = f.view(np.uint32)
    lsb = (u >> 16) & 1
    return ((u + np.uint32(0x7FFF) + lsb) >> 16).astype(np.uint16)


def f32_to_bf16(f):
    u = np.asarray(f, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & 1
    return ((u + np.uint32(0x7FFF) + lsb) >> 16).astype(np.uint16)


def fp8_round(x, scale):
    """Round x/scale to the FP8 e4m3fn grid, then dequantize."""
    s = np.asarray(x, dtype=np.float64) / scale
    a = np.minimum(np.abs(s), FP8_MAX)
    _, e = np.frexp(a)
    step_n = np.ldexp(1.0, e - 4)
    q_n = np.round(a / step_n) * step_n
    q_s = np.round(a / 2.0**-9) * 2.0**-9
    out = np.where(a >= 2.0**-6, q_n, q_s)
    out = np.minimum(out, FP8_MAX) * np.sign(s)
    return out * scale


def edit(W0, B, s, qscale):
    T = W0 - B @ (s[:, None] * (B.T @ W0))
    if qscale is None:
        tgt = T.copy()
        for _ in range(3):
            W1 = bf16_to_f64(f64_to_bf16(tgt))
            tgt = tgt + B @ (B.T @ (T - W1))
        return f64_to_bf16(W1), None
    sc = qscale.copy()
    rows, cols = W0.shape
    need = (np.abs(T).reshape(rows, cols // 32, 32).max(-1) / sc) > FP8_MAX
    while need.any():
        sc = np.where(need, sc * 2, sc)
        need = (np.abs(T).reshape(rows, cols // 32, 32).max(-1) / sc) > FP8_MAX
    S = np.repeat(sc, 32, axis=1)
    tgt = T.copy()
    deq = T
    for _ in range(5):
        deq = fp8_round(tgt, S)
        tgt = tgt + B @ (B.T @ (T - deq))
    return f32_to_bf16(deq), sc.astype(np.float32)


def main():
    params = json.load(open(os.path.join(SRC, "params.json")))
    pat = params["hybrid_layer_pattern"]
    blocks = []; b = -1
    for c in pat:
        if c in "M*": b += 1
        blocks.append(b)
    eh, eoff = read_header(EDIT)
    with open(EDIT, "rb") as f:
        edata = f.read()
    Bs, ss = {}, {}
    for k, e in eh.items():
        if k == "__metadata__": continue
        a, c = e["data_offsets"]
        arr = np.frombuffer(edata[eoff + a:eoff + c], dtype=np.float32)
        if k.startswith("B."): Bs[int(k.split(".")[1])] = arr.reshape(e["shape"]).astype(np.float64)
        elif k.startswith("s."): ss[int(k.split(".")[1])] = arr.astype(np.float64)
    print("edit blocks:", sorted(Bs), "strength:", ss[sorted(ss)[0]].tolist(), flush=True)

    idx = json.load(open(os.path.join(SRC, "consolidated.safetensors.index.json")))
    wm = idx["weight_map"]
    os.makedirs(DST, exist_ok=True)
    if os.path.abspath(SRC) != os.path.abspath(DST):
        for name in ("params.json", "tekken.json", "consolidated.safetensors.index.json"):
            shutil.copyfile(os.path.join(SRC, name), os.path.join(DST, name))

    undo = {}   # name -> (dtype, shape, bytes)
    shards = sorted(set(wm.values()))
    for shard in shards:
        sp = os.path.join(SRC, shard); dp = os.path.join(DST, shard)
        h, off = read_header(sp)
        keys = [k for k in h if k != "__metadata__"]
        todo = []
        for k in keys:
            m = WRITER.match(k)
            if m and blocks[int(m.group(1))] in Bs:
                todo.append((k, blocks[int(m.group(1))]))
        if not todo:
            if os.path.abspath(sp) != os.path.abspath(dp):
                shutil.copyfile(sp, dp)
            print(shard, "copied unchanged", flush=True)
            continue
        print(shard, len(todo), "tensors to edit", flush=True)
        new_bytes = {}
        with open(sp, "rb") as fi:
            for k, blk in todo:
                e = h[k]
                a, c = e["data_offsets"]; fi.seek(off + a); orig = fi.read(c - a)
                undo[k] = (e["dtype"], e["shape"], orig)
                W = np.frombuffer(orig, dtype=DT[e["dtype"]]).reshape(e["shape"])
                W0 = bf16_to_f64(W) if e["dtype"] == "BF16" else W.astype(np.float64)
                qk = k.replace(".weight", ".qscale_weight")
                qscale = None; qe = None; qorig = None
                if qk in h:
                    qe = h[qk]; qa, qc = qe["data_offsets"]; fi.seek(off + qa); qorig = fi.read(qc - qa)
                    undo[qk] = (qe["dtype"], qe["shape"], qorig)
                    qscale = np.frombuffer(qorig, dtype=np.float32).reshape(qe["shape"]).astype(np.float64)
                newW, newsc = edit(W0, Bs[blk], ss[blk], qscale)
                new_bytes[k] = ("BF16", e["shape"], newW.tobytes())
                if qe is not None:
                    new_bytes[qk] = (qe["dtype"], qe["shape"], newsc.astype(np.float32).tobytes())
                print("  edited", k, "block", blk, "qscale", qe is not None, flush=True)
        # write new shard in original key order (stream unchanged tensors in chunks)
        tmp = dp + ".tmp"
        final = {}; cursor = 0
        for k in keys:
            if k in new_bytes:
                dt, shp, raw = new_bytes[k]; ln = len(raw)
            else:
                e = h[k]; dt, shp = e["dtype"], e["shape"]; ln = e["data_offsets"][1] - e["data_offsets"][0]
            final[k] = {"dtype": dt, "shape": shp, "data_offsets": [cursor, cursor + ln]}
            cursor += ln
        final["__metadata__"] = h.get("__metadata__", {})
        hdr = json.dumps(final, separators=(",", ":")).encode()
        with open(sp, "rb") as fi, open(tmp, "wb") as fo:
            fo.write(struct.pack("<Q", len(hdr))); fo.write(hdr)
            for k in keys:
                if k in new_bytes:
                    fo.write(new_bytes[k][2])
                else:
                    e = h[k]; a, c = e["data_offsets"]; fi.seek(off + a)
                    left = c - a
                    while left > 0:
                        chunk = fi.read(min(left, 64 << 20))
                        if not chunk: raise RuntimeError("short read " + k)
                        fo.write(chunk); left -= len(chunk)
        os.replace(tmp, dp)
        print(shard, "written", os.path.getsize(dp), flush=True)
        # persist undo entries for this shard immediately (crash-safe), then remove source
        uh, uoff = (read_header(UNDO) if os.path.exists(UNDO) else ({}, 8))
        ub = open(UNDO, "rb").read() if os.path.exists(UNDO) else b""
        allu = {}
        if ub:
            ue = uh; ubase = uoff
            for kk, ee in ue.items():
                if kk == "__metadata__": continue
                aa, cc = ee["data_offsets"]
                allu[kk] = (ee["dtype"], ee["shape"], ub[ubase + aa:ubase + cc])
        for kk in list(undo):
            allu[kk] = undo[kk]
        undo = {}
        uhdr = {}; uparts = []; ucur = 0
        for kk in sorted(allu):
            dt, shp, raw = allu[kk]
            uhdr[kk] = {"dtype": dt, "shape": shp, "data_offsets": [ucur, ucur + len(raw)]}
            uparts.append(raw); ucur += len(raw)
        uhdr["__metadata__"] = {"source": SRC}
        ubh = json.dumps(uhdr, separators=(",", ":")).encode()
        with open(UNDO + ".tmp", "wb") as fo:
            fo.write(struct.pack("<Q", len(ubh))); fo.write(ubh)
            for raw in uparts: fo.write(raw)
        os.replace(UNDO + ".tmp", UNDO)
        if os.path.abspath(sp) != os.path.abspath(dp):
            os.remove(sp)
        print(shard, "source removed; undo entries:", len(allu), flush=True)
    print("ALL DONE ->", DST, "undo:", UNDO, os.path.getsize(UNDO), flush=True)


if __name__ == "__main__":
    main()
