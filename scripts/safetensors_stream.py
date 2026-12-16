#!/usr/bin/env python3
from __future__ import annotations
import json, os, struct
from pathlib import Path
import torch

_DTYPE_MAP = {
    "F64": torch.float64, "F32": torch.float32, "F16": torch.float16,
    "BF16": torch.bfloat16, "I64": torch.int64, "I32": torch.int32,
    "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8,
    "BOOL": torch.bool,
}

def _numel(shape):
    n = 1
    for x in shape:
        n *= int(x)
    return n

class SafeTensorStream:
    """No-mmap safetensors reader using ordinary open/seek/read."""
    def __init__(self, path):
        self.path = Path(path)
        self._fp = None
        self._header = None
        self._data_start = None

    def open(self):
        if self._fp is not None:
            return self
        fp = open(self.path, "rb", buffering=0)
        raw = fp.read(8)
        if len(raw) != 8:
            fp.close()
            raise ValueError(f"{self.path}: invalid safetensors header")
        header_len = struct.unpack("<Q", raw)[0]
        header_bytes = fp.read(header_len)
        if len(header_bytes) != header_len:
            fp.close()
            raise ValueError(f"{self.path}: truncated header")
        self._fp = fp
        self._header = json.loads(header_bytes.decode("utf-8"))
        self._data_start = 8 + header_len
        return self

    def close(self):
        if self._fp is not None:
            self._fp.close()
            self._fp = None

    def __enter__(self):
        return self.open()

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def keys(self):
        self.open()
        return [k for k in self._header if k != "__metadata__"]

    def info(self, key):
        self.open()
        return self._header[key]

    def get_tensor(self, key):
        self.open()
        info = self.info(key)
        dtype_name = info["dtype"]
        if dtype_name not in _DTYPE_MAP:
            raise TypeError(f"{self.path}:{key}: unsupported dtype {dtype_name}")
        shape = tuple(int(x) for x in info["shape"])
        start, end = (int(x) for x in info["data_offsets"])
        nbytes = end - start
        self._fp.seek(self._data_start + start, os.SEEK_SET)
        raw = bytearray(nbytes)
        mv = memoryview(raw)
        got = 0
        while got < nbytes:
            n = self._fp.readinto(mv[got:])
            if not n:
                raise EOFError(f"{self.path}:{key}: short read {got}/{nbytes}")
            got += n
        t = torch.frombuffer(raw, dtype=_DTYPE_MAP[dtype_name]).reshape(shape)
        if t.numel() != _numel(shape):
            raise ValueError(f"{self.path}:{key}: numel mismatch")
        return t.clone()

def read_weight_map(model_dir):
    model_dir = Path(model_dir).resolve()
    preferred = model_dir / "model.safetensors.index.json"
    idxs = [preferred] if preferred.exists() else sorted(model_dir.glob("*.safetensors.index.json"))
    if idxs:
        with idxs[0].open("r", encoding="utf-8") as f:
            obj = json.load(f)
        wm = obj.get("weight_map")
        if not isinstance(wm, dict):
            raise ValueError(f"{idxs[0]}: missing weight_map")
        return {str(k): str(v) for k, v in wm.items()}
    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files in {model_dir}")
    out = {}
    for sf in shards:
        with SafeTensorStream(sf) as f:
            for k in f.keys():
                if k in out:
                    raise ValueError(f"Duplicate tensor key {k}")
                out[k] = sf.name
    return out
