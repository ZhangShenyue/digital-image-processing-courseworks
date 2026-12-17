"""系数序列 <-> 压缩文件 的公共封装。

负责把量化后的整数系数序列经 RLE + Huffman 编码装进 DIPC 容器,
并在解码时还原为系数序列。DCT 与 DWT 共用该层。
"""
from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

import entropy_codec as ec


def encode_sequence(seq: np.ndarray, header: dict, side: bytes = b"") -> bytes:
    tokens = ec.rle_encode(seq)
    header = dict(header)
    header["n_tokens"] = len(tokens)
    header["n_coeff"] = int(seq.size)

    ids: dict[tuple[int, int], int] = {}
    syms = np.empty(len(tokens), dtype=np.int64)
    for i, tok in enumerate(tokens):
        sid = ids.get(tok)
        if sid is None:
            sid = len(ids)
            ids[tok] = sid
        syms[i] = sid

    freqs = dict(Counter(syms.tolist()))
    lengths = ec.huffman_code_lengths(freqs)
    codes = ec.canonical_codes(lengths)
    payload = ec.huffman_encode(syms, codes)
    symbol_table = list(ids.keys())
    return ec.pack(header, symbol_table, lengths, payload, side)


def decode_sequence(data: bytes) -> dict[str, Any]:
    parsed = ec.unpack(data)
    header = parsed["header"]
    lookup = ec.decode_lookup(parsed["lengths"])
    syms = ec.huffman_decode(parsed["payload"], lookup, int(header["n_tokens"]))
    tokens = [parsed["tokens"][int(s)] for s in syms.tolist()]
    values = ec.rle_decode(tokens, int(header["n_coeff"]))
    return {
        "header": header,
        "values": values,
        "side": parsed["side"],
        "size": parsed["size"],
    }
