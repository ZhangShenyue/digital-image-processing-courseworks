"""熵编码与自定义压缩容器。

实现内容:
    * zigzag 扫描顺序 (8x8, 与 JPEG 标准顺序一致)
    * 零值游程编码 (RLE): 序列 -> [(run, value), ..., (尾部零个数, 0)]
    * 规范 Huffman 编码 / 解码
    * 二进制容器格式 DIPC: 元数据(JSON) + 符号表 + 码长表 + 附加数据 + 位流

容器字节布局 (小端):
    magic       4B  b"DIPC"
    version     1B  1
    header_len  4B  JSON 元数据长度
    header      ..  UTF-8 JSON
    n_symbols   4B  符号个数
    symbol_tbl  ..  每个符号: uleb128(run) + zigzag_uleb128(value)
    code_lens   ..  每个符号 u8 码长 (n_symbols 字节)
    side_len    4B  附加数据长度 (自适应量化的每块量化步长等)
    side        ..  附加数据
    payload_len 4B  Huffman 位流长度
    payload     ..  位流

所有开销(文件头、元数据、符号表、码长表、附加数据)均计入压缩文件大小。
"""
from __future__ import annotations

import heapq
import json
import struct
from typing import Iterable, Sequence

import numpy as np

MAGIC = b"DIPC"
VERSION = 1


# --------------------------------------------------------------------------
# zigzag
# --------------------------------------------------------------------------
def zigzag_indices(n: int = 8) -> list[tuple[int, int]]:
    """生成 n x n 的 zigzag 扫描坐标序列(从左上到右下)。"""
    order: list[tuple[int, int]] = []
    for s in range(2 * n - 1):
        if s % 2 == 0:
            r = min(s, n - 1)
            c = s - r
            while r >= 0 and c <= n - 1:
                order.append((r, c))
                r -= 1
                c += 1
        else:
            c = min(s, n - 1)
            r = s - c
            while c >= 0 and r <= n - 1:
                order.append((r, c))
                r += 1
                c -= 1
    return order


ZZ = zigzag_indices(8)
ZZ_R = np.array([p[0] for p in ZZ], dtype=np.int64)
ZZ_C = np.array([p[1] for p in ZZ], dtype=np.int64)


# --------------------------------------------------------------------------
# RLE
# --------------------------------------------------------------------------
def rle_encode(values: np.ndarray) -> list[tuple[int, int]]:
    """零值游程编码。

    返回 [(run, value), ...], 最后一个元素的 value 恒为 0,
    其 run 表示序列末尾连续零的个数。
    """
    v = np.asarray(values).ravel()
    n = int(v.size)
    nz = np.flatnonzero(v)
    if nz.size == 0:
        return [(n, 0)]
    runs = np.empty(nz.size, dtype=np.int64)
    runs[0] = nz[0]
    if nz.size > 1:
        runs[1:] = np.diff(nz) - 1
    vals = v[nz].astype(np.int64)
    tokens = list(zip(runs.tolist(), vals.tolist()))
    tail = n - 1 - int(nz[-1])
    tokens.append((int(tail), 0))
    return tokens


def rle_decode(tokens: Sequence[tuple[int, int]], count: int) -> np.ndarray:
    """RLE 逆变换。count 为原始序列长度。"""
    out = np.zeros(int(count), dtype=np.int64)
    pos = 0
    last = len(tokens) - 1
    for i, (run, val) in enumerate(tokens):
        pos += int(run)
        if i == last:
            break
        if pos >= count:
            raise ValueError("RLE 解码越界")
        out[pos] = int(val)
        pos += 1
    if pos > count:
        raise ValueError("RLE 解码长度超出序列长度")
    return out


# --------------------------------------------------------------------------
# Huffman
# --------------------------------------------------------------------------
def huffman_code_lengths(freqs: dict[int, int]) -> dict[int, int]:
    """由频率表构造 Huffman 码长。"""
    if not freqs:
        raise ValueError("频率表为空")
    if len(freqs) == 1:
        return {next(iter(freqs)): 1}
    heap: list[list] = [[w, i, s] for i, (s, w) in enumerate(sorted(freqs.items()))]
    heapq.heapify(heap)
    counter = len(heap)
    while len(heap) > 1:
        lo = heapq.heappop(heap)
        hi = heapq.heappop(heap)
        heapq.heappush(heap, [lo[0] + hi[0], counter, (lo[2], hi[2])])
        counter += 1
    root = heap[0][2]
    lengths: dict[int, int] = {}

    stack = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        if isinstance(node, tuple):
            stack.append((node[0], depth + 1))
            stack.append((node[1], depth + 1))
        else:
            lengths[int(node)] = max(depth, 1)
    return lengths


def canonical_codes(lengths: dict[int, int]) -> dict[int, tuple[int, int]]:
    """由码长生成规范 Huffman 码 (symbol -> (code, length))。"""
    items = sorted(lengths.items(), key=lambda kv: (kv[1], kv[0]))
    code = 0
    prev = 0
    table: dict[int, tuple[int, int]] = {}
    for sym, length in items:
        code <<= length - prev
        table[int(sym)] = (code, length)
        code += 1
        prev = length
    return table


def decode_lookup(lengths: dict[int, int]) -> dict[tuple[int, int], int]:
    return {(l, c): s for s, (c, l) in canonical_codes(lengths).items()}


class BitWriter:
    __slots__ = ("buf", "acc", "n")

    def __init__(self) -> None:
        self.buf = bytearray()
        self.acc = 0
        self.n = 0

    def write(self, code: int, length: int) -> None:
        self.acc = (self.acc << length) | code
        self.n += length
        while self.n >= 8:
            self.n -= 8
            self.buf.append((self.acc >> self.n) & 0xFF)
            self.acc &= (1 << self.n) - 1

    def finish(self) -> bytes:
        if self.n:
            self.buf.append((self.acc << (8 - self.n)) & 0xFF)
            self.acc = 0
            self.n = 0
        return bytes(self.buf)


class BitReader:
    __slots__ = ("data", "pos", "acc", "n", "total")

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0
        self.acc = 0
        self.n = 0
        self.total = len(data) * 8

    def read_bit(self) -> int:
        if self.n == 0:
            if self.pos >= len(self.data):
                raise ValueError("位流读取越界")
            self.acc = self.data[self.pos]
            self.pos += 1
            self.n = 8
        self.n -= 1
        return (self.acc >> self.n) & 1


def huffman_encode(symbols: np.ndarray, codes: dict[int, tuple[int, int]]) -> bytes:
    bw = BitWriter()
    write = bw.write
    for s in symbols.tolist():
        code, length = codes[s]
        write(code, length)
    return bw.finish()


def huffman_decode(
    payload: bytes, lookup: dict[tuple[int, int], int], count: int
) -> np.ndarray:
    br = BitReader(payload)
    read_bit = br.read_bit
    out = np.empty(int(count), dtype=np.int64)
    code = 0
    length = 0
    filled = 0
    limit = 32
    while filled < count:
        code = (code << 1) | read_bit()
        length += 1
        if length > limit:
            raise ValueError("Huffman 解码失败: 码长超限")
        sym = lookup.get((length, code))
        if sym is not None:
            out[filled] = sym
            filled += 1
            code = 0
            length = 0
    return out


# --------------------------------------------------------------------------
# 二进制容器
# --------------------------------------------------------------------------
def _put_u32(n: int) -> bytes:
    return struct.pack("<I", int(n))


def _get_u32(data: bytes, pos: int) -> tuple[int, int]:
    return struct.unpack_from("<I", data, pos)[0], pos + 4


def _write_uleb(buf: bytearray, value: int) -> None:
    v = int(value)
    if v < 0:
        raise ValueError("uleb128 不支持负数")
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            buf.append(b | 0x80)
        else:
            buf.append(b)
            return


def _read_uleb(data: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        b = data[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7


def _zigzag_enc(v: int) -> int:
    return (v << 1) ^ (v >> 31) if v < 0 else (v << 1)


def _zigzag_dec(u: int) -> int:
    return (u >> 1) ^ -(u & 1)


def pack(
    header: dict,
    symbol_table: Sequence[tuple[int, int]],
    lengths: dict[int, int],
    payload: bytes,
    side: bytes = b"",
) -> bytes:
    """按 DIPC 格式打包。symbol_table 为去重后的符号表, 下标即符号编号。"""
    header_bytes = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    n_sym = len(symbol_table)
    tbl = bytearray()
    for run, val in symbol_table:
        _write_uleb(tbl, int(run))
        _write_uleb(tbl, _zigzag_enc(int(val)))
    lens = bytes(int(lengths[i]) for i in range(n_sym))

    out = bytearray()
    out += MAGIC
    out.append(VERSION)
    out += _put_u32(len(header_bytes))
    out += header_bytes
    out += _put_u32(n_sym)
    out += bytes(tbl)
    out += lens
    out += _put_u32(len(side))
    out += side
    out += _put_u32(len(payload))
    out += payload
    return bytes(out)


def unpack(data: bytes) -> dict:
    if len(data) < 9 or data[:4] != MAGIC:
        raise ValueError("不是合法的 DIPC 压缩文件")
    pos = 4
    version = data[pos]
    pos += 1
    if version != VERSION:
        raise ValueError(f"不支持的容器版本: {version}")
    header_len, pos = _get_u32(data, pos)
    header = json.loads(data[pos:pos + header_len].decode("utf-8"))
    pos += header_len
    n_sym, pos = _get_u32(data, pos)
    tokens: list[tuple[int, int]] = []
    for _ in range(n_sym):
        run, pos = _read_uleb(data, pos)
        zz, pos = _read_uleb(data, pos)
        tokens.append((run, _zigzag_dec(zz)))
    lens = list(data[pos:pos + n_sym])
    pos += n_sym
    side_len, pos = _get_u32(data, pos)
    side = data[pos:pos + side_len]
    pos += side_len
    payload_len, pos = _get_u32(data, pos)
    payload = data[pos:pos + payload_len]
    if len(payload) != payload_len:
        raise ValueError("压缩数据被截断")
    return {
        "header": header,
        "tokens": tokens,
        "lengths": {i: lens[i] for i in range(n_sym)},
        "side": side,
        "payload": payload,
        "size": len(data),
    }
