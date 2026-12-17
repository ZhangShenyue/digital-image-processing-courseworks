"""DCT 压缩编解码: 均匀量化 / JPEG 量化矩阵 / 局部方差自适应量化。

变换为 8x8 分块的二维 DCT-II(正交归一化), 像素先做 -128 电平平移。
量化系数序列按 "块光栅顺序 + 块内 zigzag" 排列, 再经 RLE + Huffman 编码。
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.fft import dctn, idctn

import codec_common
import entropy_codec as ec

BLOCK = 8

# JPEG 标准亮度量化矩阵 (ITU-T T.81, Annex K)
JPEG_LUMA_Q = np.array(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=np.float64,
)


def jpeg_quant_table(qf: int) -> np.ndarray:
    """按质量因子缩放 JPEG 亮度量化矩阵 (libjpeg 标准缩放)。"""
    qf = int(np.clip(qf, 1, 100))
    scale = 5000.0 / qf if qf < 50 else 200.0 - 2.0 * qf
    table = np.floor((JPEG_LUMA_Q * scale + 50.0) / 100.0)
    return np.clip(table, 1, 255)


def to_blocks(image: np.ndarray) -> np.ndarray:
    """(H,W) -> (bh,bw,8,8)"""
    h, w = image.shape
    if h % BLOCK or w % BLOCK:
        raise ValueError(f"图像尺寸必须为 8 的倍数, 当前 {image.shape}")
    x = image.astype(np.float64) - 128.0
    return x.reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK).transpose(0, 2, 1, 3)


def from_blocks(blocks: np.ndarray) -> np.ndarray:
    bh, bw, _, _ = blocks.shape
    x = blocks.transpose(0, 2, 1, 3).reshape(bh * BLOCK, bw * BLOCK)
    return x + 128.0


def dct_blocks(image: np.ndarray) -> np.ndarray:
    return dctn(to_blocks(image), axes=(-2, -1), norm="ortho")


def idct_blocks(coef: np.ndarray) -> np.ndarray:
    return from_blocks(idctn(coef, axes=(-2, -1), norm="ortho"))


def quantize(coef: np.ndarray, q: np.ndarray | float) -> np.ndarray:
    qq = np.asarray(q, dtype=np.float64)
    if qq.ndim == 0:
        return np.round(coef / float(qq))
    if qq.shape == (BLOCK, BLOCK):
        return np.round(coef / qq[None, None, :, :])
    if qq.shape == coef.shape[:2]:
        return np.round(coef / qq[:, :, None, None])
    raise ValueError(f"量化矩阵形状不支持: {qq.shape}")


def dequantize(coef_q: np.ndarray, q: np.ndarray | float) -> np.ndarray:
    qq = np.asarray(q, dtype=np.float64)
    if qq.ndim == 0:
        return coef_q * float(qq)
    if qq.shape == (BLOCK, BLOCK):
        return coef_q * qq[None, None, :, :]
    if qq.shape == coef_q.shape[:2]:
        return coef_q * qq[:, :, None, None]
    raise ValueError(f"量化矩阵形状不支持: {qq.shape}")


def zigzag_sequence(coef_q: np.ndarray) -> np.ndarray:
    """(bh,bw,8,8) -> 按块光栅顺序、块内 zigzag 展开的一维序列。"""
    seq = coef_q[:, :, ec.ZZ_R, ec.ZZ_C].reshape(-1)
    return np.rint(seq).astype(np.int64)


def sequence_to_blocks(seq: np.ndarray, bh: int, bw: int) -> np.ndarray:
    coef = np.asarray(seq, dtype=np.float64).reshape(bh, bw, BLOCK * BLOCK)
    out = np.empty((bh, bw, BLOCK, BLOCK), dtype=np.float64)
    out[:, :, ec.ZZ_R, ec.ZZ_C] = coef
    return out


def clip_image(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


class DCTCodecBase:
    """DCT 压缩编解码公共实现。子类提供量化策略。"""

    algo = "dct"
    name = "DCT"

    def quant_matrix(self, image: np.ndarray) -> tuple[np.ndarray | float, bytes, dict]:
        raise NotImplementedError

    def encode(self, image: np.ndarray) -> bytes:
        coef = dct_blocks(image)
        q, side, qmeta = self.quant_matrix(image)
        coef_q = quantize(coef, q)
        seq = zigzag_sequence(coef_q)
        bh, bw = coef.shape[:2]
        header = {
            "algo": self.algo,
            "transform": "dct8",
            "shape": [int(image.shape[0]), int(image.shape[1])],
            "blocks": [int(bh), int(bw)],
            "n_coeff": int(seq.size),
            **qmeta,
        }
        return codec_common.encode_sequence(seq, header, side)

    def decode(self, data: bytes) -> np.ndarray:
        parsed = codec_common.decode_sequence(data)
        header = parsed["header"]
        bh, bw = header["blocks"]
        coef_q = sequence_to_blocks(parsed["values"], bh, bw)
        q = self.rebuild_quant(header, parsed["side"], (bh, bw))
        coef = dequantize(coef_q, q)
        img = idct_blocks(coef)
        return clip_image(img)

    def rebuild_quant(self, header: dict, side: bytes, blocks: tuple[int, int]):
        raise NotImplementedError


class DCTUniformCodec(DCTCodecBase):
    """算法一: 统一步长量化。"""

    algo = "dct_uniform"
    name = "DCT 均匀量化"

    def __init__(self, q: float = 8.0) -> None:
        self.q = float(q)

    def quant_matrix(self, image: np.ndarray):
        return self.q, b"", {"quant": "uniform", "q": self.q}

    def rebuild_quant(self, header: dict, side: bytes, blocks):
        return float(header["q"])


class DCTJPEGCodec(DCTCodecBase):
    """算法二: JPEG 标准亮度量化矩阵 + 质量因子缩放。"""

    algo = "dct_jpeg"
    name = "DCT JPEG 量化"

    def __init__(self, qf: int = 75) -> None:
        self.qf = int(qf)

    def quant_matrix(self, image: np.ndarray):
        table = jpeg_quant_table(self.qf)
        return table, b"", {"quant": "jpeg", "qf": self.qf}

    def rebuild_quant(self, header: dict, side: bytes, blocks):
        return jpeg_quant_table(header["qf"])


class DCTAdaptiveCodec(DCTCodecBase):
    """算法三: 基于 8x8 块局部方差的自适应量化。

    设块 b 的像素方差为 sigma^2_b, 归一化纹理度
        s_b = sigma^2_b / (sigma^2_b + tau)  in [0,1)
    自适应步长
        Q_b = Q0 * (1 + alpha * (1 - 2 s_b))
    平滑块 (s_b -> 0) 步长放大到 Q0(1+alpha), 纹理块 (s_b -> 1) 减小到 Q0(1-alpha)。
    每块实际步长量化为整数并写入压缩文件 (side info), 解码端据此反量化。
    """

    algo = "dct_adaptive"
    name = "DCT 自适应量化"

    def __init__(self, q0: float = 16.0, alpha: float = 0.5, tau: float = 400.0) -> None:
        self.q0 = float(q0)
        self.alpha = float(alpha)
        self.tau = float(tau)

    def block_variance(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape
        blocks = image.astype(np.float64).reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK)
        blocks = blocks.transpose(0, 2, 1, 3)
        return blocks.var(axis=(-2, -1))

    def quant_matrix(self, image: np.ndarray):
        var = self.block_variance(image)
        s = var / (var + self.tau)
        q = self.q0 * (1.0 + self.alpha * (1.0 - 2.0 * s))
        q = np.clip(np.rint(q), 1, 255).astype(np.uint8)
        side = q.tobytes()
        meta = {
            "quant": "adaptive",
            "q0": self.q0,
            "alpha": self.alpha,
            "tau": self.tau,
            "qmap_shape": [int(q.shape[0]), int(q.shape[1])],
            "qmap_min": int(q.min()),
            "qmap_max": int(q.max()),
            "qmap_mean": float(q.mean()),
        }
        return q.astype(np.float64), side, meta

    def rebuild_quant(self, header: dict, side: bytes, blocks):
        shape = tuple(header["qmap_shape"])
        return np.frombuffer(side, dtype=np.uint8).reshape(shape).astype(np.float64)


# --------------------------------------------------------------------------
# 与容器层的衔接
# --------------------------------------------------------------------------
def codec_encode_sequence(seq: np.ndarray, header: dict, side: bytes = b"") -> bytes:
    tokens = ec.rle_encode(seq)
    header = dict(header)
    header["n_tokens"] = len(tokens)
    header["n_coeff"] = int(seq.size)
    return _pack_tokens(tokens, header, side)


def _pack_tokens(tokens, header, side) -> bytes:
    from collections import Counter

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
    return ec.pack(header, tokens, lengths, payload, side)


def codec_decode_sequence(data: bytes) -> dict[str, Any]:
    parsed = ec.unpack(data)
    header = parsed["header"]
    n_tokens = int(header["n_tokens"])
    lookup = ec.decode_lookup(parsed["lengths"])
    syms = ec.huffman_decode(parsed["payload"], lookup, n_tokens)
    tokens = [parsed["tokens"][int(s)] for s in syms.tolist()]
    values = ec.rle_decode(tokens, int(header["n_coeff"]))
    return {"header": header, "values": values, "side": parsed["side"], "size": parsed["size"]}
