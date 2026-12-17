"""DWT 压缩编解码 (Haar 小波, 多级二维分解)。

分解结构 (以三级为例):
    A3 | H3 | H2 | H1
    ---+----+----+---
    V3 | D3 |    |
    ...
子带按 "cA_L, (cH_L,cV_L,cD_L), ..., (cH_1,cV_1,cD_1)" 的固定顺序展开,
每个子带内部按行优先序列化, 再整体做零值游程 + Huffman 编码。
不套用 DCT 的 8x8 zigzag 扫描。
"""
from __future__ import annotations

import numpy as np
import pywt

import codec_common

WAVELET = "haar"
MODE = "symmetric"


def detail_factor(level: int, weight: float = 1.0) -> float:
    """细节子带量化倍率(相对基础步长)。level 仅用于标注, 默认各层一致。"""
    return float(weight)


def band_plan(
    shape: tuple[int, int], level: int, detail_weight: float = 1.0
) -> list[tuple[str, tuple[int, int], float]]:
    """返回按序列化顺序排列的 (名称, 形状, 倍率)。倍率相对基础步长。"""
    probe = pywt.wavedec2(np.zeros(shape, dtype=np.float64), WAVELET, level=level, mode=MODE)
    plan: list[tuple[str, tuple[int, int], float]] = [
        ("cA", probe[0].shape, 0.5)
    ]
    for lvl in range(level, 0, -1):
        cH, cV, cD = probe[level - lvl + 1]
        f = detail_factor(lvl, detail_weight)
        plan.append((f"cH{lvl}", cH.shape, f))
        plan.append((f"cV{lvl}", cV.shape, f))
        plan.append((f"cD{lvl}", cD.shape, f))
    return plan


class DWTCodec:
    """算法四: Haar 小波多级分解 + 子带量化。"""

    algo = "dwt_haar"
    name = "DWT 小波量化"

    def __init__(self, q: float = 16.0, level: int = 3, detail_weight: float = 1.0) -> None:
        if level < 1:
            raise ValueError("分解层数至少为 1")
        self.q = float(q)
        self.level = int(level)
        self.detail_weight = float(detail_weight)

    def label(self) -> str:
        return f"L{self.level}_Q{self.q:g}"

    # -- 变换 ------------------------------------------------------------
    @staticmethod
    def decompose(image: np.ndarray, level: int) -> list:
        return pywt.wavedec2(image.astype(np.float64), WAVELET, level=level, mode=MODE)

    @staticmethod
    def reconstruct(coeffs: list) -> np.ndarray:
        img = pywt.waverec2(coeffs, WAVELET, mode=MODE)
        return np.clip(np.rint(img), 0, 255).astype(np.uint8)

    # -- 编码 ------------------------------------------------------------
    def encode(self, image: np.ndarray) -> bytes:
        coeffs = self.decompose(image, self.level)
        plan = band_plan(image.shape, self.level, self.detail_weight)

        bands_meta = []
        seq_parts: list[np.ndarray] = []
        flat = [coeffs[0]]
        for lvl in range(self.level, 0, -1):
            flat.extend(coeffs[self.level - lvl + 1])

        for (name, shape, factor), arr in zip(plan, flat):
            if arr.shape != tuple(shape):
                raise RuntimeError(f"子带形状不符: {name} {arr.shape} vs {shape}")
            q = max(1.0, float(round(self.q * factor)))
            qc = np.rint(arr / q)
            seq_parts.append(qc.reshape(-1))
            bands_meta.append(
                {"name": name, "shape": [int(shape[0]), int(shape[1])], "q": q, "factor": factor}
            )

        seq = np.concatenate(seq_parts).astype(np.int64)
        header = {
            "algo": self.algo,
            "transform": "dwt",
            "wavelet": WAVELET,
            "mode": MODE,
            "level": self.level,
            "shape": [int(image.shape[0]), int(image.shape[1])],
            "q": self.q,
            "bands": bands_meta,
        }
        return codec_common.encode_sequence(seq, header, b"")

    # -- 解码 ------------------------------------------------------------
    def decode(self, data: bytes) -> np.ndarray:
        parsed = codec_common.decode_sequence(data)
        header = parsed["header"]
        values = parsed["values"]
        bands = header["bands"]

        coeffs: list = []
        detail: list = []
        pos = 0
        for band in bands:
            h, w = band["shape"]
            n = h * w
            block = values[pos:pos + n].astype(np.float64).reshape(h, w)
            pos += n
            block = block * float(band["q"])
            name = band["name"]
            if name == "cA":
                coeffs.append(block)
            else:
                detail.append(block)
        # 细节子带按 (cH,cV,cD) 三元组还原, 自粗到细
        for i in range(0, len(detail), 3):
            coeffs.append((detail[i], detail[i + 1], detail[i + 2]))
        return self.reconstruct(coeffs)
