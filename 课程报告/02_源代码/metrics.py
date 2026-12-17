"""评价指标与计时工具。

指标:
    PSNR : 峰值信噪比, 单位 dB
    SSIM : 结构相似性, data_range=255
    BPP  : 每像素比特数, 依据压缩文件实际字节数计算
    time : time.perf_counter(), 预热 1 次, 正式 5 次, 取中位数
"""
from __future__ import annotations

import time
from typing import Callable, Sequence

import numpy as np
from skimage.metrics import structural_similarity


def psnr(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """PSNR(dB)。完全相同时返回 inf。"""
    a = np.asarray(original, dtype=np.float64)
    b = np.asarray(reconstructed, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"尺寸不一致: {a.shape} vs {b.shape}")
    mse = float(np.mean((a - b) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10(255.0 ** 2 / mse))


def ssim(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """SSIM, 明确使用 data_range=255 与 7x7 高斯窗(skimage 默认)。"""
    return float(
        structural_similarity(
            np.asarray(original),
            np.asarray(reconstructed),
            data_range=255,
        )
    )


def bpp(file_size_bytes: int, shape: Sequence[int]) -> float:
    """BPP = 8 * 压缩文件字节数 / 像素总数。"""
    h, w = int(shape[0]), int(shape[1])
    return 8.0 * float(file_size_bytes) / float(h * w)


def timeit(fn: Callable[[], object], repeat: int = 5, warmup: int = 1) -> tuple[float, list[float]]:
    """返回 (中位数耗时, 全部样本)。先预热, 再正式计时 repeat 次。"""
    start = time.perf_counter()
    fn()
    warm = time.perf_counter() - start
    samples: list[float] = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    _ = warm
    return float(np.median(samples)), samples
