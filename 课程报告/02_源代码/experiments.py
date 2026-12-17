"""五组实验、统计与绘图。

实验一: DCT / DWT 变换特性
实验二: 量化参数扫描
实验三: 三种 DCT 量化策略对比 (相近 BPP)
实验四: DWT 分解层数与子带量化
实验五: 四种算法综合对比 (共同 BPP 区间)
"""
from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pywt
from matplotlib import font_manager
from scipy.fft import dctn

import dct_codec as dc
import dwt_codec as dw
import metrics as M

# --------------------------------------------------------------------------
# 全局设置
# --------------------------------------------------------------------------
IMAGES = ["Mandrill", "Peppers"]
SOURCE_NAMES = {"Mandrill": "mandrill_4.2.03.tiff", "Peppers": "peppers_4.2.07.tiff"}

COLORS = {
    "dct_uniform": "#1f77b4",
    "dct_jpeg": "#d62728",
    "dct_adaptive": "#2ca02c",
    "dwt_haar": "#9467bd",
}

UNIFORM_QS = [1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 20, 24, 32, 40, 48, 64, 96]
JPEG_QFS = [5, 10, 20, 30, 40, 50, 60, 70, 75, 80, 82, 83, 85, 90, 92, 94, 95, 97, 100]
ADAPT_QS = [4, 6, 8, 10, 12, 14, 16, 20, 24, 32, 48, 64]
DWT_QS = [2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 32, 48, 64]
DWT_LEVEL_QS = [4, 8, 16, 24, 32]


@dataclass
class AlgoSpec:
    key: str
    name: str
    folder: str
    param: str
    values: list
    factory: object
    fmt: object

    def tag(self, value) -> str:
        return f"{self.param}{self.fmt(value)}"


ALGOS = [
    AlgoSpec(
        "dct_uniform", "DCT 均匀量化", "DCT_均匀量化", "Q", UNIFORM_QS,
        lambda v: dc.DCTUniformCodec(q=v), lambda v: f"{v:g}",
    ),
    AlgoSpec(
        "dct_jpeg", "DCT JPEG 量化", "DCT_JPEG量化", "QF", JPEG_QFS,
        lambda v: dc.DCTJPEGCodec(qf=v), lambda v: f"{v:g}",
    ),
    AlgoSpec(
        "dct_adaptive", "DCT 自适应量化", "DCT_自适应量化", "Q0", ADAPT_QS,
        lambda v: dc.DCTAdaptiveCodec(q0=v), lambda v: f"{v:g}",
    ),
    AlgoSpec(
        "dwt_haar", "DWT 小波量化", "DWT_小波量化", "Q", DWT_QS,
        lambda v: dw.DWTCodec(q=v, level=3), lambda v: f"{v:g}",
    ),
]
ALGO_BY_KEY = {a.key: a for a in ALGOS}


def setup_matplotlib() -> None:
    for p in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
        if os.path.exists(p):
            try:
                font_manager.fontManager.addfont(p)
            except Exception:
                pass
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 110
    plt.rcParams["savefig.dpi"] = 180
    plt.rcParams["font.size"] = 10.5
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.3
    plt.rcParams["axes.axisbelow"] = True


# --------------------------------------------------------------------------
# 上下文
# --------------------------------------------------------------------------
@dataclass
class Context:
    root: Path
    images: dict = field(default_factory=dict)
    records: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        self.prep_dir = self.root / "01_预处理"
        self.code_dir = self.root / "02_源代码"
        self.comp_dir = self.root / "03_压缩文件"
        self.recon_dir = self.root / "04_重建图像"
        self.data_dir = self.root / "05_实验数据"
        self.fig_dir = self.root / "06_实验图表"
        self.param_data = self.data_dir / "参数实验"
        self.compare_data = self.data_dir / "综合比较"
        self.tables_dir = self.data_dir / "CSV统计表"
        self.fig_dct = self.fig_dir / "DCT分析"
        self.fig_dwt = self.fig_dir / "DWT分析"
        self.fig_param = self.fig_dir / "参数分析"
        self.fig_cmp = self.fig_dir / "算法对比"

    def make_dirs(self) -> None:
        dirs = [
            self.prep_dir, self.code_dir, self.comp_dir,
            self.param_data, self.compare_data, self.tables_dir,
            self.fig_dct, self.fig_dwt, self.fig_param, self.fig_cmp,
            self.recon_dir / "Mandrill", self.recon_dir / "Peppers",
        ]
        dirs += [self.comp_dir / a.folder for a in ALGOS]
        for d in dirs:
            Path(d).mkdir(parents=True, exist_ok=True)

    # -- 记录键 ---------------------------------------------------------
    @staticmethod
    def key(algo: str, tag: str, image: str) -> str:
        return f"{image}|{algo}|{tag}"

    # -- 记录缓存: 支持分阶段运行与复现 --------------------------------
    def cache_file(self) -> Path:
        return self.data_dir / "中间记录.json"

    def save_cache(self) -> None:
        if not self.records:
            return
        payload = {"records": list(self.records.values())}
        self.cache_file().write_text(
            json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
        )

    def load_cache(self) -> None:
        p = self.cache_file()
        if not p.exists():
            return
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return
        for r in payload.get("records", []):
            self.records[self.key(r["algo"], r["tag"], r["image"])] = r

    def get(self, algo: str, tag: str, image: str) -> dict:
        return self.records[self.key(algo, tag, image)]

    def run(self, algo: str, value, image_name: str) -> dict:
        spec = ALGO_BY_KEY[algo]
        tag = spec.tag(value)
        k = self.key(algo, tag, image_name)
        if k in self.records:
            return self.records[k]

        img = self.images[image_name]
        codec = spec.factory(value)

        enc_med, enc_samples = M.timeit(lambda: codec.encode(img), repeat=5, warmup=1)
        data = codec.encode(img)
        dec_med, dec_samples = M.timeit(lambda: codec.decode(data), repeat=5, warmup=1)
        rec = codec.decode(data)

        if rec.shape != img.shape or rec.dtype != np.uint8:
            raise RuntimeError(f"重建图像异常: {rec.shape} {rec.dtype}")

        fname = f"{image_name}_{tag}"
        cpath = self.comp_dir / spec.folder / f"{fname}.dipz"
        cpath.write_bytes(data)

        rpath = self.recon_dir / image_name / f"{algo}_{tag}.png"
        cv2.imencode(".png", rec)[1].tofile(str(rpath))

        # 独立回读解码, 验证压缩文件可脱离内存数据独立解码
        dec2 = codec.decode(cpath.read_bytes())
        if not np.array_equal(dec2, rec):
            raise RuntimeError(f"压缩文件独立解码结果不一致: {cpath}")

        rec_dict = {
            "image": image_name,
            "algo": algo,
            "algo_name": spec.name,
            "param": spec.param,
            "param_value": float(value),
            "tag": tag,
            "bytes": len(data),
            "bpp": M.bpp(len(data), img.shape),
            "psnr": M.psnr(img, rec),
            "ssim": M.ssim(img, rec),
            "enc_time": enc_med,
            "dec_time": dec_med,
            "enc_samples": enc_samples,
            "dec_samples": dec_samples,
            "file": str(cpath.relative_to(self.root)).replace("\\", "/"),
            "recon": str(rpath.relative_to(self.root)).replace("\\", "/"),
        }
        if algo == "dwt_haar":
            rec_dict["level"] = int(codec.level)
        self.records[k] = rec_dict
        print(
            f"  [{image_name:8s}] {spec.name:12s} {tag:6s} "
            f"bpp={rec_dict['bpp']:.3f} psnr={rec_dict['psnr']:.2f} "
            f"ssim={rec_dict['ssim']:.4f} enc={enc_med*1000:.0f}ms dec={dec_med*1000:.0f}ms"
        )
        return rec_dict

    def rows(self, algo: str | None = None, image: str | None = None) -> list[dict]:
        out = []
        for r in self.records.values():
            if algo and r["algo"] != algo:
                continue
            if image and r["image"] != image:
                continue
            out.append(r)
        return out


# --------------------------------------------------------------------------
# 预处理
# --------------------------------------------------------------------------
def find_source(root: Path, image: str) -> Path:
    exact = root / SOURCE_NAMES[image]
    if exact.exists():
        return exact
    stem = image.lower()
    for p in root.iterdir():
        if p.is_file() and p.suffix.lower() in (".tif", ".tiff"):
            if stem in p.name.lower() or (image == "Mandrill" and "4.2.03" in p.name):
                return p
    raise FileNotFoundError(f"未找到 {image} 的原始 TIFF 文件于 {root}")


def load_images(ctx: Context) -> None:
    """读取并校验两张原始 TIFF, 转为 8 位灰度, 不写入任何文件。"""
    for name in IMAGES:
        path = find_source(ctx.root, name)
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise RuntimeError(f"OpenCV 读取失败: {path}")
        if raw.ndim == 3:
            gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
        else:
            gray = raw
        if gray.shape != (512, 512):
            raise RuntimeError(f"{path.name} 尺寸为 {gray.shape}, 预期 512x512, 不擅自缩放")
        if gray.dtype != np.uint8:
            raise RuntimeError(f"{path.name} 数据类型为 {gray.dtype}, 预期 uint8")
        if int(gray.min()) < 0 or int(gray.max()) > 255:
            raise RuntimeError(f"{path.name} 像素范围异常")
        ctx.images[name] = gray


def ensure_images(ctx: Context) -> None:
    if len(ctx.images) != len(IMAGES):
        load_images(ctx)


def prepare(ctx: Context) -> None:
    print("[预处理] 读取原始 TIFF ...")
    load_images(ctx)
    for name in IMAGES:
        path = find_source(ctx.root, name)
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        gray = ctx.images[name]
        out = ctx.prep_dir / f"{name.lower()}_gray.png"
        cv2.imencode(".png", gray)[1].tofile(str(out))
        g = int(gray.min()), int(gray.max())
        print(
            f"  {name:8s} 源文件={path.name} 源通道={3 if raw.ndim==3 else 1} "
            f"源尺寸={raw.shape} -> 灰度 {gray.shape} {gray.dtype} "
            f"范围=[{g[0]},{g[1]}] -> {out.name}"
        )


# --------------------------------------------------------------------------
# 变换验证
# --------------------------------------------------------------------------
def verify_transforms(ctx: Context) -> dict:
    print("[验证] 变换与编解码自检 ...")
    img = ctx.images["Mandrill"]
    report: dict = {"image": "Mandrill", "shape": list(img.shape)}

    coef = dc.dct_blocks(img)
    rec = dc.idct_blocks(coef)
    err = float(np.abs(rec - img.astype(np.float64)).max())
    report["dct_idct_max_abs_error"] = err
    report["dct_idct_psnr"] = M.psnr(img, dc.clip_image(rec))

    coeffs = dw.DWTCodec.decompose(img, 3)
    rec_w = dw.DWTCodec.reconstruct(coeffs)
    err_w = int(np.abs(rec_w.astype(np.int32) - img.astype(np.int32)).max())
    report["dwt_idwt_max_abs_error"] = err_w
    report["dwt_idwt_psnr"] = M.psnr(img, rec_w)

    # 编码/解码闭环: q=1 时量化系数为整数, 应逐位精确恢复
    c = dc.DCTUniformCodec(q=1)
    data = c.encode(img)
    seq_ref = dc.zigzag_sequence(dc.quantize(coef, 1.0))
    from codec_common import decode_sequence
    parsed = decode_sequence(data)
    report["dct_coding_coeff_exact"] = bool(np.array_equal(parsed["values"], seq_ref))
    report["dct_coding_psnr"] = M.psnr(img, c.decode(data))

    d = dw.DWTCodec(q=1, level=3)
    data_w = d.encode(img)
    parsed_w = decode_sequence(data_w)
    qs = [b["q"] for b in parsed_w["header"]["bands"]]
    flat = [coeffs[0]]
    for i in range(1, 4):
        flat.extend(coeffs[i])
    ref = np.concatenate([np.rint(a / q).ravel() for a, q in zip(flat, qs)])
    report["dwt_coding_coeff_exact"] = bool(np.array_equal(parsed_w["values"], ref))
    report["dwt_coding_psnr"] = M.psnr(img, d.decode(data_w))

    report["ok"] = bool(
        err < 1e-6
        and err_w == 0
        and report["dct_coding_coeff_exact"]
        and report["dwt_coding_coeff_exact"]
    )
    # 完全一致时 PSNR 为无穷大, JSON 无法表示, 记为字符串
    for key in ("dct_idct_psnr", "dwt_idwt_psnr", "dct_coding_psnr", "dwt_coding_psnr"):
        value = report.get(key)
        if isinstance(value, float) and not np.isfinite(value):
            report[key] = "Infinity(完全一致)"
    out = ctx.data_dir / "验证结果.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("  " + json.dumps(report, ensure_ascii=False))
    if not report["ok"]:
        raise RuntimeError("变换/编码验证未通过")
    return report


# --------------------------------------------------------------------------
# 实验一: 变换特性
# --------------------------------------------------------------------------
def _dwt_layout(img: np.ndarray, level: int) -> np.ndarray:
    """把多级小波系数拼成与原图同尺寸的嵌套布局, 用于显示。"""
    coeffs = pywt.wavedec2(img.astype(np.float64), dw.WAVELET, level=level, mode=dw.MODE)
    canvas = np.zeros(img.shape, dtype=np.float64)
    h, w = img.shape
    cA = coeffs[0]
    canvas[: cA.shape[0], : cA.shape[1]] = np.log1p(np.abs(cA))
    for lvl in range(level, 0, -1):
        cH, cV, cD = coeffs[level - lvl + 1]
        hh, ww = cH.shape
        canvas[:hh, ww:2 * ww] = np.log1p(np.abs(cH))
        canvas[hh:2 * hh, :ww] = np.log1p(np.abs(cV))
        canvas[hh:2 * hh, ww:2 * ww] = np.log1p(np.abs(cD))
    return canvas


def _annotate_bands(ax, level: int, size: int) -> None:
    box = dict(boxstyle="round,pad=0.18", fc="black", ec="none", alpha=0.45)
    s0 = size // (2 ** level)
    ax.text(s0 * 0.5, s0 * 0.5, "LL", color="yellow", fontsize=11,
            weight="bold", ha="center", va="center", bbox=box)
    for lvl in range(level, 0, -1):
        s = size // (2 ** lvl)
        ax.text(s * 1.5, s * 0.5, f"LH{lvl}", color="cyan", fontsize=9,
                ha="center", va="center", bbox=box)
        ax.text(s * 0.5, s * 1.5, f"HL{lvl}", color="cyan", fontsize=9,
                ha="center", va="center", bbox=box)
        ax.text(s * 1.5, s * 1.5, f"HH{lvl}", color="cyan", fontsize=9,
                ha="center", va="center", bbox=box)


def exp1(ctx: Context) -> None:
    print("[实验一] DCT / DWT 变换特性 ...")
    setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.4))
    for ax, name in zip(axes, IMAGES):
        ax.imshow(ctx.images[name], cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{name} 原始灰度图 (512x512)")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(ctx.fig_dir / "原始灰度图像.png", bbox_inches="tight")
    plt.close(fig)

    rows = []
    for name in IMAGES:
        img = ctx.images[name]

        # 全图 DCT 频谱 (DCT 非周期, 不做 fftshift, 低频固定位于左上角)
        f = dctn(img.astype(np.float64), norm="ortho")
        mag = 20.0 * np.log10(np.abs(f) / np.abs(f).max() + 1e-12)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
        im = axes[0].imshow(mag, cmap="inferno", vmin=-80, vmax=0)
        axes[0].set_title(f"{name} 二维 DCT 归一化幅度谱 (dB, 低频在左上)")
        axes[0].set_xlabel("水平频率 u")
        axes[0].set_ylabel("垂直频率 v")
        fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.03, label="幅度 (dB)")
        im2 = axes[1].imshow(mag[:64, :64], cmap="inferno", vmin=-80, vmax=0)
        axes[1].set_title("左上 64x64 低频区域放大")
        axes[1].set_xlabel("u")
        axes[1].set_ylabel("v")
        fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.03, label="幅度 (dB)")
        fig.tight_layout()
        fig.savefig(ctx.fig_dct / f"{name}_DCT频谱.png", bbox_inches="tight")
        plt.close(fig)

        # DCT 能量集中度
        coef = dctn(img.astype(np.float64), norm="ortho")
        energy = np.sort(coef.ravel() ** 2)[::-1]
        total = energy.sum()
        cum = np.cumsum(energy) / total
        n = energy.size
        e1 = float(cum[int(0.01 * n) - 1])
        e5 = float(cum[int(0.05 * n) - 1])
        e10 = float(cum[int(0.10 * n) - 1])

        # DWT 各级
        for level in (1, 2, 3):
            canvas = _dwt_layout(img, level)
            fig, ax = plt.subplots(figsize=(5.6, 5.0))
            ax.imshow(canvas, cmap="viridis")
            _annotate_bands(ax, level, img.shape[0])
            ax.set_title(f"{name} Haar 小波 {level} 级分解")
            ax.axis("off")
            fig.tight_layout()
            fig.savefig(ctx.fig_dwt / f"{name}_DWT_L{level}.png", bbox_inches="tight")
            plt.close(fig)

        coeffs = pywt.wavedec2(img.astype(np.float64), dw.WAVELET, level=3, mode=dw.MODE)
        en_ll = float(np.sum(coeffs[0] ** 2))
        en_detail = float(sum(np.sum(c ** 2) for trio in coeffs[1:] for c in trio))
        en_all = en_ll + en_detail
        lvl_share = {}
        for i, trio in enumerate(coeffs[1:], start=1):
            lvl_share[f"level{4 - i}"] = float(sum(np.sum(c ** 2) for c in trio) / en_all)

        rows.append({
            "image": name,
            "dct_energy_top1pct": round(e1, 4),
            "dct_energy_top5pct": round(e5, 4),
            "dct_energy_top10pct": round(e10, 4),
            "dwt_LL_energy_share": round(en_ll / en_all, 4),
            "dwt_detail_energy_share": round(en_detail / en_all, 4),
            "dwt_L3_detail_share": round(lvl_share["level3"], 4),
            "dwt_L2_detail_share": round(lvl_share["level2"], 4),
            "dwt_L1_detail_share": round(lvl_share["level1"], 4),
        })
        print(f"  {name}: DCT top1%={e1:.3f} top5%={e5:.3f}; DWT LL={en_ll/en_all:.3f}")

    save_csv(rows, ctx.param_data / "实验一_变换统计.csv")
    print("  图表与统计已保存")


# --------------------------------------------------------------------------
# 实验二: 参数扫描
# --------------------------------------------------------------------------
def exp2(ctx: Context) -> None:
    print("[实验二] 量化参数扫描 ...")
    for spec in ALGOS:
        for name in IMAGES:
            for v in spec.values:
                ctx.run(spec.key, v, name)

    rows = decorate(ctx.rows())
    save_csv(rows, ctx.param_data / "实验二_参数扫描.csv")
    save_csv(rows, ctx.tables_dir / "实验二_参数扫描.csv")

    setup_matplotlib()
    for spec in ALGOS:
        for name in IMAGES:
            rs = sorted(
                [r for r in ctx.rows() if r["algo"] == spec.key and r["image"] == name],
                key=lambda r: r["param_value"],
            )
            x = [r["param_value"] for r in rs]
            fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
            axes[0].plot(x, [r["psnr"] for r in rs], "o-", color=COLORS[spec.key])
            axes[0].set_title(f"PSNR — {spec.param}")
            axes[0].set_ylabel("PSNR (dB)")
            axes[1].plot(x, [r["ssim"] for r in rs], "s-", color=COLORS[spec.key])
            axes[1].set_title("SSIM")
            axes[1].set_ylabel("SSIM")
            axes[2].plot(x, [r["bpp"] for r in rs], "^-", color=COLORS[spec.key])
            axes[2].set_title("实际 BPP")
            axes[2].set_ylabel("BPP (bit/pixel)")
            for ax in axes:
                ax.set_xlabel(spec.param)
                ax.grid(True, alpha=0.3)
            fig.suptitle(f"{spec.name} — {name} 参数影响")
            fig.tight_layout(rect=[0, 0, 1, 0.90])
            fig.savefig(
                ctx.fig_param / f"{spec.key}_{name}_参数曲线.png", bbox_inches="tight"
            )
            plt.close(fig)

    # 重建图像对比 (每个算法取 4 个量化档)
    for spec in ALGOS:
        for name in IMAGES:
            rs = sorted(
                [r for r in ctx.rows() if r["algo"] == spec.key and r["image"] == name],
                key=lambda r: r["bpp"],
            )
            picks = [rs[0], rs[len(rs) // 3], rs[2 * len(rs) // 3], rs[-1]]
            fig, axes = plt.subplots(1, 5, figsize=(17, 3.8))
            axes[0].imshow(ctx.images[name], cmap="gray", vmin=0, vmax=255)
            axes[0].set_title("原始")
            axes[0].axis("off")
            for ax, r in zip(axes[1:], picks):
                rec = cv2.imdecode(
                    np.fromfile(str(ctx.root / r["recon"]), dtype=np.uint8), cv2.IMREAD_GRAYSCALE
                )
                ax.imshow(rec, cmap="gray", vmin=0, vmax=255)
                ax.set_title(
                    f"{r['tag']}\nBPP={r['bpp']:.2f} PSNR={r['psnr']:.1f}dB", fontsize=9
                )
                ax.axis("off")
            fig.suptitle(f"{spec.name} — {name} 不同量化强度重建结果")
            fig.tight_layout(rect=[0, 0, 1, 0.90])
            fig.savefig(
                ctx.fig_param / f"重建对比_{spec.key}_{name}.png", bbox_inches="tight"
            )
            plt.close(fig)
    print("  参数曲线与重建对比图已保存")


# --------------------------------------------------------------------------
# 实验三: 三种 DCT 策略
# --------------------------------------------------------------------------
def _interp(rs: list[dict], key: str, bpp_grid: np.ndarray) -> np.ndarray:
    rs = sorted(rs, key=lambda r: r["bpp"])
    x = np.array([r["bpp"] for r in rs])
    y = np.array([r[key] for r in rs])
    return np.interp(bpp_grid, x, y)


def rows_for(ctx: Context, algo: str, image: str) -> list[dict]:
    """取某算法在默认配置下的记录; DWT 仅保留三级分解, 避免与层数实验混用。"""
    rs = ctx.rows(algo, image)
    if algo == "dwt_haar":
        rs = [
            r for r in rs
            if int(r.get("level", 3)) == 3 and "detail_weight" not in r
        ]
    return rs


def common_bpp(ctx: Context, algos: list[str], image: str, margin: float = 0.02) -> tuple[float, float]:
    lo = max(min(r["bpp"] for r in rows_for(ctx, a, image)) for a in algos)
    hi = min(max(r["bpp"] for r in rows_for(ctx, a, image)) for a in algos)
    return lo * (1 + margin), hi * (1 - margin)


def nearest(ctx: Context, algo: str, image: str, target: float) -> dict:
    rs = rows_for(ctx, algo, image)
    return min(rs, key=lambda r: abs(r["bpp"] - target))


def exp3(ctx: Context) -> None:
    print("[实验三] 三种 DCT 量化策略对比 ...")
    dct_algos = ["dct_uniform", "dct_jpeg", "dct_adaptive"]
    rows = []
    setup_matplotlib()

    for name in IMAGES:
        lo, hi = common_bpp(ctx, dct_algos, name)
        if lo >= hi:
            raise RuntimeError(f"{name}: 三种 DCT 算法无共同 BPP 区间")
        points = np.linspace(lo, hi, 3)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        for algo in dct_algos:
            rs = rows_for(ctx, algo, name)
            sp = ALGO_BY_KEY[algo]
            xs = [r["bpp"] for r in rs]
            axes[0].plot(xs, [r["psnr"] for r in rs], "o-", ms=4,
                         color=COLORS[algo], label=sp.name)
            axes[1].plot(xs, [r["ssim"] for r in rs], "o-", ms=4,
                         color=COLORS[algo], label=sp.name)
        axes[0].set_xlabel("BPP (bit/pixel)")
        axes[0].set_ylabel("PSNR (dB)")
        axes[0].set_title(f"{name}: PSNR — BPP")
        axes[1].set_xlabel("BPP (bit/pixel)")
        axes[1].set_ylabel("SSIM")
        axes[1].set_title(f"{name}: SSIM — BPP")
        for ax in axes:
            ax.legend(fontsize=9)
        fig.tight_layout()
        fig.savefig(ctx.fig_param / f"DCT策略对比_{name}.png", bbox_inches="tight")
        plt.close(fig)

        for target in points:
            for algo in dct_algos:
                r = nearest(ctx, algo, name, float(target))
                rows.append({
                    "image": name,
                    "target_bpp": round(float(target), 4),
                    "algo": algo,
                    "algo_name": ALGO_BY_KEY[algo].name,
                    "param": r["tag"],
                    "actual_bpp": round(r["bpp"], 4),
                    "psnr": round(r["psnr"], 3),
                    "ssim": round(r["ssim"], 4),
                    "bytes": r["bytes"],
                    "enc_time_ms": round(r["enc_time"] * 1000, 2),
                    "dec_time_ms": round(r["dec_time"] * 1000, 2),
                })
            print(f"  {name} target BPP={target:.2f}")

    save_csv(rows, ctx.compare_data / "实验三_DCT策略对比.csv")
    save_csv(rows, ctx.tables_dir / "实验三_DCT策略对比.csv")


# --------------------------------------------------------------------------
# 实验四: DWT 分解层数
# --------------------------------------------------------------------------
def exp4(ctx: Context) -> None:
    print("[实验四] DWT 分解层数与子带量化 ...")
    rows = []
    for name in IMAGES:
        for level in (1, 2, 3):
            for q in DWT_LEVEL_QS:
                existing = [
                    r for r in ctx.records.values()
                    if r["algo"] == "dwt_haar" and r["image"] == name
                    and r.get("level") == level and abs(r["param_value"] - q) < 1e-9
                ]
                if existing:
                    continue
                codec = dw.DWTCodec(q=q, level=level)
                tag = f"L{level}_Q{q:g}"
                img = ctx.images[name]
                enc_med, _ = M.timeit(lambda: codec.encode(img), repeat=5, warmup=1)
                data = codec.encode(img)
                dec_med, _ = M.timeit(lambda: codec.decode(data), repeat=5, warmup=1)
                rec = codec.decode(data)
                cpath = ctx.comp_dir / "DWT_小波量化" / f"{name}_{tag}.dipz"
                cpath.write_bytes(data)
                rpath = ctx.recon_dir / name / f"dwt_haar_{tag}.png"
                cv2.imencode(".png", rec)[1].tofile(str(rpath))
                ctx.records[Context.key("dwt_haar", tag, name)] = {
                    "image": name, "algo": "dwt_haar", "algo_name": "DWT 小波量化",
                    "param": "Q", "param_value": float(q), "tag": tag,
                    "bytes": len(data), "bpp": M.bpp(len(data), img.shape),
                    "psnr": M.psnr(img, rec), "ssim": M.ssim(img, rec),
                    "enc_time": enc_med, "dec_time": dec_med,
                    "enc_samples": [], "dec_samples": [],
                    "file": str(cpath.relative_to(ctx.root)).replace("\\", "/"),
                    "recon": str(rpath.relative_to(ctx.root)).replace("\\", "/"),
                    "level": level,
                }

    setup_matplotlib()
    for name in IMAGES:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        for level in (1, 2, 3):
            rs = sorted(
                [r for r in ctx.records.values()
                 if r["algo"] == "dwt_haar" and r["image"] == name
                 and r.get("level") == level and "detail_weight" not in r
                 and r["param_value"] in DWT_LEVEL_QS],
                key=lambda r: r["param_value"],
            )
            for r in rs:
                rows.append({
                    "image": name, "level": level, "q": r["param_value"],
                    "actual_bpp": round(r["bpp"], 4), "psnr": round(r["psnr"], 3),
                    "ssim": round(r["ssim"], 4), "bytes": r["bytes"],
                    "enc_time_ms": round(r["enc_time"] * 1000, 2),
                    "dec_time_ms": round(r["dec_time"] * 1000, 2),
                })
            axes[0].plot([r["param_value"] for r in rs], [r["psnr"] for r in rs],
                         "o-", label=f"{level} 级分解")
            axes[1].plot([r["bpp"] for r in rs], [r["psnr"] for r in rs],
                         "o-", label=f"{level} 级分解")
        axes[0].set_xlabel("基础量化步长 Q")
        axes[0].set_ylabel("PSNR (dB)")
        axes[0].set_title(f"{name}: PSNR — Q")
        axes[1].set_xlabel("BPP (bit/pixel)")
        axes[1].set_ylabel("PSNR (dB)")
        axes[1].set_title(f"{name}: PSNR — BPP")
        for ax in axes:
            ax.legend()
        fig.tight_layout()
        fig.savefig(ctx.fig_param / f"DWT层数对比_{name}.png", bbox_inches="tight")
        plt.close(fig)

        # 同一 Q 下三种层数的重建对比
        fig, axes = plt.subplots(1, 4, figsize=(15, 4))
        axes[0].imshow(ctx.images[name], cmap="gray", vmin=0, vmax=255)
        axes[0].set_title("原始")
        axes[0].axis("off")
        for ax, level in zip(axes[1:], (1, 2, 3)):
            r = [x for x in ctx.records.values()
                 if x["algo"] == "dwt_haar" and x["image"] == name
                 and x.get("level") == level and "detail_weight" not in x
                 and x["param_value"] == 16][0]
            rec = cv2.imdecode(np.fromfile(str(ctx.root / r["recon"]), dtype=np.uint8),
                               cv2.IMREAD_GRAYSCALE)
            ax.imshow(rec, cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"{level} 级 Q=16\nBPP={r['bpp']:.2f} PSNR={r['psnr']:.1f}dB", fontsize=9)
            ax.axis("off")
        fig.suptitle(f"{name}: 不同小波分解层数重建结果 (Q=16)")
        fig.tight_layout(rect=[0, 0, 1, 0.90])
        fig.savefig(ctx.fig_param / f"DWT层数重建_{name}.png", bbox_inches="tight")
        plt.close(fig)

    save_csv(rows, ctx.compare_data / "实验四_DWT层数对比.csv")
    save_csv(rows, ctx.tables_dir / "实验四_DWT层数对比.csv")

    # 子带量化强度: 固定 Q=16、3 级分解, 只改变细节子带倍率 w
    w_rows = []
    for name in IMAGES:
        for w in (0.5, 1.0, 2.0):
            tag = f"L3_Q16_W{w:g}"
            key = Context.key("dwt_haar", tag, name)
            if key not in ctx.records:
                codec = dw.DWTCodec(q=16, level=3, detail_weight=w)
                img = ctx.images[name]
                enc_med, _ = M.timeit(lambda: codec.encode(img), repeat=5, warmup=1)
                data = codec.encode(img)
                dec_med, _ = M.timeit(lambda: codec.decode(data), repeat=5, warmup=1)
                rec = codec.decode(data)
                cpath = ctx.comp_dir / "DWT_小波量化" / f"{name}_{tag}.dipz"
                cpath.write_bytes(data)
                rpath = ctx.recon_dir / name / f"dwt_haar_{tag}.png"
                cv2.imencode(".png", rec)[1].tofile(str(rpath))
                ctx.records[key] = {
                    "image": name, "algo": "dwt_haar", "algo_name": "DWT 小波量化",
                    "param": "Q", "param_value": 16.0, "tag": tag,
                    "bytes": len(data), "bpp": M.bpp(len(data), img.shape),
                    "psnr": M.psnr(img, rec), "ssim": M.ssim(img, rec),
                    "enc_time": enc_med, "dec_time": dec_med,
                    "enc_samples": [], "dec_samples": [],
                    "file": str(cpath.relative_to(ctx.root)).replace("\\", "/"),
                    "recon": str(rpath.relative_to(ctx.root)).replace("\\", "/"),
                    "level": 3, "detail_weight": w,
                }
            r = ctx.records[key]
            w_rows.append({
                "image": name, "detail_weight": w, "q": 16, "level": 3,
                "actual_bpp": round(r["bpp"], 4), "psnr": round(r["psnr"], 3),
                "ssim": round(r["ssim"], 4), "bytes": r["bytes"],
                "file": r["file"],
            })

    if w_rows:
        save_csv(w_rows, ctx.compare_data / "实验四_子带量化强度.csv")
        save_csv(w_rows, ctx.tables_dir / "实验四_子带量化强度.csv")
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
        for name, mk in (("Mandrill", "o"), ("Peppers", "s")):
            rs = sorted([r for r in w_rows if r["image"] == name],
                        key=lambda x: x["detail_weight"])
            axes[0].plot([r["detail_weight"] for r in rs], [r["psnr"] for r in rs],
                         mk + "-", label=name)
            axes[1].plot([r["detail_weight"] for r in rs], [r["actual_bpp"] for r in rs],
                         mk + "-", label=name)
        axes[0].set_xlabel("细节子带量化倍率 w")
        axes[0].set_ylabel("PSNR (dB)")
        axes[0].set_title("子带量化强度 — PSNR (Q=16, 3 级)")
        axes[1].set_xlabel("细节子带量化倍率 w")
        axes[1].set_ylabel("BPP (bit/pixel)")
        axes[1].set_title("子带量化强度 — BPP (Q=16, 3 级)")
        for ax in axes:
            ax.legend()
        fig.tight_layout()
        fig.savefig(ctx.fig_param / "DWT子带量化强度.png", bbox_inches="tight")
        plt.close(fig)


# --------------------------------------------------------------------------
# 实验五: 综合对比 (BPP 精确匹配)
# --------------------------------------------------------------------------
EXP5_TOL = 0.03
EXP5_FRACTIONS = (0.15, 0.50, 0.85)


def bpp_range(ctx: Context, algo: str, image: str) -> tuple[float, float]:
    """算法在给定图像上实际可达到的 BPP 范围 (来自真实压缩文件)。"""
    rs = rows_for(ctx, algo, image)
    if not rs:
        raise RuntimeError(f"{image} / {algo} 缺少参数扫描记录")
    return min(r["bpp"] for r in rs), max(r["bpp"] for r in rs)


def _is_monotonic(rs: list[dict]) -> bool:
    """检查 BPP 是否随量化参数增大而单调下降 (判定能否使用二分搜索)。"""
    ordered = sorted(rs, key=lambda r: r["param_value"])
    diffs = np.diff([r["bpp"] for r in ordered])
    return bool(np.all(diffs < 0))


def _probe(ctx: Context, algo: str, image: str, value: float,
           cache: dict) -> tuple[int, float]:
    """只做一次编码, 返回 (压缩文件字节数, 实际 BPP); 结果写入缓存。"""
    key = (algo, image, round(float(value), 4))
    if key in cache:
        return cache[key]
    spec = ALGO_BY_KEY[algo]
    data = spec.factory(value).encode(ctx.images[image])
    item = (len(data), M.bpp(len(data), ctx.images[image].shape))
    cache[key] = item
    return item


def _candidate_params(algo: str, p_lo: float, p_hi: float, cap: int = 48) -> list[float]:
    """在相邻两个量化参数之间生成候选网格, 不同算法使用不同步长。"""
    lo, hi = sorted((float(p_lo), float(p_hi)))
    if algo == "dct_uniform":
        vals = [float(v) for v in range(max(1, int(np.floor(lo))), int(np.ceil(hi)) + 1)]
    elif algo == "dct_jpeg":
        vals = [float(v) for v in range(max(1, int(np.ceil(lo))),
                                         min(100, int(np.floor(hi))) + 1)]
    elif algo == "dct_adaptive":
        vals = list(np.arange(np.ceil(lo * 4) / 4, np.floor(hi * 4) / 4 + 1e-9, 0.25))
    elif algo == "dwt_haar":
        vals = list(np.arange(np.ceil(lo * 8) / 8, np.floor(hi * 8) / 8 + 1e-9, 0.125))
    else:
        vals = [lo, (lo + hi) / 2.0, hi]
    vals = sorted({round(float(v), 4) for v in vals})
    if len(vals) > cap:
        idx = np.linspace(0, len(vals) - 1, cap).round().astype(int)
        vals = [vals[i] for i in sorted(set(idx.tolist()))]
    return vals


def _search_param(ctx: Context, algo: str, image: str, target: float,
                  cache: dict, tol: float = EXP5_TOL) -> tuple[float, float, bool]:
    """为目标 BPP 搜索量化参数, 返回 (参数值, 实际 BPP, 是否满足容差)。

    先在已有扫描点中取最接近者; 若偏差超过容差, 则在相邻两个参数之间
    按算法可用的离散/连续步长加密搜索, 仍不满足时逐次扩大参数窗口。
    """
    rs = sorted(rows_for(ctx, algo, image), key=lambda r: r["bpp"])
    bpps = np.array([r["bpp"] for r in rs])
    nearest_i = int(np.argmin(np.abs(bpps - target)))
    best_v = float(rs[nearest_i]["param_value"])
    best_bpp = float(bpps[nearest_i])
    if abs(best_bpp - target) / target <= tol:
        return best_v, best_bpp, True

    below = [r for r in rs if r["bpp"] <= target]
    above = [r for r in rs if r["bpp"] > target]
    if not below or not above:
        return best_v, best_bpp, abs(best_bpp - target) / target <= tol

    by_param = sorted(rs, key=lambda r: r["param_value"])
    a, b = below[-1], above[0]
    ia, ib = by_param.index(a), by_param.index(b)
    lo_p, hi_p = sorted((float(a["param_value"]), float(b["param_value"])))

    for attempt in range(3):
        for value in _candidate_params(algo, lo_p, hi_p):
            _, bp = _probe(ctx, algo, image, value, cache)
            if abs(bp - target) < abs(best_bpp - target):
                best_v, best_bpp = value, bp
        if abs(best_bpp - target) / target <= tol:
            return best_v, best_bpp, True
        # 仍未满足: 向两侧各扩大一个相邻参数区间后继续
        lo_i = max(0, ia - attempt - 1)
        hi_i = min(len(by_param) - 1, ib + attempt + 1)
        lo_p = min(lo_p, float(by_param[lo_i]["param_value"]))
        hi_p = max(hi_p, float(by_param[hi_i]["param_value"]))

    return best_v, best_bpp, abs(best_bpp - target) / target <= tol


def _comparison_row(name: str, spec: AlgoSpec, target: float, r: dict) -> dict:
    """整理一行比较数据, 新增字段的同时保留原有字段。"""
    err = abs(r["bpp"] - target) / target * 100.0
    return {
        "image": name,
        "algorithm": spec.name,
        "target_bpp": round(float(target), 4),
        "actual_bpp": round(r["bpp"], 4),
        "bpp_error_pct": round(err, 3),
        "quantization_params": r["tag"],
        "compressed_bytes": r["bytes"],
        "psnr": round(r["psnr"], 3),
        "ssim": round(r["ssim"], 4),
        "encode_time": round(r["enc_time"], 4),
        "decode_time": round(r["dec_time"], 4),
        "algo": spec.key,
        "algo_name": spec.name,
        "param": r["tag"],
        "param_value": r["param_value"],
        "bytes": r["bytes"],
        "enc_time_ms": round(r["enc_time"] * 1000, 2),
        "dec_time_ms": round(r["dec_time"] * 1000, 2),
        "file": r["file"],
    }


def _choose_target(ctx: Context, algos: list[str], name: str, nominal: float,
                   lo: float, hi: float, cache: dict,
                   tol: float = EXP5_TOL) -> tuple[float, float]:
    """在名义目标附近微调, 选取四种算法都能落在容差内的实际可达点。

    只改变"比较档位"的位置, 不改变任何 BPP / PSNR / SSIM 数值。
    返回 (调整后的目标 BPP, 该点上四种算法的最坏相对偏差)。
    """
    best_t, best_worst = nominal, float("inf")
    for shift in (0.0, -0.01, 0.01, -0.02, 0.02, -0.03, 0.03,
                  -0.05, 0.05, -0.07, 0.07):
        t = nominal * (1.0 + shift)
        if not (lo < t < hi):
            continue
        worst = 0.0
        for algo in algos:
            _, bpp, _ = _search_param(ctx, algo, name, t, cache)
            worst = max(worst, abs(bpp - t) / t)
        if worst < best_worst:
            best_t, best_worst = t, worst
        if worst <= tol:
            return t, worst
    return best_t, best_worst


def exp5(ctx: Context) -> None:
    print("[实验五] 四种算法综合对比 (BPP 精确匹配) ...")
    setup_matplotlib()
    algos = [a.key for a in ALGOS]
    cache: dict = {}
    summary: list[dict] = []
    table: list[dict] = []
    all_picks: dict[str, dict[str, dict]] = {}
    all_targets: dict[str, list[float]] = {}

    print("  参数范围 / 实际 BPP 覆盖 / BPP 单调性:")
    for spec in ALGOS:
        for name in IMAGES:
            rs = sorted(rows_for(ctx, spec.key, name), key=lambda r: r["param_value"])
            r_lo, r_hi = bpp_range(ctx, spec.key, name)
            print(
                f"    {name:8s} {spec.name:12s} "
                f"{spec.param}∈[{rs[0]['param_value']:g},{rs[-1]['param_value']:g}] "
                f"BPP∈[{r_lo:.3f},{r_hi:.3f}] 单调={_is_monotonic(rs)}"
            )

    for name in IMAGES:
        lo, hi = common_bpp(ctx, algos, name, margin=0.03)
        if lo >= hi:
            print(f"  [警告] {name}: 四种算法没有共同 BPP 区间, 如实跳过")
            continue
        nominal = [lo + f * (hi - lo) for f in EXP5_FRACTIONS]
        targets = []
        for t0 in nominal:
            t1, worst = _choose_target(ctx, algos, name, t0, lo, hi, cache)
            if abs(t1 - t0) > 1e-9:
                print(f"    目标微调: {t0:.4f} -> {t1:.4f} "
                      f"(四算法最坏可达偏差 {worst * 100:.2f}%)")
            targets.append(t1)
        print(f"  {name}: 共同区间 [{lo:.3f}, {hi:.3f}], "
              f"目标 BPP {[round(t, 3) for t in targets]}")

        picks: dict[str, dict] = {}
        point_stats = []
        for t in targets:
            details = []
            for spec in ALGOS:
                value, _bpp, _ok = _search_param(ctx, spec.key, name, float(t), cache)
                record = ctx.run(spec.key, value, name)
                row = _comparison_row(name, spec, float(t), record)
                table.append(row)
                picks[f"{spec.key}@{t:.4f}"] = record
                details.append(row)
                flag = "" if row["bpp_error_pct"] <= 3.0 else "  <-- 超过 3%"
                print(f"    t={t:.4f} {spec.name:12s} {row['quantization_params']:>8s} "
                      f"BPP={row['actual_bpp']:.4f} 偏差={row['bpp_error_pct']:.2f}%{flag}")

            point_stats.append({
                "target_bpp": round(float(t), 4),
                "max_error_pct": max(d["bpp_error_pct"] for d in details),
                "within_3pct": all(d["bpp_error_pct"] <= 3.0 for d in details),
            })

        all_picks[name] = picks
        all_targets[name] = targets

        # 率失真曲线 (横坐标一律使用 actual_bpp)
        fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8))
        for spec in ALGOS:
            rs = sorted(rows_for(ctx, spec.key, name), key=lambda r: r["bpp"])
            axes[0].plot([r["bpp"] for r in rs], [r["psnr"] for r in rs],
                         "o-", ms=4, color=COLORS[spec.key], label=spec.name)
            axes[1].plot([r["bpp"] for r in rs], [r["ssim"] for r in rs],
                         "o-", ms=4, color=COLORS[spec.key], label=spec.name)
            xs = [picks[f"{spec.key}@{t:.4f}"]["bpp"] for t in targets]
            axes[0].scatter(xs, [picks[f"{spec.key}@{t:.4f}"]["psnr"] for t in targets],
                            s=70, facecolors="none", edgecolors="black", zorder=5, linewidths=1.0)
            axes[1].scatter(xs, [picks[f"{spec.key}@{t:.4f}"]["ssim"] for t in targets],
                            s=70, facecolors="none", edgecolors="black", zorder=5, linewidths=1.0)
        for t in targets:
            axes[0].axvline(t, color="gray", ls=":", lw=0.9)
            axes[1].axvline(t, color="gray", ls=":", lw=0.9)
        axes[0].set_xlabel("实际 BPP (bit/pixel)")
        axes[0].set_ylabel("PSNR (dB)")
        axes[0].set_title(f"{name}: PSNR — BPP 率失真曲线")
        axes[1].set_xlabel("实际 BPP (bit/pixel)")
        axes[1].set_ylabel("SSIM")
        axes[1].set_title(f"{name}: SSIM — BPP 曲线")
        for ax in axes:
            ax.legend(fontsize=9)
        fig.tight_layout()
        fig.savefig(ctx.fig_cmp / f"率失真_{name}.png", bbox_inches="tight")
        plt.close(fig)

        # 综合对比图: 中间 BPP 档
        mid = float(targets[1])
        fig, axes = plt.subplots(1, 5, figsize=(17.5, 3.9))
        axes[0].imshow(ctx.images[name], cmap="gray", vmin=0, vmax=255)
        axes[0].set_title("原始图像")
        axes[0].axis("off")
        for ax, spec in zip(axes[1:], ALGOS):
            r = picks[f"{spec.key}@{mid:.4f}"]
            rec = cv2.imdecode(np.fromfile(str(ctx.root / r["recon"]), dtype=np.uint8),
                               cv2.IMREAD_GRAYSCALE)
            ax.imshow(rec, cmap="gray", vmin=0, vmax=255)
            ax.set_title(
                f"{spec.name}\nBPP={r['bpp']:.3f} PSNR={r['psnr']:.1f}dB SSIM={r['ssim']:.3f}",
                fontsize=8.5,
            )
            ax.axis("off")
        fig.suptitle(f"{name}: 相近 BPP ({mid:.3f}) 下四种算法重建对比")
        fig.tight_layout(rect=[0, 0, 1, 0.90])
        fig.savefig(ctx.fig_cmp / f"综合对比_{name}.png", bbox_inches="tight")
        plt.close(fig)

        # 耗时对比
        fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4))
        width = 0.25
        idx = np.arange(len(ALGOS))
        for j, t in enumerate(targets):
            enc = [picks[f"{a.key}@{t:.4f}"]["enc_time"] * 1000 for a in ALGOS]
            dec = [picks[f"{a.key}@{t:.4f}"]["dec_time"] * 1000 for a in ALGOS]
            axes[0].bar(idx + (j - 1) * width, enc, width, label=f"BPP≈{t:.3f}")
            axes[1].bar(idx + (j - 1) * width, dec, width, label=f"BPP≈{t:.3f}")
        for ax, title in zip(axes, ("编码时间", "解码时间")):
            ax.set_xticks(idx)
            ax.set_xticklabels([a.name for a in ALGOS], fontsize=8, rotation=12)
            ax.set_ylabel("时间 (ms)")
            ax.set_title(f"{name}: {title} (中位数, 5 次)")
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(ctx.fig_cmp / f"耗时对比_{name}.png", bbox_inches="tight")
        plt.close(fig)

        summary.append({
            "image": name,
            "bpp_min": round(lo, 4),
            "bpp_max": round(hi, 4),
            "targets": [round(float(t), 4) for t in targets],
            "points": point_stats,
        })

    # 两图对比: 不同线型区分图像, 不同颜色区分算法
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))
    titles = ("两种测试图像的 PSNR–BPP 率失真曲线", "两种测试图像的 SSIM–BPP 曲线")
    for ax, metric, ylabel, title in zip(axes, ("psnr", "ssim"),
                                         ("PSNR (dB)", "SSIM"), titles):
        for spec in ALGOS:
            for name, ls in (("Mandrill", "-"), ("Peppers", "--")):
                rs = sorted(rows_for(ctx, spec.key, name), key=lambda r: r["bpp"])
                ax.plot([r["bpp"] for r in rs], [r[metric] for r in rs],
                        ls, color=COLORS[spec.key], lw=1.6,
                        label=f"{spec.name}-{name}")
                if name in all_picks:
                    xs = [all_picks[name][f"{spec.key}@{t:.4f}"]["bpp"]
                          for t in all_targets[name]]
                    ys = [all_picks[name][f"{spec.key}@{t:.4f}"][metric]
                          for t in all_targets[name]]
                    ax.scatter(xs, ys, marker="o", s=48, facecolor="black",
                               edgecolor="white", linewidths=0.6, zorder=6)
        ax.set_xlabel("实际 BPP (bit/pixel)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=6.5, ncol=2)
    fig.tight_layout()
    fig.savefig(ctx.fig_cmp / "双图性能对比.png", bbox_inches="tight")
    plt.close(fig)

    save_csv(table, ctx.compare_data / "实验五_综合比较.csv")
    save_csv(table, ctx.tables_dir / "实验五_综合比较.csv")
    (ctx.compare_data / "实验五_共同BPP区间.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# --------------------------------------------------------------------------
# 工具
# --------------------------------------------------------------------------
def decorate(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        out.append({
            "image": r["image"],
            "algo": r["algo"],
            "algo_name": r["algo_name"],
            "param": r["tag"],
            "param_value": r["param_value"],
            "bytes": r["bytes"],
            "bpp": round(r["bpp"], 4),
            "psnr": round(r["psnr"], 3),
            "ssim": round(r["ssim"], 4),
            "enc_time_ms": round(r["enc_time"] * 1000, 2),
            "dec_time_ms": round(r["dec_time"] * 1000, 2),
            "file": r["file"],
        })
    return out


def save_csv(rows: list[dict], path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"空数据表: {path}")
    fields = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"  -> {Path(path).name} ({len(rows)} 行)")
