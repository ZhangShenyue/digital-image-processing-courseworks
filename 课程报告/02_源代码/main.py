"""DCT / DWT 图像压缩实验主程序。

用法:
    python main.py                      # 使用默认目录 D:\\数字图像\\课程报告, 执行全部阶段
    python main.py --root <目录>         # 指定实验根目录
    python main.py --stage prepare      # 只做预处理
    python main.py --stage verify       # 只做变换与编解码验证
    python main.py --stage exp1 ... exp5

目录结构:
    01_预处理 / 02_源代码 / 03_压缩文件 / 04_重建图像 / 05_实验数据 / 06_实验图表
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

import experiments as E

DEFAULT_ROOT = r"D:\数字图像\课程报告"


def record_environment(ctx: E.Context) -> None:
    import cv2
    import matplotlib
    import numpy as np
    import pywt
    import scipy
    import skimage

    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "opencv": cv2.__version__,
        "matplotlib": matplotlib.__version__,
        "pywt": pywt.__version__,
        "scikit-image": skimage.__version__,
        "root": str(ctx.root),
    }
    try:
        import pandas
        info["pandas"] = pandas.__version__
    except Exception:
        info["pandas"] = "未安装"
    out = ctx.data_dir / "运行环境.json"
    out.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print("  环境信息 ->", out.name)


def main() -> int:
    parser = argparse.ArgumentParser(description="DCT / DWT 图像压缩实验")
    parser.add_argument("--root", default=os.environ.get("DIP_ROOT", DEFAULT_ROOT))
    parser.add_argument(
        "--stage",
        default="all",
        choices=["all", "prepare", "verify", "exp1", "exp2", "exp3", "exp4", "exp5"],
    )
    args = parser.parse_args()

    E.setup_matplotlib()
    ctx = E.Context(Path(args.root))
    ctx.make_dirs()
    E.ensure_images(ctx)
    ctx.load_cache()
    print(f"实验根目录: {ctx.root}")
    if ctx.records:
        print(f"已载入历史记录 {len(ctx.records)} 条")

    t0 = time.perf_counter()
    if args.stage in ("all", "prepare"):
        E.prepare(ctx)
    if args.stage in ("all", "verify"):
        E.verify_transforms(ctx)
    if args.stage in ("all", "exp1"):
        E.exp1(ctx)
    if args.stage in ("all", "exp2"):
        E.exp2(ctx)
        ctx.save_cache()
    if args.stage in ("all", "exp3"):
        E.exp3(ctx)
    if args.stage in ("all", "exp4"):
        E.exp4(ctx)
        ctx.save_cache()
    if args.stage in ("all", "exp5"):
        E.exp5(ctx)
    if args.stage == "all":
        record_environment(ctx)

    elapsed = time.perf_counter() - t0
    n_comp = len(list(ctx.comp_dir.rglob("*.dipz")))
    n_recon = len(list(ctx.recon_dir.rglob("*.png")))
    n_fig = len(list(ctx.fig_dir.rglob("*.png")))
    n_csv = len(list(ctx.data_dir.rglob("*.csv")))
    print(
        f"完成: {elapsed:.1f}s | 压缩文件 {n_comp} | 重建图像 {n_recon} | "
        f"图表 {n_fig} | CSV {n_csv}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
