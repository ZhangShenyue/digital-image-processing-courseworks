import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
import csv
from collections import deque
from pathlib import Path

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

# ==================================================
# 一、文件路径与实验参数
# ==================================================

path1 = Path(r"D:\数字图像\作业三\图片1.png")
path2 = Path(r"D:\数字图像\作业三\图片2.png")
gt_path = Path(
    r"D:\数字图像\作业三\26A5D52FD0A07F169A3FF578C37614C7.png"
)

save_dir = Path(r"D:\数字图像\作业三")
save_dir.mkdir(parents=True, exist_ok=True)

# 图片1和图片2按照教师要求共用同一张真值图。

IMAGE_SIZE = (256, 256)
THRESHOLDS = [20, 30, 40, 50, 60, 70, 80]
FINAL_TG = None
K = 4

# 种子点格式为(行, 列)。运行后检查输出的灰度值是否位于脑实质区域。
SEEDS = {
    "图片1": [(128, 96), (128, 160)],
    "图片2": [(128, 96), (128, 160)]
}

KERNEL = np.ones((3, 3), dtype=np.uint8)


# ==================================================
# 二、公共函数
# ==================================================

def read_image(path):
    if not path.exists():
        raise FileNotFoundError(f"找不到图像文件：{path}")

    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)

    if image is None:
        raise ValueError(f"图像读取失败：{path}")

    if image.ndim == 3:
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if image.dtype != np.uint8:
        image = cv2.normalize(
            image, None, 0, 255, cv2.NORM_MINMAX
        ).astype(np.uint8)

    return image


def resize_image(image, is_mask=False):
    interpolation = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
    return cv2.resize(image, IMAGE_SIZE, interpolation=interpolation)


def save_image(path, image):
    path = Path(path)
    success, encoded = cv2.imencode(".png", image)

    if not success:
        raise RuntimeError(f"图片保存失败：{path}")

    encoded.tofile(str(path))


def calculate_metrics(pred, truth):
    pred = pred > 0
    truth = truth > 0

    if pred.shape != truth.shape:
        raise ValueError("预测图像与Ground Truth尺寸不一致")

    tp = np.logical_and(pred, truth).sum()
    tn = np.logical_and(~pred, ~truth).sum()
    fp = np.logical_and(pred, ~truth).sum()
    fn = np.logical_and(~pred, truth).sum()

    dice = 2 * tp / (2 * tp + fp + fn + 1e-10)
    iou = tp / (tp + fp + fn + 1e-10)
    accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-10)
    precision = tp / (tp + fp + 1e-10)
    recall = tp / (tp + fn + 1e-10)

    return {
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "Dice": float(dice),
        "IoU": float(iou),
        "Accuracy": float(accuracy),
        "Precision": float(precision),
        "Recall": float(recall)
    }


def show_binary(image, title):
    plt.imshow(image, cmap="gray", vmin=0, vmax=255)
    plt.title(title)
    plt.axis("off")


# ==================================================
# 三、读取教师提供的MRI图像和唯一真值图
# ==================================================

print("========== 图像读取开始 ==========")

images = {
    "图片1": resize_image(read_image(path1)),
    "图片2": resize_image(read_image(path2))
}

for name, image in images.items():
    print(
        f"{name} | 尺寸={image.shape} | "
        f"灰度范围={image.min()}～{image.max()}"
    )

gt = resize_image(read_image(gt_path), is_mask=True)
_, gt = cv2.threshold(gt, 127, 255, cv2.THRESH_BINARY)

truth_images = {
    "图片1": gt,
    "图片2": gt
}

print("\n========== Ground Truth读取完成 ==========")
print("真值图尺寸：", gt.shape)
print("真值图前景像素数：", int(np.sum(gt > 0)))
print("按照教师要求，图片1和图片2共用同一张真值图。")
print("请确保两幅MRI图像与真值图在空间位置和方向上已经对齐。")

save_image(save_dir / "教师提供的GroundTruth.png", gt)


# ==================================================
# 步骤二：高斯滤波
# ==================================================

print("\n========== 步骤二：高斯滤波 ==========")

blur_images = {}

for name, image in images.items():
    blur = cv2.GaussianBlur(image, (5, 5), 0)
    blur_images[name] = blur
    save_image(save_dir / f"{name}_高斯滤波.png", blur)

    print(f"{name} | 滤波窗口：5×5 | 尺寸：{blur.shape}")

plt.figure(figsize=(10, 5))

for i, name in enumerate(["图片1", "图片2"]):
    plt.subplot(1, 2, i + 1)
    plt.imshow(blur_images[name], cmap="gray", vmin=0, vmax=255)
    plt.title(f"{name}：高斯滤波")
    plt.axis("off")

plt.tight_layout()
plt.savefig(
    save_dir / "两幅MRI高斯滤波结果.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

print("高斯滤波结果已保存。")


# ==================================================
# 步骤三：四种图像分割方法
# ==================================================

methods = ["Otsu", "区域生长", "K-means", "分水岭"]
method_display_names = {
    "Otsu": "大津法",
    "区域生长": "区域生长",
    "K-means": "K均值聚类",
    "分水岭": "分水岭"
}

segmentation_results = {method: {} for method in methods}
runtime_results = {method: {} for method in methods}


# --------------------------------------------------
# 3.1 Otsu全局阈值分割
# --------------------------------------------------

print("\n========== 3.1 Otsu分割 ==========")

otsu_images = {}

for name, image in blur_images.items():
    start_time = time.perf_counter()

    threshold, result = cv2.threshold(
        image, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    result = cv2.morphologyEx(
        result, cv2.MORPH_OPEN, KERNEL
    )

    run_time = time.perf_counter() - start_time

    otsu_images[name] = result
    segmentation_results["Otsu"][name] = result
    runtime_results["Otsu"][name] = run_time

    save_image(save_dir / f"{name}_Otsu.png", result)

    print(f"\n{name}")
    print(f"大津法最佳阈值：{threshold:.2f}")
    print(f"目标像素数：{int(np.sum(result > 0))}")
    print(f"运行时间：{run_time:.6f}秒")

plt.figure(figsize=(10, 8))

for i, name in enumerate(["图片1", "图片2"]):
    plt.subplot(2, 2, i * 2 + 1)
    plt.imshow(blur_images[name], cmap="gray")
    plt.title(f"{name} 高斯滤波")
    plt.axis("off")

    plt.subplot(2, 2, i * 2 + 2)
    show_binary(otsu_images[name], f"{name} 大津法分割")

plt.tight_layout()
plt.savefig(
    save_dir / "Otsu分割结果对照.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()


# --------------------------------------------------
# 3.2 区域生长
# --------------------------------------------------

print("\n========== 3.2 区域生长 ==========")

neighbors = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),            (0, 1),
    (1, -1),  (1, 0),   (1, 1)
]


def region_growing(image, seed, threshold):
    h, w = image.shape
    seed_r, seed_c = seed

    if not (0 <= seed_r < h and 0 <= seed_c < w):
        raise ValueError(f"种子点{seed}超出图像范围")

    visited = np.zeros((h, w), dtype=bool)
    region = np.zeros((h, w), dtype=np.uint8)

    queue = deque([(seed_r, seed_c)])
    visited[seed_r, seed_c] = True

    region_sum = 0.0
    region_count = 0

    while queue:
        r, c = queue.popleft()

        if region_count == 0:
            region_mean = float(image[r, c])
        else:
            region_mean = region_sum / region_count

        if abs(float(image[r, c]) - region_mean) <= threshold:
            region[r, c] = 255
            region_sum += float(image[r, c])
            region_count += 1

            for dr, dc in neighbors:
                nr = r + dr
                nc = c + dc

                if 0 <= nr < h and 0 <= nc < w and not visited[nr, nc]:
                    visited[nr, nc] = True
                    queue.append((nr, nc))

    return region


def multi_seed_growing(image, seeds, threshold):
    result = np.zeros_like(image, dtype=np.uint8)

    for seed in seeds:
        temp = region_growing(image, seed, threshold)
        result = np.maximum(result, temp)

    return cv2.morphologyEx(
        result, cv2.MORPH_OPEN, KERNEL
    )


print("\n种子点检查：")

for name, image in blur_images.items():
    print(name)

    for r, c in SEEDS[name]:
        print(f"种子点({r},{c})灰度值：{int(image[r, c])}")

region_results = {}

print("\n区域生长参数调优：")

for name, image in blur_images.items():
    region_results[name] = {}

    print(f"\n{name}：")

    for t in THRESHOLDS:
        result = multi_seed_growing(image, SEEDS[name], t)
        region_results[name][t] = result

        truth = truth_images[name]

        if truth is not None:
            metrics = calculate_metrics(result, truth)
            print(
                f"Tg={t:2d} | "
                f"目标像素数={int(np.sum(result > 0)):5d} | "
                f"Dice={metrics['Dice']:.4f} | "
                f"IoU={metrics['IoU']:.4f}"
            )
        else:
            print(
                f"Tg={t:2d} | "
                f"目标像素数={int(np.sum(result > 0)):5d} | "
                "无对应真值图，不计算Dice和IoU"
            )

print("\n区域生长参数评价：")

tuning_dice = {}

for t in THRESHOLDS:
    values = []

    for name in images:
        truth = truth_images[name]

        if truth is not None:
            metrics = calculate_metrics(region_results[name][t], truth)
            values.append(metrics["Dice"])

    if values:
        tuning_dice[t] = float(np.mean(values))
        print(f"Tg={t} | 有真值图像的Dice={tuning_dice[t]:.4f}")
    else:
        print(f"Tg={t} | 无真值图，无法评价")

if not tuning_dice:
    raise RuntimeError("区域生长参数调优失败，无法计算两幅图像的平均Dice。")

FINAL_TG = max(tuning_dice, key=tuning_dice.get)
print(
    f"\n区域生长最终采用 Tg={FINAL_TG}，"
    f"两幅MRI图像平均Dice={tuning_dice[FINAL_TG]:.4f}"
)

region_images = {}

for name, image in blur_images.items():
    start_time = time.perf_counter()

    result = multi_seed_growing(
        image, SEEDS[name], FINAL_TG
    )

    run_time = time.perf_counter() - start_time

    region_images[name] = result
    segmentation_results["区域生长"][name] = result
    runtime_results["区域生长"][name] = run_time

    save_image(
        save_dir / f"{name}_区域生长_最终结果.png",
        result
    )

    truth = truth_images[name]

    if truth is not None:
        metrics = calculate_metrics(result, truth)
        print(
            f"{name} | Dice={metrics['Dice']:.4f} | "
            f"IoU={metrics['IoU']:.4f} | "
            f"运行时间={run_time:.6f}秒"
        )
    else:
        print(
            f"{name} | 目标像素数={int(np.sum(result > 0))} | "
            f"运行时间={run_time:.6f}秒 | 无对应真值图"
        )

plt.figure(figsize=(10, 5))

for i, name in enumerate(["图片1", "图片2"]):
    plt.subplot(1, 2, i + 1)
    show_binary(region_images[name], f"{name} 区域生长（Tg={FINAL_TG}）")

plt.tight_layout()
plt.savefig(
    save_dir / "区域生长分割结果.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

if tuning_dice:
    plt.figure(figsize=(8, 5))

    x_values = list(tuning_dice.keys())
    y_values = list(tuning_dice.values())

    plt.plot(x_values, y_values, marker="o", linewidth=2)
    plt.axvline(
        FINAL_TG,
        linestyle="--",
        label=f"选定阈值 Tg={FINAL_TG}"
    )
    plt.xticks(THRESHOLDS)
    plt.xlabel("生长阈值 Tg")
    plt.ylabel("Dice系数")
    plt.title("区域生长参数调优")
    plt.legend()
    plt.grid(alpha=0.3)

    for x, y in zip(x_values, y_values):
        plt.text(x, y + 0.003, f"{y:.4f}", ha="center")

    plt.tight_layout()
    plt.savefig(
        save_dir / "区域生长参数调优曲线.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()


# --------------------------------------------------
# 3.3 K-means聚类分割
# --------------------------------------------------

print("\n========== 3.3 K-means分割 ==========")

criteria = (
    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
    100,
    0.2
)


def kmeans_segmentation(image):
    samples = image.reshape((-1, 1)).astype(np.float32)

    cv2.setRNGSeed(42)

    compactness, labels, centers = cv2.kmeans(
        samples,
        K,
        None,
        criteria,
        10,
        cv2.KMEANS_PP_CENTERS
    )

    labels = labels.flatten()
    centers = centers.flatten()
    sorted_indices = np.argsort(centers)

    rank_labels = np.zeros_like(labels, dtype=np.uint8)

    for rank, original_index in enumerate(sorted_indices):
        rank_labels[labels == original_index] = rank

    rank_image = rank_labels.reshape(image.shape)
    cluster_image = (rank_image * 85).astype(np.uint8)

    mask = np.where(rank_image >= 2, 255, 0).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)

    pixel_counts = [
        int(np.sum(labels == index))
        for index in sorted_indices
    ]

    sorted_centers = centers[sorted_indices]

    return cluster_image, mask, sorted_centers, pixel_counts


kmeans_cluster_images = {}

for name, image in blur_images.items():
    start_time = time.perf_counter()

    cluster_image, result, centers, pixel_counts = (
        kmeans_segmentation(image)
    )

    run_time = time.perf_counter() - start_time

    kmeans_cluster_images[name] = cluster_image
    segmentation_results["K-means"][name] = result
    runtime_results["K-means"][name] = run_time

    print(f"\n{name} K-means聚类结果：")

    for i in range(K):
        print(
            f"第{i + 1}类 | "
            f"聚类中心={centers[i]:.2f} | "
            f"像素数量={pixel_counts[i]}"
        )

    print(f"最终目标像素数：{int(np.sum(result > 0))}")
    print(f"运行时间：{run_time:.6f}秒")

    save_image(
        save_dir / f"{name}_Kmeans_四类聚类.png",
        cluster_image
    )
    save_image(
        save_dir / f"{name}_Kmeans_最终结果.png",
        result
    )

plt.figure(figsize=(12, 8))

for i, name in enumerate(["图片1", "图片2"]):
    row = i * 3

    plt.subplot(2, 3, row + 1)
    plt.imshow(blur_images[name], cmap="gray")
    plt.title(f"{name} 高斯滤波")
    plt.axis("off")

    plt.subplot(2, 3, row + 2)
    plt.imshow(kmeans_cluster_images[name], cmap="gray", vmin=0, vmax=255)
    plt.title(f"{name} K均值聚类")
    plt.axis("off")

    plt.subplot(2, 3, row + 3)
    show_binary(
        segmentation_results["K-means"][name],
        f"{name} K均值分割结果"
    )

plt.tight_layout()
plt.savefig(
    save_dir / "Kmeans分割结果对照.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()


# --------------------------------------------------
# 3.4 改进标记控制分水岭
# --------------------------------------------------

print("\n========== 3.4 改进标记控制分水岭 ==========")


def improved_watershed(image):
    start_time = time.perf_counter()

    otsu_threshold, binary = cv2.threshold(
        image,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    opening = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        KERNEL,
        iterations=1
    )

    dist_transform = cv2.distanceTransform(
        opening,
        cv2.DIST_L2,
        5
    )

    max_distance = float(dist_transform.max())

    if max_distance <= 0:
        raise ValueError("无法提取分水岭前景")

    _, sure_fg = cv2.threshold(
        dist_transform,
        0.35 * max_distance,
        255,
        cv2.THRESH_BINARY
    )

    sure_fg = sure_fg.astype(np.uint8)

    num_labels, foreground_markers = cv2.connectedComponents(sure_fg)

    markers = np.ones(image.shape, dtype=np.int32)
    markers[opening == 255] = 0
    markers[foreground_markers > 0] = (
        foreground_markers[foreground_markers > 0] + 1
    )

    color_image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    markers = cv2.watershed(color_image, markers)

    result = np.where(markers > 1, 255, 0).astype(np.uint8)

    result = cv2.morphologyEx(
        result,
        cv2.MORPH_OPEN,
        KERNEL
    )

    boundary_image = color_image.copy()
    boundary_image[markers == -1] = [0, 0, 255]

    run_time = time.perf_counter() - start_time

    return (
        result,
        boundary_image,
        otsu_threshold,
        num_labels - 1,
        max_distance,
        run_time
    )


watershed_boundaries = {}

for name, image in blur_images.items():
    (
        result,
        boundary,
        otsu_threshold,
        foreground_count,
        max_distance,
        run_time
    ) = improved_watershed(image)

    segmentation_results["分水岭"][name] = result
    runtime_results["分水岭"][name] = run_time
    watershed_boundaries[name] = boundary

    print(f"\n{name}分水岭结果：")
    print(f"大津法阈值：{otsu_threshold:.2f}")
    print(f"前景标记区域数量：{foreground_count}")
    print(f"最大距离：{max_distance:.2f}")
    print(f"目标像素数：{int(np.sum(result > 0))}")
    print(f"运行时间：{run_time:.6f}秒")

    save_image(
        save_dir / f"{name}_分水岭_最终结果.png",
        result
    )
    save_image(
        save_dir / f"{name}_分水岭_边界.png",
        boundary
    )

plt.figure(figsize=(12, 8))

for i, name in enumerate(["图片1", "图片2"]):
    row = i * 3

    plt.subplot(2, 3, row + 1)
    plt.imshow(blur_images[name], cmap="gray")
    plt.title(f"{name} 高斯滤波")
    plt.axis("off")

    plt.subplot(2, 3, row + 2)
    plt.imshow(cv2.cvtColor(watershed_boundaries[name], cv2.COLOR_BGR2RGB))
    plt.title(f"{name} 分水岭边界")
    plt.axis("off")

    plt.subplot(2, 3, row + 3)
    show_binary(
        segmentation_results["分水岭"][name],
        f"{name} 分水岭分割结果"
    )

plt.tight_layout()
plt.savefig(
    save_dir / "分水岭分割结果对照.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

print("\n========== 步骤三：四种分割方法完成 ==========")


# ==================================================
# 步骤四：统一定量评价
# ==================================================

print("\n========== 步骤四：统一定量评价 ==========")

metric_names = ["Dice", "IoU", "Accuracy", "Precision", "Recall"]
all_evaluation_results = {}
average_results = {}

for method in methods:
    all_evaluation_results[method] = {}
    average_results[method] = {}

    print(f"\n========== {method}评价 ==========")

    for name in images:
        truth = truth_images[name]

        if truth is None:
            print(f"\n{name}：没有对应的Ground Truth，跳过定量评价。")
            continue

        pred = segmentation_results[method][name]
        metrics = calculate_metrics(pred, truth)
        run_time = runtime_results[method][name]

        all_evaluation_results[method][name] = metrics

        print(f"\n{name}：")
        print(f"TP：{metrics['TP']}")
        print(f"TN：{metrics['TN']}")
        print(f"FP：{metrics['FP']}")
        print(f"FN：{metrics['FN']}")
        print(f"Dice：{metrics['Dice']:.4f}")
        print(f"IoU：{metrics['IoU']:.4f}")
        print(f"Accuracy：{metrics['Accuracy']:.4f}")
        print(f"Precision：{metrics['Precision']:.4f}")
        print(f"Recall：{metrics['Recall']:.4f}")
        print(f"运行时间：{run_time:.6f}秒")

    valid_names = list(all_evaluation_results[method].keys())

    if valid_names:
        for metric in metric_names:
            values = [
                all_evaluation_results[method][name][metric]
                for name in valid_names
            ]
            average_results[method][metric] = float(np.mean(values))
    else:
        for metric in metric_names:
            average_results[method][metric] = np.nan

    average_results[method]["运行时间"] = float(np.mean([
        runtime_results[method][name] for name in images
    ]))


# ==================================================
# 四种方法评价结果汇总
# ==================================================

print("\n========== 四种方法评价结果汇总 ==========")
print("图片1和图片2均使用教师提供的同一张真值图进行定量评价。")
print("表中平均指标为两幅MRI图像对应指标的算术平均值。")

print(
    f"{'方法':<12}"
    f"{'Dice':<12}"
    f"{'IoU':<12}"
    f"{'Accuracy':<12}"
    f"{'Precision':<12}"
    f"{'Recall':<12}"
    f"{'平均时间(s)':<14}"
)

for method in methods:
    r = average_results[method]

    print(
        f"{method:<12}"
        f"{r['Dice']:<12.4f}"
        f"{r['IoU']:<12.4f}"
        f"{r['Accuracy']:<12.4f}"
        f"{r['Precision']:<12.4f}"
        f"{r['Recall']:<12.4f}"
        f"{r['运行时间']:<14.6f}"
    )


# ==================================================
# 保存评价结果CSV
# ==================================================

csv_path = save_dir / "四种算法评价结果.csv"

with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
    fieldnames = [
        "方法", "评价图像", "Dice", "IoU",
        "Accuracy", "Precision", "Recall", "运行时间(s)"
    ]

    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()

    for method in methods:
        for name, metrics in all_evaluation_results[method].items():
            writer.writerow({
                "方法": method,
                "评价图像": name,
                "Dice": metrics["Dice"],
                "IoU": metrics["IoU"],
                "Accuracy": metrics["Accuracy"],
                "Precision": metrics["Precision"],
                "Recall": metrics["Recall"],
                "运行时间(s)": runtime_results[method][name]
            })

        writer.writerow({
            "方法": method,
            "评价图像": "两幅图像平均",
            "Dice": average_results[method]["Dice"],
            "IoU": average_results[method]["IoU"],
            "Accuracy": average_results[method]["Accuracy"],
            "Precision": average_results[method]["Precision"],
            "Recall": average_results[method]["Recall"],
            "运行时间(s)": average_results[method]["运行时间"]
        })

print("\n评价结果CSV已保存：", csv_path)


# ==================================================
# 四种算法评价指标对比图
# ==================================================

if all_evaluation_results[methods[0]]:
    x = np.arange(len(metric_names))
    width = 0.18

    plt.figure(figsize=(12, 6))

    for i, method in enumerate(methods):
        values = [
            average_results[method][metric]
            for metric in metric_names
        ]

        offset = (i - 1.5) * width
        bars = plt.bar(x + offset, values, width, label=method_display_names[method])

        for bar, value in zip(bars, values):
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.003,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8
            )

    plt.xticks(x, ["Dice系数", "IoU", "准确率", "Precision", "Recall"])
    plt.ylim(0, 1.08)
    plt.ylabel("指标数值")
    plt.xlabel("评价指标")
    plt.title("两幅磁共振图像平均分割评价指标对比")
    plt.legend()
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(
        save_dir / "四种算法评价指标对比.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()


# ==================================================
# 四种算法运行时间对比图
# ==================================================

runtime_means = [
    average_results[method]["运行时间"]
    for method in methods
]

plt.figure(figsize=(9, 5))
bars = plt.bar([method_display_names[m] for m in methods], runtime_means)

for bar, value in zip(bars, runtime_means):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:.6f}秒",
        ha="center",
        va="bottom"
    )

plt.xlabel("分割方法")
plt.ylabel("平均运行时间（秒）")
plt.title("四种分割算法运行时间对比")
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig(
    save_dir / "四种算法运行时间对比.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()


# ==================================================
# 步骤五：可视化对比
# ==================================================

print("\n========== 步骤五：可视化对比 ==========")

column_titles = [
    "原始磁共振图像",
    "共用真值图",
    "Otsu分割",
    "区域生长",
    "K均值分割",
    "分水岭分割"
]

fig, axes = plt.subplots(2, 6, figsize=(18, 7))

for row, name in enumerate(["图片1", "图片2"]):
    display_images = [
        images[name],
        gt,
        segmentation_results["Otsu"][name],
        segmentation_results["区域生长"][name],
        segmentation_results["K-means"][name],
        segmentation_results["分水岭"][name]
    ]

    for col, display_image in enumerate(display_images):
        axes[row, col].imshow(
            display_image,
            cmap="gray",
            vmin=0,
            vmax=255
        )
        axes[row, col].axis("off")

        if row == 0:
            axes[row, col].set_title(column_titles[col], fontsize=11)


fig.text(0.015, 0.72, "第一幅MRI图像", rotation=90,
         ha="center", va="center", fontsize=11)
fig.text(0.015, 0.28, "第二幅MRI图像", rotation=90,
         ha="center", va="center", fontsize=11)
fig.suptitle("两幅磁共振图像及四种算法分割结果对照", fontsize=16)
plt.tight_layout(rect=[0.04, 0, 1, 0.94])
plt.savefig(
    save_dir / "两幅MRI图像及四种算法分割结果对照.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

metric_labels_cn = ["Dice系数", "IoU", "准确率", "Precision", "Recall"]
x = np.arange(len(metric_names))
width = 0.18

for name in ["图片1", "图片2"]:
    plt.figure(figsize=(11, 6))

    for i, method in enumerate(methods):
        values = [
            all_evaluation_results[method][name][metric]
            for metric in metric_names
        ]

        offset = (i - 1.5) * width
        bars = plt.bar(x + offset, values, width, label=method_display_names[method])

        for bar, value in zip(bars, values):
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.003,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8
            )

    plt.xticks(x, metric_labels_cn)
    plt.ylim(0, 1.08)
    plt.ylabel("指标数值")
    plt.xlabel("评价指标")
    plt.title(f"{name}四种分割算法评价指标对比")
    plt.legend(title="分割算法")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(
        save_dir / f"{name}_四种算法评价指标对比.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()

print("步骤五可视化结果已保存。")


# ==================================================
# 输出结束信息
# ==================================================

print("\n========== 步骤二至步骤五全部完成 ==========")
print("两幅教师MRI图像均已完成高斯滤波、四种算法分割、定量评价和可视化。")
print("图片1和图片2共用同一张教师真值图。")
print(f"区域生长最终采用阈值：Tg={FINAL_TG}")
print("所有结果保存目录：", save_dir)
