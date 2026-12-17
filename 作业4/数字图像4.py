
import os
import cv2
import numpy as np
from skimage.metrics import structural_similarity

# ==============================
# 路径设置
# ==============================

IMAGE_PATH = r"D:\数字图像\作业4\实验4图片1.png"
OUTPUT_DIR = r"D:\数字图像\作业4"
TEMPLATE_DIR = os.path.join(OUTPUT_DIR, "七段数字模板")

os.makedirs(OUTPUT_DIR, exist_ok=True)


def save_image(name, image):
    path = os.path.join(OUTPUT_DIR, name)
    ext = os.path.splitext(path)[1]
    success, buffer = cv2.imencode(ext, image)

    if not success:
        raise RuntimeError("图片保存失败：" + path)

    buffer.tofile(path)


def get_runs(indices):
    if len(indices) == 0:
        return []

    splits = np.where(np.diff(indices) > 1)[0] + 1
    groups = np.split(indices, splits)

    return [
        (int(group[0]), int(group[-1]))
        for group in groups
        if len(group) > 0
    ]


# ==================================================
# 第一步：图像预处理
# 灰度化、高斯去噪、HSV颜色空间转换
# ==================================================

def image_preprocessing(image):

    gray = cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
    )

    blurred = cv2.GaussianBlur(
        gray, (5, 5), 0
    )

    hsv = cv2.cvtColor(
        image, cv2.COLOR_BGR2HSV
    )

    # 提取浅绿色LCD屏幕区域
    lower_hsv = np.array([35, 3, 70])
    upper_hsv = np.array([105, 140, 245])

    hsv_mask = cv2.inRange(
        hsv, lower_hsv, upper_hsv
    )

    # 形态学操作去除噪声
    kernel_open = np.ones((3, 3), np.uint8)
    kernel_close = np.ones((9, 9), np.uint8)

    hsv_mask = cv2.morphologyEx(
        hsv_mask,
        cv2.MORPH_OPEN,
        kernel_open
    )

    hsv_mask = cv2.morphologyEx(
        hsv_mask,
        cv2.MORPH_CLOSE,
        kernel_close
    )

    save_image("步骤1_灰度图.png", gray)
    save_image("步骤1_HSV颜色提取.png", hsv_mask)

    return gray, blurred, hsv_mask


# ==================================================
# 第二步：灰度阈值分割、Canny边缘检测和轮廓提取
# ==================================================

def threshold_and_contour(image, gray, blurred, hsv_mask):

    height, width = gray.shape
    image_area = height * width

    # Otsu自动阈值分割
    _, gray_binary = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Canny边缘检测
    edges = cv2.Canny(
        blurred, 50, 150
    )

    # 提取所有轮廓
    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contour_image = image.copy()

    # 根据矩形面积过滤较小轮廓
    for contour in contours:

        x, y, w, h = cv2.boundingRect(contour)

        area = w * h

        if area > image_area * 0.002:

            cv2.rectangle(
                contour_image,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

    save_image("步骤2_灰度阈值分割.png", gray_binary)
    save_image("步骤2_Canny边缘检测.png", edges)
    save_image("步骤2_轮廓面积筛选.png", contour_image)

    # 根据HSV分割结果定位LCD屏幕
    screen_contours, _ = cv2.findContours(
        hsv_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    for contour in screen_contours:

        area = cv2.contourArea(contour)

        x, y, w, h = cv2.boundingRect(contour)

        ratio = w / max(h, 1)

        if (
            area > image_area * 0.003
            and w > width * 0.20
            and h > height * 0.08
            and ratio > 1.30
        ):

            candidates.append((area, contour))

    if not candidates:

        raise RuntimeError(
            "未检测到LCD屏幕，请检查HSV阈值。"
        )

    screen_contour = max(
        candidates,
        key=lambda item: item[0]
    )[1]

    return screen_contour


# ==================================================
# 第三步：LCD屏幕提取和透视校正
# 使用最小外接矩形获取四个顶点
# ==================================================

def order_points(points):

    points = np.asarray(
        points, dtype=np.float32
    )

    result = np.zeros((4, 2), dtype=np.float32)

    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1)

    result[0] = points[np.argmin(sums)]
    result[2] = points[np.argmax(sums)]
    result[1] = points[np.argmin(differences)]
    result[3] = points[np.argmax(differences)]

    return result


def perspective_transform(image, points):

    rect = order_points(points)

    tl, tr, br, bl = rect

    width = int(max(
        np.linalg.norm(br - bl),
        np.linalg.norm(tr - tl)
    ))

    height = int(max(
        np.linalg.norm(tr - br),
        np.linalg.norm(tl - bl)
    ))

    width = max(width, 2)
    height = max(height, 2)

    destination = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ], dtype=np.float32)

    matrix = cv2.getPerspectiveTransform(
        rect, destination
    )

    warped = cv2.warpPerspective(
        image,
        matrix,
        (width, height)
    )

    return warped


def screen_correction(image, screen_contour):

    # 获取LCD屏幕的最小外接矩形
    rectangle = cv2.minAreaRect(
        screen_contour
    )

    box = cv2.boxPoints(
        rectangle
    ).astype(np.float32)

    screen_image = image.copy()

    cv2.drawContours(
        screen_image,
        [box.astype(np.int32)],
        -1,
        (0, 255, 0),
        3
    )

    save_image(
        "步骤3_LCD屏幕定位.png",
        screen_image
    )

    # 透视变换
    warped = perspective_transform(
        image, box
    )

    save_image(
        "步骤3_透视校正.png",
        warped
    )

    # 去掉屏幕边框
    height, width = warped.shape[:2]

    x_margin = int(width * 0.04)
    y_margin = int(height * 0.08)

    display = warped[
        y_margin:height - y_margin,
        x_margin:width - x_margin
    ]

    if display.size == 0:
        raise RuntimeError("LCD数字区域提取失败。")

    save_image(
        "步骤3_LCD数字区域.png",
        display
    )

    return display, box


# ==================================================
# 第四步：数字分割和识别
# 七段区域像素计数与SSIM模板匹配
# ==================================================

DIGIT_SEGMENTS = {

    "0": set("abcdef"),
    "1": set("bc"),
    "2": set("abged"),
    "3": set("abgcd"),
    "4": set("fgbc"),
    "5": set("afgcd"),
    "6": set("afgecd"),
    "7": set("abc"),
    "8": set("abcdefg"),
    "9": set("abfgcd")
}


# 七段数字模板的多边形区域
SEGMENT_POLYGONS = {

    "a": np.array([
        [12, 4], [48, 4], [43, 15], [17, 15]
    ], np.int32),

    "b": np.array([
        [49, 5], [57, 14], [57, 44],
        [49, 49], [43, 43], [43, 18]
    ], np.int32),

    "c": np.array([
        [43, 57], [49, 51], [57, 56],
        [57, 86], [49, 95], [43, 83]
    ], np.int32),

    "d": np.array([
        [17, 85], [43, 85], [48, 96], [12, 96]
    ], np.int32),

    "e": np.array([
        [3, 56], [11, 51], [17, 57],
        [17, 83], [11, 95], [3, 86]
    ], np.int32),

    "f": np.array([
        [3, 14], [11, 5], [17, 18],
        [17, 43], [11, 49], [3, 44]
    ], np.int32),

    "g": np.array([
        [17, 44], [43, 44], [48, 50],
        [43, 56], [17, 56], [12, 50]
    ], np.int32)
}


# 七段区域像素统计范围
SEGMENT_REGIONS = {

    "a": (12, 4, 48, 20),
    "b": (42, 15, 58, 45),
    "c": (42, 55, 58, 85),
    "d": (12, 80, 48, 96),
    "e": (2, 55, 18, 85),
    "f": (2, 15, 18, 45),
    "g": (12, 42, 48, 58)
}


def create_templates():

    os.makedirs(
        TEMPLATE_DIR,
        exist_ok=True
    )

    templates = {}

    for digit, active_segments in DIGIT_SEGMENTS.items():

        template = np.zeros(
            (100, 60), dtype=np.uint8
        )

        for segment in active_segments:

            cv2.fillPoly(
                template,
                [SEGMENT_POLYGONS[segment]],
                255
            )

        template_path = os.path.join(
            TEMPLATE_DIR,
            digit + ".png"
        )

        success, buffer = cv2.imencode(
            ".png", template
        )

        if success:
            buffer.tofile(template_path)

        templates[digit] = template

    return templates


def normalize_digit(roi):

    height, width = roi.shape[:2]

    scale = min(
        56 / max(width, 1),
        94 / max(height, 1)
    )

    new_width = max(
        1, int(round(width * scale))
    )

    new_height = max(
        1, int(round(height * scale))
    )

    resized = cv2.resize(
        roi,
        (new_width, new_height),
        interpolation=cv2.INTER_NEAREST
    )

    canvas = np.zeros(
        (100, 60), dtype=np.uint8
    )

    x_offset = (60 - new_width) // 2
    y_offset = (100 - new_height) // 2

    canvas[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized

    return canvas


def classify_digit(roi, templates):

    normalized = normalize_digit(roi)

    # 统计七个区域内的白色像素比例
    densities = {}

    for name, (x1, y1, x2, y2) in SEGMENT_REGIONS.items():

        region = normalized[y1:y2, x1:x2]

        densities[name] = np.mean(
            region > 0
        )

    best_digit = None
    best_score = -1

    for digit, active_segments in DIGIT_SEGMENTS.items():

        # 七段区域像素计数匹配
        pixel_score = np.mean([

            densities[segment]
            if segment in active_segments
            else 1 - densities[segment]

            for segment in "abcdefg"
        ])

        # SSIM结构相似性匹配
        similarity = structural_similarity(
            normalized,
            templates[digit],
            data_range=255
        )

        similarity_score = (similarity + 1) / 2

        # 综合评分
        score = (
            0.75 * pixel_score
            + 0.25 * similarity_score
        )

        if score > best_score:

            best_score = score
            best_digit = digit

    return best_digit, best_score, normalized


def digit_segmentation_and_recognition(display):

    display_gray = cv2.cvtColor(
        display, cv2.COLOR_BGR2GRAY
    )

    display_blur = cv2.GaussianBlur(
        display_gray, (3, 3), 0
    )

    # 反向Otsu阈值分割，使深色数字变成白色
    _, binary = cv2.threshold(
        display_blur,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    save_image(
        "步骤4_数字二值化.png",
        binary
    )

    # 垂直投影进行数字分割
    column_counts = np.sum(
        binary > 0, axis=0
    )

    column_threshold = max(
        2, int(binary.shape[0] * 0.025)
    )

    active_columns = np.where(
        column_counts > column_threshold
    )[0]

    runs = get_runs(active_columns)

    components = []

    # 水平投影确定每个字符的上下边界
    for x1, x2 in runs:

        roi = binary[:, x1:x2 + 1]

        row_counts = np.sum(
            roi > 0, axis=1
        )

        active_rows = np.where(
            row_counts > 1
        )[0]

        if len(active_rows) == 0:
            continue

        y1 = int(active_rows.min())
        y2 = int(active_rows.max())

        components.append({

            "x1": x1,
            "x2": x2,
            "y1": y1,
            "y2": y2,
            "height": y2 - y1 + 1,
            "width": x2 - x1 + 1
        })

    if not components:
        raise RuntimeError("没有检测到数字区域。")

    max_height = max(
        c["height"] for c in components
    )

    # 过滤小数点和较小的单位字符
    digit_components = [

        c for c in components

        if c["height"] >= 0.55 * max_height

        and c["width"] >= 0.08 * max_height
    ]

    small_components = [

        c for c in components

        if c not in digit_components
    ]

    digit_components.sort(
        key=lambda c: c["x1"]
    )

    if not digit_components:
        raise RuntimeError("数字分割失败。")

    templates = create_templates()

    recognized = []

    recognition_image = cv2.cvtColor(
        binary, cv2.COLOR_GRAY2BGR
    )

    # 逐个数字进行识别
    for index, component in enumerate(digit_components):

        x1 = component["x1"]
        x2 = component["x2"]
        y1 = component["y1"]
        y2 = component["y2"]

        digit_roi = binary[
            y1:y2 + 1,
            x1:x2 + 1
        ]

        digit, score, normalized = classify_digit(
            digit_roi,
            templates
        )

        recognized.append({

            "x1": x1,
            "x2": x2,
            "digit": digit,
            "score": score
        })

        save_image(
            f"数字分割_{index + 1}.png",
            digit_roi
        )

        save_image(
            f"数字模板匹配输入_{index + 1}.png",
            normalized
        )

        cv2.rectangle(
            recognition_image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        print(
            f"第{index + 1}个数字：{digit}，"
            f"匹配分数：{score:.4f}"
        )

    # 根据小数点的位置组合识别结果
    result = ""

    median_width = np.median([
        c["width"] for c in digit_components
    ])

    for index, item in enumerate(recognized):

        result += item["digit"]

        if index < len(recognized) - 1:

            next_x1 = recognized[index + 1]["x1"]

            dots = [

                c for c in small_components

                if c["x1"] > item["x2"]

                and c["x2"] < next_x1

                and c["height"] <= 0.30 * max_height

                and c["width"] <= 0.40 * median_width

                and (c["y1"] + c["y2"]) / 2
                > 0.68 * binary.shape[0]
            ]

            if dots:
                result += "."

    save_image(
        "步骤4_数字分割框选.png",
        recognition_image
    )

    return result


# ==================================================
# 主程序
# ==================================================

def main():

    # 读取PNG图片
    if not os.path.exists(IMAGE_PATH):

        raise FileNotFoundError(
            "找不到图片，请检查路径：" + IMAGE_PATH
        )

    image_data = np.fromfile(
        IMAGE_PATH, dtype=np.uint8
    )

    image = cv2.imdecode(
        image_data, cv2.IMREAD_COLOR
    )

    if image is None:
        raise RuntimeError("图片读取失败。")

    print("========== LED数字识别 ==========")

    print(
        "图片尺寸：",
        image.shape[1],
        "×",
        image.shape[0]
    )

    # 第一步：图像预处理
    gray, blurred, hsv_mask = image_preprocessing(
        image
    )

    # 第二步：阈值分割和轮廓检测
    screen_contour = threshold_and_contour(
        image,
        gray,
        blurred,
        hsv_mask
    )

    # 第三步：屏幕提取和透视校正
    display, box = screen_correction(
        image,
        screen_contour
    )

    # 第四步：数字分割和识别
    result = digit_segmentation_and_recognition(
        display
    )

    # 保存最终识别结果
    result_image = image.copy()

    cv2.drawContours(
        result_image,
        [box.astype(np.int32)],
        -1,
        (0, 255, 0),
        3
    )

    cv2.putText(
        result_image,
        "Recognized: " + result,
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    save_image(
        "最终识别结果.png",
        result_image
    )

    with open(
        os.path.join(OUTPUT_DIR, "识别结果.txt"),
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "LED数字识别结果：" + result
        )

    print("\n========== 识别完成 ==========")

    print("最终识别结果：", result)



if __name__ == "__main__":
    main()
