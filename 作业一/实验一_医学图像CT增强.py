import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# 实验一所用图片与输出结果统一放在该目录下
BASE_DIR = r"D:\数字图像\作业一"
os.makedirs(BASE_DIR, exist_ok=True)
os.chdir(BASE_DIR)
#导入图像
image_path = os.path.join(BASE_DIR, "图片1.png")
img = cv2.imdecode(
    np.fromfile(image_path, dtype=np.uint8),
    cv2.IMREAD_GRAYSCALE
)
print("图像尺寸：", img.shape)
print("图像数据类型：", img.dtype)
plt.figure(figsize=(8, 8))
plt.imshow(img, cmap="gray", vmin=0, vmax=255)
plt.title("Original Medical Image")
plt.xlabel("X (pixel)")
plt.ylabel("Y (pixel)")
plt.show()
os.makedirs("results", exist_ok=True)
cv2.imwrite("results/original_gray.png", img)
# 添加高斯白噪声
img_float = img.astype(np.float64) / 255.0
# 设置高斯白噪声的均值为0、方差为0.01
mean = 0
var = 0.01
sigma = np.sqrt(var)
rng = np.random.default_rng(42)
noise = rng.normal(mean, sigma, img.shape)
noisy_img = img_float + noise
noisy_img = np.clip(noisy_img, 0, 1)
noisy_img_uint8 = (noisy_img * 255).astype(np.uint8)
# 显示实验结果
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.imshow(img, cmap="gray", vmin=0, vmax=255)
plt.title("Original Image")
plt.xlabel("X (pixel)")
plt.ylabel("Y (pixel)")
plt.subplot(1, 2, 2)
plt.imshow(noisy_img_uint8, cmap="gray", vmin=0, vmax=255)
plt.title("Gaussian Noise (mean=0, var=0.01)")
plt.xlabel("X (pixel)")
plt.ylabel("Y (pixel)")
plt.tight_layout()
plt.savefig("results/gaussian_noise_comparison.png", dpi=300)
plt.show()
cv2.imwrite("results/gaussian_noise.png", noisy_img_uint8)
print("高斯白噪声添加完成！")
# 第三步：均值滤波去噪
filtered_img = cv2.blur(noisy_img_uint8, (3, 3))
# 显示滤波前后的图像
plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1)
plt.imshow(img, cmap="gray", vmin=0, vmax=255)
plt.title("Original Image")
plt.xlabel("X (pixel)")
plt.ylabel("Y (pixel)")
plt.subplot(1, 3, 2)
plt.imshow(noisy_img_uint8, cmap="gray", vmin=0, vmax=255)
plt.title("Gaussian Noise")
plt.xlabel("X (pixel)")
plt.ylabel("Y (pixel)")
plt.subplot(1, 3, 3)
plt.imshow(filtered_img, cmap="gray", vmin=0, vmax=255)
plt.title("Mean Filtering (3x3)")
plt.xlabel("X (pixel)")
plt.ylabel("Y (pixel)")
plt.tight_layout()
plt.savefig("results/mean_filtering_comparison.png", dpi=300)
plt.show()
# 保存滤波后的图像
cv2.imwrite("results/mean_filtered.png", filtered_img)
print("均值滤波完成！")
# 第四步：普通直方图均衡化
equalized_img = cv2.equalizeHist(filtered_img)# 对均值滤波后的图像进行全局直方图均衡化
# 显示增强前后的图像
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.imshow(filtered_img, cmap="gray", vmin=0, vmax=255)
plt.title("Before Histogram Equalization")
plt.xlabel("X (pixel)")
plt.ylabel("Y (pixel)")
plt.subplot(1, 2, 2)
plt.imshow(equalized_img, cmap="gray", vmin=0, vmax=255)
plt.title("After Histogram Equalization")
plt.xlabel("X (pixel)")
plt.ylabel("Y (pixel)")
plt.tight_layout()
plt.savefig("results/histogram_equalization_comparison.png", dpi=300)
plt.show()
cv2.imwrite("results/histogram_equalized.png", equalized_img)
# 绘制增强前后的灰度直方图
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.hist(filtered_img.ravel(), bins=256, range=(0, 256))
plt.title("Histogram Before Equalization")
plt.xlabel("Pixel Intensity")
plt.ylabel("Frequency")
plt.subplot(1, 2, 2)
plt.hist(equalized_img.ravel(), bins=256, range=(0, 256))
plt.title("Histogram After Equalization")
plt.xlabel("Pixel Intensity")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("results/histogram_comparison.png", dpi=300)
plt.show()
print("普通直方图均衡化完成！")
# 第五步：CLAHE自适应直方图均衡化
clahe = cv2.createCLAHE(
    clipLimit=5.0,
    tileGridSize=(8, 8)
)
clahe_img = clahe.apply(filtered_img)# 对均值滤波后的图像进行局部对比度增强
# 显示三种图像的对比结果
plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1)
plt.imshow(filtered_img, cmap="gray", vmin=0, vmax=255)
plt.title("Mean Filtered Image")
plt.xlabel("X (pixel)")
plt.ylabel("Y (pixel)")
plt.subplot(1, 3, 2)
plt.imshow(equalized_img, cmap="gray", vmin=0, vmax=255)
plt.title("Histogram Equalization")
plt.xlabel("X (pixel)")
plt.ylabel("Y (pixel)")
plt.subplot(1, 3, 3)
plt.imshow(clahe_img, cmap="gray", vmin=0, vmax=255)
plt.title("CLAHE Enhancement")
plt.xlabel("X (pixel)")
plt.ylabel("Y (pixel)")
plt.tight_layout()
plt.savefig("results/clahe_comparison.png", dpi=300)
plt.show()
# 保存CLAHE增强后的图像
cv2.imwrite("results/clahe_enhanced.png", clahe_img)
# 绘制三种图像的灰度直方图
plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1)
plt.hist(filtered_img.ravel(), bins=256, range=(0, 256))
plt.title("Mean Filtered Histogram")
plt.xlabel("Pixel Intensity")
plt.ylabel("Frequency")
plt.subplot(1, 3, 2)
plt.hist(equalized_img.ravel(), bins=256, range=(0, 256))
plt.title("Histogram Equalization")
plt.xlabel("Pixel Intensity")
plt.ylabel("Frequency")
plt.subplot(1, 3, 3)
plt.hist(clahe_img.ravel(), bins=256, range=(0, 256))
plt.title("CLAHE Histogram")
plt.xlabel("Pixel Intensity")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("results/clahe_histogram_comparison.png", dpi=300)
plt.show()
print("CLAHE自适应直方图均衡化完成！")
# 第六步：计算信噪比 SNR
def calculate_snr(original, processed):# 计算处理后图像相对于原始图像的参考信噪比SNR
    original = original.astype(np.float64)
    processed = processed.astype(np.float64)
    signal_power = np.sum(original ** 2)
    noise_power = np.sum((original - processed) ** 2)
    if noise_power == 0:# 边界判断：当两图完全一致时误差能量为 0，信噪比理论为无穷大
        return float("inf")
    return 10 * np.log10(signal_power / noise_power)
snr_noisy = calculate_snr(img, noisy_img_uint8)
snr_filtered = calculate_snr(img, filtered_img)
snr_equalized = calculate_snr(img, equalized_img)
snr_clahe = calculate_snr(img, clahe_img)
#输出计算结果
print("\n========== SNR计算结果 ==========")
print(f"高斯噪声图像 SNR：      {snr_noisy:.4f} dB")
print(f"均值滤波图像 SNR：      {snr_filtered:.4f} dB")
print(f"直方图均衡化图像 SNR：  {snr_equalized:.4f} dB")
print(f"CLAHE增强图像 SNR：     {snr_clahe:.4f} dB")
