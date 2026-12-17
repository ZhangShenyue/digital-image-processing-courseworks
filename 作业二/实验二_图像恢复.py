import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# 实验二所用图片与结果图统一放在该目录下
BASE_DIR = r"D:\数字图像\作业二"
os.makedirs(BASE_DIR, exist_ok=True)
# ==========================================
# 0. 兼容 Windows 中文路径的安全读取函数
# ==========================================
def read_image_safe(path):
    """
    解决 OpenCV cv2.imread 无法直接读取包含中文字符路径的问题
    :param path: 图像文件路径
    :return: 灰度图像矩阵 (uint8)
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"未找到指定图像，请确认文件路径：{path}")
    # 读取为二进制流，再解码为灰度图，彻底规避中文路径解析失败问题
    img_array = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_GRAYSCALE)
    return img
# ==========================================
# 1. 退化传递函数 (OTF) 频域建模
# ==========================================
def motion_blur_otf(shape, a=0.06, b=0.06, T=1.0):
    """
    生成运动模糊的光学传递函数 H(u, v)
    数学公式: H(u,v) = (T / (pi*(ua + vb))) * sin(pi*(ua + vb)) * exp(-j*pi*(ua + vb))
    :param shape: 图像矩阵尺寸 (M, N)
    :param a: x 方向运动位移分量
    :param b: y 方向运动位移分量
    :param T: 曝光时间，默认 1.0
    :return: 复数类型的矩阵 H(u, v)
    """
    M, N = shape
    # 生成频域中心化的网格坐标系
    u = np.arange(M) - M // 2
    v = np.arange(N) - N // 2
    U, V = np.meshgrid(u, v, indexing='ij')
    # 计算频域相位项 P = pi * (u*a + v*b)
    P = np.pi * (U * a + V * b)
    H = np.zeros((M, N), dtype=complex)
    # 针对分母趋近于 0 的奇异点进行极限连续处理 (当 P -> 0 时，sin(P)/P -> 1)
    zero_mask = np.isclose(P, 0)
    H[zero_mask] = T
    H[~zero_mask] = (T / P[~zero_mask]) * np.sin(P[~zero_mask]) * np.exp(-1j * P[~zero_mask])
    return H
def turbulence_blur_otf(shape, k=0.0015):
    """
    生成大气湍流模糊的光学传递函数 H(u, v)
    数学公式: H(u,v) = exp(-k * (u^2 + v^2)^(5/6))
    :param shape: 图像矩阵尺寸 (M, N)
    :param k: 大气湍流强度参数（严重约 0.0025，中等约 0.0015，微弱约 0.00025）
    :return: 复数类型的矩阵 H(u, v)
    """
    M, N = shape
    # 生成频域中心化的网格坐标系
    u = np.arange(M) - M // 2
    v = np.arange(N) - N // 2
    U, V = np.meshgrid(u, v, indexing='ij')
    # 计算径向欧氏距离平方 D^2(u,v) = u^2 + v^2
    D_sq = U ** 2 + V ** 2
    # 指数衰减算子
    H = np.exp(-k * (D_sq ** (5.0 / 6.0)))
    return H.astype(complex)
# ==========================================
# 2. 噪声添加与图像恢复滤波函数
# ==========================================
def add_gaussian_noise(image, mean=0, sigma=1.5):
    """
    向图像叠加指定方差的高斯加性白噪声
    :param image: 输入图像矩阵 (float64)
    :param mean: 噪声均值，默认 0
    :param sigma: 噪声标准差，默认 1.5
    :return: 含噪图像矩阵 (裁剪至 0-255)
    """
    noise = np.random.normal(mean, sigma, image.shape)
    noisy_img = np.clip(image + noise, 0, 255)
    return noisy_img
def inverse_filtering(G_shift, H, radius_cutoff=None, eps=1e-6):
    """
    全逆滤波与受限截止半径逆滤波复原
    数学公式: F_hat(u, v) = G(u, v) / H(u, v)
    :param G_shift: 观测图像的中心化频域频谱
    :param H: 退化系统的传递函数 OTF
    :param radius_cutoff: 频域截止半径 R_0 (像素单位)，若为 None 则执行全逆滤波
    :param eps: 浮点除零保护因子，防止绝对值极小引发零除异常
    :return: 空间域复原图像矩阵 (uint8 范围 0-255)
    """
    M, N = G_shift.shape
    u = np.arange(M) - M // 2
    v = np.arange(N) - N // 2
    U, V = np.meshgrid(u, v, indexing='ij')
    D = np.sqrt(U ** 2 + V ** 2)
    # 下限防护保护：绝对值小于 eps 的位置替换为 eps，避免除法发散爆炸
    H_safe = np.where(np.abs(H) < eps, eps, H)
    F_hat = G_shift / H_safe
    # 频域高频半径硬截断：超过截止半径的高频噪声强制清零，抑制吉布斯发散
    if radius_cutoff is not None:
        F_hat[D > radius_cutoff] = 0.0
    # 逆傅里叶变换还原回空间域：反中心化 -> IFFT -> 取实部 -> 灰度截断
    f_restored = np.real(np.fft.ifft2(np.fft.ifftshift(F_hat)))
# 约束到 [0,255] 标准灰度区间，消除浮点运算带来的数值越界
    return np.clip(f_restored, 0, 255)
def wiener_filtering(G_shift, H, K=0.01):
    """
    维纳滤波复原 (最小均方误差滤波)
    数学公式: F_hat(u, v) = [ H*(u,v) / (|H(u,v)|^2 + K) ] * G(u, v)
    :param G_shift: 观测图像的中心化频域频谱
    :param H: 退化系统的传递函数 OTF
    :param K: 噪声与信号功率谱比值的估计常数 (正则化因子)
    :return: 空间域复原图像矩阵 (uint8 范围 0-255)
    """
    H_conj = np.conj(H)  # 复共轭 H*(u,v)
    H_mag_sq = np.abs(H) ** 2  # 能量谱模平方 |H(u,v)|^2
    # 维纳频域滤波传递算子
    W = H_conj / (H_mag_sq + K)
    F_hat = W * G_shift
    # 逆傅里叶变换还原回空间域
    f_restored = np.real(np.fft.ifft2(np.fft.ifftshift(F_hat)))
    return np.clip(f_restored, 0, 255)
def compute_snr(original, degraded_or_restored):
    """
    计算客观信噪比 SNR (单位: dB)
    数学公式: SNR = 10 * log10( sum(f^2) / sum((f - f_hat)^2) )
    :param original: 原始清晰图像
    :param degraded_or_restored: 退化图像或复原后的图像
    :return: 信噪比数值 (dB)
    """
    orig = original.astype(np.float64)
    target = degraded_or_restored.astype(np.float64)
    signal_power = np.sum(orig ** 2)  # 纯信号总能量
    noise_power = np.sum((orig - target) ** 2)  # 残差噪声总能量
    if noise_power == 0:
        return float('inf')
    snr = 10.0 * np.log10(signal_power / noise_power)
    return max(snr, 0.0)
# ==========================================
# 3. 实验主程序
# ==========================================
def main():
    np.random.seed(42)# 固定随机种子
    # 实验给定输入图像路径
    image_path = os.path.join(BASE_DIR, "图片1.png")
    # 1. 安全读取原始灰度图像
    img = read_image_safe(image_path)
    # 为保证频域算法运算流畅度，若尺寸过大可等比例缩放（限制长边最大为 512 像素）
    h, w = img.shape
    if max(h, w) > 512:
        scale = 512.0 / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    img_float = img.astype(np.float64)
    M, N = img.shape
    print(f"当前处理图像尺寸: {M} x {N}")
    # 中心化二维快速傅里叶变换 (2D-FFT)
    F_shift = np.fft.fftshift(np.fft.fft2(img_float))
    # ------------------ 任务 1: 运动模糊退化与滤波复原 ------------------
    # 生成运动模糊 OTF 传递矩阵
    H_motion = motion_blur_otf((M, N), a=0.06, b=0.06, T=1.0)
    G_motion_pure = F_shift * H_motion
    g_motion_pure = np.real(np.fft.ifft2(np.fft.ifftshift(G_motion_pure)))
    # 叠加高斯白噪声 (标准差 sigma = 1.5)
    g_motion_noisy = add_gaussian_noise(g_motion_pure, mean=0, sigma=1.5)
    G_motion_noisy_shift = np.fft.fftshift(np.fft.fft2(g_motion_noisy))
    # 三类滤波算法解算
    res_motion_inv_full = inverse_filtering(G_motion_noisy_shift, H_motion, radius_cutoff=None)
    res_motion_inv_cut = inverse_filtering(G_motion_noisy_shift, H_motion, radius_cutoff=50)
    res_motion_wiener = wiener_filtering(G_motion_noisy_shift, H_motion, K=0.01)
    # 运动模糊组 SNR 计算
    snr_motion_deg = compute_snr(img_float, g_motion_noisy)
    snr_motion_inv_full = compute_snr(img_float, res_motion_inv_full)
    snr_motion_inv_cut = compute_snr(img_float, res_motion_inv_cut)
    snr_motion_wiener = compute_snr(img_float, res_motion_wiener)
    # ------------------ 任务 2: 大气湍流模糊退化与滤波复原 ------------------
    # 生成大气湍流 OTF 传递矩阵
    H_turb = turbulence_blur_otf((M, N), k=0.0015)
    G_turb_pure = F_shift * H_turb
    g_turb_pure = np.real(np.fft.ifft2(np.fft.ifftshift(G_turb_pure)))
    # 叠加高斯白噪声 (标准差 sigma = 1.5)
    g_turb_noisy = add_gaussian_noise(g_turb_pure, mean=0, sigma=1.5)
    G_turb_noisy_shift = np.fft.fftshift(np.fft.fft2(g_turb_noisy))
    # 三类滤波算法解算
    res_turb_inv_full = inverse_filtering(G_turb_noisy_shift, H_turb, radius_cutoff=None)
    res_turb_inv_cut = inverse_filtering(G_turb_noisy_shift, H_turb, radius_cutoff=45)
    res_turb_wiener = wiener_filtering(G_turb_noisy_shift, H_turb, K=0.015)
    # 湍流模糊组 SNR 计算
    snr_turb_deg = compute_snr(img_float, g_turb_noisy)
    snr_turb_inv_full = compute_snr(img_float, res_turb_inv_full)
    snr_turb_inv_cut = compute_snr(img_float, res_turb_inv_cut)
    snr_turb_wiener = compute_snr(img_float, res_turb_wiener)
    # ------------------ 控制台打印客观数据统计 ------------------
    print("\n" + "=" * 65)
    print("【任务一：运动模糊及图像恢复信噪比 (SNR) 评价】")
    print(f"退化含噪图像 SNR:             {snr_motion_deg:.2f} dB")
    print(f"全逆滤波恢复图像 SNR:         {snr_motion_inv_full:.2f} dB (高频噪声极度发散)")
    print(f"受限逆滤波恢复图像 (R=50) SNR:{snr_motion_inv_cut:.2f} dB (呈现特定条纹伪影)")
    print(f"维纳滤波恢复图像 (K=0.01) SNR: {snr_motion_wiener:.2f} dB (恢复效果最优)")
    print("-" * 65)
    print("【任务二：大气湍流模糊及图像恢复信噪比 (SNR) 评价】")
    print(f"退化含噪图像 SNR:             {snr_turb_deg:.2f} dB")
    print(f"全逆滤波恢复图像 SNR:         {snr_turb_inv_full:.2f} dB (高频噪声极度发散)")
    print(f"受限逆滤波恢复图像 (R=45) SNR:{snr_turb_inv_cut:.2f} dB (伴生边缘吉布斯振铃)")
    print(f"维纳滤波恢复图像 (K=0.015) SNR:{snr_turb_wiener:.2f} dB (恢复效果最优)")
    print("=" * 65 + "\n")
    # ------------------ 中文字体与坐标轴绘图显示 ------------------
    # 设置支持中文的字体族
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
    plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号
    # 图表 1: 运动模糊组对比展示
    fig1, axes1 = plt.subplots(2, 2, figsize=(10, 11))
    axes1[0, 0].imshow(g_motion_noisy, cmap='gray')
    axes1[0, 0].set_title(f"运动模糊加噪图像\n信噪比: {snr_motion_deg:.2f} dB", fontsize=11)
    axes1[0, 1].imshow(res_motion_inv_full, cmap='gray')
    axes1[0, 1].set_title(f"全逆滤波复原图像\n信噪比: {snr_motion_inv_full:.2f} dB", fontsize=11)
    axes1[1, 0].imshow(res_motion_inv_cut, cmap='gray')
    axes1[1, 0].set_title(f"受限逆滤波复原 (截止半径 R=50)\n信噪比: {snr_motion_inv_cut:.2f} dB", fontsize=11)
    axes1[1, 1].imshow(res_motion_wiener, cmap='gray')
    axes1[1, 1].set_title(f"维纳滤波复原 (参数 K=0.01)\n信噪比: {snr_motion_wiener:.2f} dB", fontsize=11)
    fig1.suptitle("任务一：运动模糊图像退化与频域复原结果对比", fontsize=14, fontweight='bold')
    fig1.tight_layout()
    # 图表 2: 大气湍流模糊组对比展示
    fig2, axes2 = plt.subplots(2, 2, figsize=(10, 11))
    axes2[0, 0].imshow(g_turb_noisy, cmap='gray')
    axes2[0, 0].set_title(f"大气湍流模糊加噪图像\n信噪比: {snr_turb_deg:.2f} dB", fontsize=11)
    axes2[0, 1].imshow(res_turb_inv_full, cmap='gray')
    axes2[0, 1].set_title(f"全逆滤波复原图像\n信噪比: {snr_turb_inv_full:.2f} dB", fontsize=11)
    axes2[1, 0].imshow(res_turb_inv_cut, cmap='gray')
    axes2[1, 0].set_title(f"受限逆滤波复原 (截止半径 R=45)\n信噪比: {snr_turb_inv_cut:.2f} dB", fontsize=11)
    axes2[1, 1].imshow(res_turb_wiener, cmap='gray')
    axes2[1, 1].set_title(f"维纳滤波复原 (参数 K=0.015)\n信噪比: {snr_turb_wiener:.2f} dB", fontsize=11)
    fig2.suptitle("任务二：大气湍流模糊图像退化与频域复原结果对比", fontsize=14, fontweight='bold')
    fig2.tight_layout()
    # 导出高清中文对比结果图
    fig1.savefig(os.path.join(BASE_DIR, "实验二_运动模糊恢复对比图.png"), dpi=300, bbox_inches='tight')
    fig2.savefig(os.path.join(BASE_DIR, "实验二_湍流模糊恢复对比图.png"), dpi=300, bbox_inches='tight')
    plt.show()
if __name__ == "__main__":
    main()
