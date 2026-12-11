"""Задание 6. Восстановление зашумлённого изображения фильтрами.

Фильтры:
  - усредняющий (box), гауссов, медианный (хорош для «соли и перца»),
  - фильтр Винера (scipy.signal.wiener),
  - билатеральный, нелокальных средних (NLM),
  - частотный низкочастотный фильтр Баттерворта (через БПФ),
  - вейвлет-шумоподавление (мягкий порог, BayesShrink).
"""
import os

import numpy as np
from scipy import ndimage, signal
from skimage.restoration import (denoise_bilateral, denoise_nl_means,
                                 denoise_wavelet, estimate_sigma)

from utils import OUTPUT_DIR, psnr, ssim, save_gray


def box_filter(x, size=3):
    return ndimage.uniform_filter(x, size=size)


def gauss_filter(x, sigma=1.2):
    return ndimage.gaussian_filter(x, sigma=sigma)


def median_filter(x, size=3):
    return ndimage.median_filter(x, size=size)


def wiener_filter(x, size=5):
    with np.errstate(divide="ignore", invalid="ignore"):
        out = signal.wiener(x, mysize=size)
    return np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0)


def bilateral_filter(x):
    return denoise_bilateral(x, sigma_color=0.1, sigma_spatial=3)


def nlm_filter(x):
    sigma = float(np.mean(estimate_sigma(x)))
    return denoise_nl_means(x, h=0.8 * sigma, sigma=sigma, patch_size=5,
                            patch_distance=6, fast_mode=True)


def butterworth_lowpass(x, cutoff=0.12, order=2):
    """Частотный фильтр: БПФ -> умножение на H(u,v) -> ОБПФ."""
    n, m = x.shape
    u = np.fft.fftfreq(n).reshape(-1, 1)
    v = np.fft.fftfreq(m).reshape(1, -1)
    d = np.sqrt(u ** 2 + v ** 2)
    H = 1.0 / (1.0 + (d / cutoff) ** (2 * order))
    return np.fft.ifft2(np.fft.fft2(x) * H).real


def wavelet_denoise(x):
    return denoise_wavelet(x, wavelet="db4", mode="soft", method="BayesShrink",
                           rescale_sigma=True)


FILTERS = {
    "Среднее 3x3": box_filter,
    "Гаусс σ=1.2": gauss_filter,
    "Медиана 3x3": median_filter,
    "Винер 5x5": wiener_filter,
    "Билатеральный": bilateral_filter,
    "NLM": nlm_filter,
    "Баттерворт (БПФ)": butterworth_lowpass,
    "Вейвлет-порог": wavelet_denoise,
}


def run(img: np.ndarray, noisy: dict) -> dict:
    print("\n=== ЗАДАНИЕ 6. Фильтрация ===")
    results = {}
    names = {"gaussian": "гауссов шум", "salt_pepper": "соль и перец", "mixed": "смешанный шум"}
    for key, label in names.items():
        nz = noisy[key]
        imgs, titles = [nz], [f"{label}\nPSNR={psnr(img, nz):.1f} дБ, SSIM={ssim(img, nz):.2f}"]
        print(f"  --- {label}: до фильтрации PSNR={psnr(img, nz):.2f} дБ ---")
        for fname, fn in FILTERS.items():
            out = np.clip(fn(nz), 0, 1)
            p, s = psnr(img, out), ssim(img, out)
            print(f"  {fname:18s} PSNR={p:6.2f} дБ  SSIM={s:.3f}")
            results[(key, fname)] = (p, s)
            imgs.append(out)
            titles.append(f"{fname}\nPSNR={p:.1f} дБ, SSIM={s:.2f}")
        save_gray(imgs, titles, f"14_filters_{key}.png", cols=3,
                  suptitle=f"Восстановление фильтрами: {label}")

    # итоговая таблица в CSV
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "filters_metrics.csv"), "w", encoding="utf-8") as f:
        f.write("noise;filter;PSNR_dB;SSIM\n")
        for (k, fn), (p, s) in results.items():
            f.write(f"{k};{fn};{p:.3f};{s:.4f}\n")
    return results
