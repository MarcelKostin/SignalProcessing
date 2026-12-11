"""Задание 5. Восстановление / снижение шумов с помощью гистограмм.

Методы:
  - линейное растяжение гистограммы (contrast stretching, 1–99 перцентили);
  - эквализация гистограммы (реализована вручную через CDF);
  - адаптивная эквализация CLAHE (skimage);
  - гамма-коррекция;
  - спецификация гистограммы: приведение гистограммы зашумлённого изображения
    к гистограмме эталона (исходной картинки);
  - «чистка» гистограммы: пороговая бинаризация по Оцу (подходит для
    контрастных изображений вроде нашего силуэта).
Важно: гистограммные методы меняют только яркости пикселей и не используют
пространственную связь, поэтому шум они подавляют ограниченно.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
from skimage import exposure
from skimage.filters import threshold_multiotsu

from utils import OUTPUT_DIR, psnr, ssim


def stretch(img, p_low=1, p_high=99):
    lo, hi = np.percentile(img, [p_low, p_high])
    return np.clip((img - lo) / (hi - lo + 1e-12), 0, 1)


def equalize(img, bins=256):
    """Ручная эквализация гистограммы через кумулятивную функцию."""
    q = np.clip((img * (bins - 1)).round().astype(int), 0, bins - 1)
    hist = np.bincount(q.ravel(), minlength=bins)
    cdf = hist.cumsum().astype(np.float64)
    cdf_min = cdf[cdf > 0][0]
    lut = (cdf - cdf_min) / (cdf[-1] - cdf_min + 1e-12)
    return lut[q]


def clahe(img):
    return exposure.equalize_adapthist(np.clip(img, 0, 1), clip_limit=0.02)


def gamma_corr(img, gamma=0.8):
    return np.clip(img, 0, 1) ** gamma


def match_hist(img, reference):
    return exposure.match_histograms(img, reference)


def otsu_binarize(img, classes=3):
    """Мульти-Оцу: делит гистограмму на 3 класса (чёрный / серый фон / белый)
    и заменяет каждый пиксель средним значением своего класса."""
    th = threshold_multiotsu(img, classes=classes)
    labels = np.digitize(img, bins=th)
    out = np.zeros_like(img)
    for c in range(classes):
        m = labels == c
        if m.any():
            out[m] = img[m].mean()
    return out


def methods(noisy, ref):
    return {
        "Зашумлённое": noisy,
        "Растяжение": stretch(noisy),
        "Эквализация": equalize(noisy),
        "CLAHE": clahe(noisy),
        "Гамма 0.8": gamma_corr(noisy),
        "Спецификация гист.": match_hist(noisy, ref),
        "Мульти-Оцу (3 класса)": otsu_binarize(noisy),
    }


def run(img: np.ndarray, noisy: dict) -> dict:
    print("\n=== ЗАДАНИЕ 5. Коррекция гистограмм ===")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    results = {}
    for key in ("gaussian", "mixed"):
        res = methods(noisy[key], img)
        names = list(res)
        fig, axes = plt.subplots(2, len(names), figsize=(3.2 * len(names), 6.6))
        for j, name in enumerate(names):
            im = res[name]
            axes[0, j].imshow(np.clip(im, 0, 1), cmap="gray", vmin=0, vmax=1)
            axes[0, j].set_title(f"{name}\nPSNR={psnr(img, im):.1f} дБ", fontsize=8)
            axes[0, j].axis("off")
            axes[1, j].hist(np.clip(im, 0, 1).ravel(), bins=128, color="k")
            axes[1, j].set_yscale("log")
            axes[1, j].set_title("гистограмма", fontsize=8)
            print(f"  [{key}] {name:20s} PSNR={psnr(img, im):6.2f} дБ  SSIM={ssim(img, im):.3f}")
            results[f"hist_{key}_{name}"] = (psnr(img, im), ssim(img, im))
        fig.tight_layout()
        path = os.path.join(OUTPUT_DIR, f"12_histogram_{key}.png")
        fig.savefig(path, dpi=110)
        plt.close(fig)
        print(f"  [рисунок] {path}")

    # гистограммы исходного и зашумлённого
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].hist(img.ravel(), bins=128, color="k"); ax[0].set_yscale("log"); ax[0].set_title("Гистограмма исходного")
    ax[1].hist(noisy["gaussian"].ravel(), bins=128, color="k"); ax[1].set_yscale("log")
    ax[1].set_title("Гистограмма с гауссовым шумом")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "13_histograms_orig_vs_noisy.png"), dpi=110)
    plt.close(fig)
    return results
