"""Общие функции: загрузка изображения, метрики, сохранение рисунков."""
import os
import time
from functools import wraps

import matplotlib
matplotlib.use("Agg")  # рисуем в файлы, окна не нужны
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

OUTPUT_DIR = "output"
MIN_SIZE = 500  # требование ТЗ: не менее 500x500


def load_image(path: str, size: int = 512) -> np.ndarray:
    """Загружает картинку, переводит в оттенки серого, приводит к size x size.
    Значения float64 в диапазоне [0, 1]. size >= 500 по ТЗ."""
    assert size >= MIN_SIZE, "Размер изображения должен быть не менее 500x500"
    img = Image.open(path).convert("L")
    if img.size != (size, size):
        img = img.resize((size, size), Image.LANCZOS)
    return np.asarray(img, dtype=np.float64) / 255.0


def psnr(ref: np.ndarray, img: np.ndarray) -> float:
    return float(peak_signal_noise_ratio(ref, np.clip(img, 0, 1), data_range=1.0))


def ssim(ref: np.ndarray, img: np.ndarray) -> float:
    return float(structural_similarity(ref, np.clip(img, 0, 1), data_range=1.0))


def timed(func):
    """Декоратор: возвращает (результат, время_в_секундах)."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        res = func(*args, **kwargs)
        return res, time.perf_counter() - t0
    return wrapper


def save_figure(images, titles, filename, cols=3, cmap="gray", figsize_per=4.0,
                suptitle=None):
    """Рисует сетку изображений и сохраняет в output/filename."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    n = len(images)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(figsize_per * cols, figsize_per * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, im, t in zip(axes, images, titles):
        ax.imshow(im, cmap=cmap, vmin=None, vmax=None)
        ax.set_title(t, fontsize=9)
        ax.axis("off")
    for ax in axes[n:]:
        ax.axis("off")
    if suptitle:
        fig.suptitle(suptitle, fontsize=12)
    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"  [рисунок] {path}")
    return path


def save_gray(images, titles, filename, cols=3, **kw):
    """То же, но с фиксированной шкалой [0, 1] для обычных изображений."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    n = len(images)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, im, t in zip(axes, images, titles):
        ax.imshow(np.clip(im, 0, 1), cmap="gray", vmin=0, vmax=1)
        ax.set_title(t, fontsize=9)
        ax.axis("off")
    for ax in axes[n:]:
        ax.axis("off")
    if kw.get("suptitle"):
        fig.suptitle(kw["suptitle"], fontsize=12)
    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"  [рисунок] {path}")
    return path
