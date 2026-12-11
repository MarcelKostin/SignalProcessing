"""Задание 2. Преобразование Фурье: обычное, дискретное, быстрое.

Все три преобразования выполняются над ИСХОДНЫМ изображением.

1) «Обычное» (по определению) – прямое вычисление двойной суммы
      F(u,v) = sum_x sum_y f(x,y) * exp(-2*pi*i*(u*x + v*y)/N)
   Сложность O(N^4), поэтому выполняется на уменьшенной копии 64x64
   (на 512x512 это ~7*10^10 операций).
2) «Дискретное» (ДПФ) – разделимая матричная форма F = W · f · W^T,
   где W[k,n] = exp(-2*pi*i*k*n/N). Сложность O(N^3), полный размер 512x512.
3) «Быстрое» (БПФ) – собственная реализация алгоритма Кули–Тьюки (radix-2,
   векторизованная по строкам), сложность O(N^2 log N), плюс сверка с numpy.
"""
import numpy as np
from PIL import Image

from utils import timed, save_gray, psnr


# ---------------------------------------------------------------- 1. обычное
@timed
def ft_direct(img: np.ndarray) -> np.ndarray:
    """Прямое вычисление по определению (двойная сумма для каждой частоты)."""
    n = img.shape[0]
    idx = np.arange(n)
    X, Y = np.meshgrid(idx, idx, indexing="ij")
    F = np.zeros((n, n), dtype=np.complex128)
    for u in range(n):
        for v in range(n):
            F[u, v] = np.sum(img * np.exp(-2j * np.pi * (u * X + v * Y) / n))
    return F


def ift_direct(F: np.ndarray) -> np.ndarray:
    n = F.shape[0]
    idx = np.arange(n)
    X, Y = np.meshgrid(idx, idx, indexing="ij")
    f = np.zeros((n, n), dtype=np.complex128)
    for x in range(n):
        for y in range(n):
            f[x, y] = np.sum(F * np.exp(2j * np.pi * (X * x + Y * y) / n))
    return (f / n ** 2).real


# --------------------------------------------------------------- 2. дискретное
def _dft_matrix(n: int, inverse: bool = False) -> np.ndarray:
    k = np.arange(n).reshape(-1, 1)
    m = np.arange(n).reshape(1, -1)
    sign = 1 if inverse else -1
    return np.exp(sign * 2j * np.pi * k * m / n)


@timed
def dft2(img: np.ndarray) -> np.ndarray:
    """Двумерное ДПФ в матричной форме: F = W f W^T."""
    W = _dft_matrix(img.shape[0])
    return W @ img @ W.T


def idft2(F: np.ndarray) -> np.ndarray:
    n = F.shape[0]
    Wi = _dft_matrix(n, inverse=True)
    return (Wi @ F @ Wi.T).real / n ** 2


# ------------------------------------------------------------------ 3. быстрое
def _fft_axis0(a: np.ndarray, inverse: bool = False) -> np.ndarray:
    """БПФ Кули–Тьюки (рекурсивный radix-2) вдоль оси 0; длина — степень двойки."""
    n = a.shape[0]
    if n == 1:
        return a.astype(np.complex128)
    even = _fft_axis0(a[0::2], inverse)
    odd = _fft_axis0(a[1::2], inverse)
    sign = 1 if inverse else -1
    tw = np.exp(sign * 2j * np.pi * np.arange(n // 2) / n).reshape(-1, *([1] * (a.ndim - 1)))
    return np.concatenate([even + tw * odd, even - tw * odd], axis=0)


@timed
def fft2_own(img: np.ndarray) -> np.ndarray:
    """Собственное 2D БПФ: сначала по столбцам, затем по строкам."""
    assert img.shape[0] & (img.shape[0] - 1) == 0, "Размер должен быть степенью 2"
    return _fft_axis0(_fft_axis0(img).T).T


def ifft2_own(F: np.ndarray) -> np.ndarray:
    n = F.shape[0]
    return (_fft_axis0(_fft_axis0(F, True).T, True).T).real / n ** 2


# ---------------------------------------------------------------- вспомогательное
def spectrum_view(F: np.ndarray) -> np.ndarray:
    """Лог-амплитудный спектр с центром в середине, нормированный в [0, 1]."""
    s = np.log1p(np.abs(np.fft.fftshift(F)))
    return s / s.max()


def lowpass_reconstruct(F: np.ndarray, keep: float, inverse) -> np.ndarray:
    """Оставляет долю `keep` самых больших по модулю коэффициентов и делает
    обратное преобразование — показывает, как «сжимается» картинка."""
    thr = np.quantile(np.abs(F), 1 - keep)
    return inverse(np.where(np.abs(F) >= thr, F, 0))


def run(img: np.ndarray) -> dict:
    print("\n=== ЗАДАНИЕ 2. Преобразование Фурье ===")
    n = img.shape[0]
    results = {}

    # --- 1. Обычное (на уменьшенной копии) ---
    small_n = 64
    small = np.asarray(Image.fromarray((img * 255).astype(np.uint8)).resize(
        (small_n, small_n), Image.LANCZOS), dtype=np.float64) / 255.0
    F_dir, t_dir = ft_direct(small)
    rec_dir = ift_direct(F_dir)
    err = np.max(np.abs(F_dir - np.fft.fft2(small)))
    print(f"  Обычное (по определению, {small_n}x{small_n}): {t_dir:.2f} c, "
          f"макс. отклонение от numpy = {err:.2e}")
    save_gray(
        [small, spectrum_view(F_dir), rec_dir, lowpass_reconstruct(F_dir, 0.05, ift_direct)],
        [f"Исходное (уменьшено до {small_n}x{small_n})", "Спектр (log |F|)",
         "Обратное преобразование", "Реконструкция по 5% коэфф."],
        "02_fourier_direct.png", cols=4, suptitle=f"Обычное преобразование Фурье ({t_dir:.2f} с)")

    # --- 2. Дискретное (ДПФ, матричное) ---
    F_dft, t_dft = dft2(img)
    rec_dft = idft2(F_dft)
    err = np.max(np.abs(F_dft - np.fft.fft2(img)))
    print(f"  Дискретное (ДПФ, {n}x{n}): {t_dft:.3f} c, макс. отклонение = {err:.2e}, "
          f"PSNR обратного = {psnr(img, rec_dft):.1f} дБ")
    save_gray(
        [img, spectrum_view(F_dft), rec_dft, lowpass_reconstruct(F_dft, 0.02, idft2)],
        ["Исходное", "Спектр (log |F|)", "Обратное преобразование", "Реконструкция по 2% коэфф."],
        "03_fourier_dft.png", cols=4, suptitle=f"Дискретное преобразование Фурье ({t_dft:.3f} с)")

    # --- 3. Быстрое (БПФ) ---
    F_fft, t_fft = fft2_own(img)
    rec_fft = ifft2_own(F_fft)
    err = np.max(np.abs(F_fft - np.fft.fft2(img)))
    t_np = timed(np.fft.fft2)(img)[1]
    print(f"  Быстрое (БПФ, {n}x{n}): {t_fft:.3f} c (numpy: {t_np:.4f} c), "
          f"макс. отклонение = {err:.2e}, PSNR обратного = {psnr(img, rec_fft):.1f} дБ")
    save_gray(
        [img, spectrum_view(F_fft), rec_fft, lowpass_reconstruct(F_fft, 0.02, ifft2_own)],
        ["Исходное", "Спектр (log |F|)", "Обратное преобразование", "Реконструкция по 2% коэфф."],
        "04_fourier_fft.png", cols=4, suptitle=f"Быстрое преобразование Фурье ({t_fft:.3f} с)")

    # --- Сравнение долей коэффициентов ---
    keeps = [0.5, 0.2, 0.05, 0.01, 0.002]
    recs = [lowpass_reconstruct(F_fft, k, ifft2_own) for k in keeps]
    save_gray([img] + recs,
              ["Исходное"] + [f"{k*100:g}% коэфф., PSNR={psnr(img, r):.1f} дБ" for k, r in zip(keeps, recs)],
              "05_fourier_compression.png", cols=3,
              suptitle="Влияние отбрасывания высоких частот (БПФ)")

    results.update(t_direct=t_dir, t_dft=t_dft, t_fft=t_fft, t_numpy=t_np)
    return results
