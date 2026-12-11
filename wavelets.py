"""Задание 3. Вейвлет-преобразование с различными сдвигами вейвлетов.

Два эксперимента:
  A) разные вейвлеты (haar, db2, db4, sym4, coif2) – мозаика коэффициентов
     2D-ДВП (аппроксимация + детали) и реконструкция по крупным коэффициентам;
  B) сдвиги: изображение циклически сдвигается на (s, s) пикселей перед ДВП
     (эквивалент сдвига вейвлетов относительно сигнала). Для обычного ДВП
     результат зависит от сдвига (shift-variance), для стационарного
     (SWT) – нет. Показываем изменения изображения и ошибки.
"""
import numpy as np
import pywt

from utils import save_gray, psnr

WAVELETS = ["haar", "db2", "db4", "sym4", "coif2"]
SHIFTS = [0, 1, 2, 3, 5]
LEVEL = 3


def coeffs_mosaic(coeffs) -> np.ndarray:
    """Собирает коэффициенты wavedec2 в одну картинку (для показа)."""
    arr, _ = pywt.coeffs_to_array(coeffs)
    mosaic = np.abs(arr)
    mosaic = np.log1p(mosaic * 10)
    return mosaic / mosaic.max()


def threshold_coeffs(coeffs, keep: float):
    """Оставляет долю keep самых больших коэффициентов (по всем уровням)."""
    arr, slices = pywt.coeffs_to_array(coeffs)
    thr = np.quantile(np.abs(arr), 1 - keep)
    arr = np.where(np.abs(arr) >= thr, arr, 0)
    return pywt.array_to_coeffs(arr, slices, output_format="wavedec2")


def run(img: np.ndarray) -> dict:
    print("\n=== ЗАДАНИЕ 3. Вейвлет-преобразование ===")
    results = {}

    # ---- A. разные вейвлеты ----
    mosaics, recs, titles_m, titles_r = [], [], [], []
    for w in WAVELETS:
        c = pywt.wavedec2(img, w, level=LEVEL, mode="periodization")
        mosaics.append(coeffs_mosaic(c))
        rec = pywt.waverec2(threshold_coeffs(c, 0.05), w, mode="periodization")
        recs.append(rec)
        p = psnr(img, rec)
        titles_m.append(f"{w}: коэффициенты (ур. {LEVEL})")
        titles_r.append(f"{w}: 5% коэфф., PSNR={p:.1f} дБ")
        print(f"  вейвлет {w:5s}: реконструкция по 5% коэфф. -> PSNR = {p:.2f} дБ")
        results[f"wavelet_{w}_psnr"] = p
    save_gray(mosaics, titles_m, "06_wavelet_coeffs.png", cols=5,
              suptitle="2D-ДВП: мозаика коэффициентов для разных вейвлетов")
    save_gray(recs, titles_r, "07_wavelet_reconstruction.png", cols=5,
              suptitle="Реконструкция по 5% наибольших вейвлет-коэффициентов")

    # ---- B. сдвиги ----
    w = "db4"
    shifted_rec, titles = [], []
    for s in SHIFTS:
        shifted = np.roll(img, shift=(s, s), axis=(0, 1))
        c = pywt.wavedec2(shifted, w, level=LEVEL, mode="periodization")
        rec = pywt.waverec2(threshold_coeffs(c, 0.03), w, mode="periodization")
        rec = np.roll(rec, shift=(-s, -s), axis=(0, 1))  # возвращаем обратно
        shifted_rec.append(rec)
        p = psnr(img, rec)
        titles.append(f"сдвиг {s} px, PSNR={p:.2f} дБ")
        print(f"  {w}, сдвиг ({s},{s}): реконструкция по 3% коэфф. -> PSNR = {p:.2f} дБ")
        results[f"shift_{s}_psnr"] = p
    save_gray(shifted_rec, titles, "08_wavelet_shifts.png", cols=5,
              suptitle=f"ДВП ({w}) при разных сдвигах вейвлетов (3% коэфф.)")

    # разность между сдвигами – наглядно показывает shift-variance
    diffs = [np.abs(shifted_rec[0] - r) for r in shifted_rec[1:]]
    d_max = max(d.max() for d in diffs) or 1
    save_gray([d / d_max for d in diffs],
              [f"|сдвиг 0 − сдвиг {s}|" for s in SHIFTS[1:]],
              "09_wavelet_shift_diff.png", cols=4,
              suptitle="Разность реконструкций (нормирована)")

    # стационарное ВП (SWT) – инвариантно к сдвигу
    c = pywt.swt2(img, w, level=2, trim_approx=True, norm=True)
    a = c[0]
    details = [np.abs(c[1][0]) + np.abs(c[1][1]) + np.abs(c[1][2])]
    details.append(np.abs(c[2][0]) + np.abs(c[2][1]) + np.abs(c[2][2]))
    details = [d / d.max() for d in details]
    save_gray([img, a / a.max()] + [np.sqrt(d) for d in details],
              ["Исходное", "SWT: аппроксимация (ур. 2)", "SWT: детали (ур. 1)", "SWT: детали (ур. 2)"],
              "10_wavelet_swt.png", cols=4, suptitle="Стационарное вейвлет-преобразование (db4)")
    return results
