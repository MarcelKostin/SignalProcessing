"""Лабораторная работа: обработка изображений (Фурье, вейвлеты, шум, гистограммы, фильтры).

Запуск:
    pip install -r requirements.txt
    python main.py                      # использует example.png
    python main.py другая_картинка.png  # любое своё изображение

Все рисунки сохраняются в папку output/.
"""
import sys

import filters
import fourier
import histogram
import noise
import utils
import wavelets

SIZE = 512  # >= 500x500 по ТЗ, степень двойки (нужно для БПФ Кули–Тьюки)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "example.png"

    # 1. Исходное изображение
    print("=== ЗАДАНИЕ 1. Исходное изображение ===")
    img = utils.load_image(path, SIZE)
    print(f"  файл: {path}, размер после приведения: {img.shape[1]}x{img.shape[0]}")
    utils.save_gray([img], [f"Исходное изображение {SIZE}x{SIZE}"], "01_original.png", cols=1)

    fourier.run(img)               # 2
    wavelets.run(img)              # 3
    noisy = noise.run(img)         # 4
    histogram.run(img, noisy)      # 5
    filters.run(img, noisy)        # 6

    print("\nГотово. Результаты — в папке output/. Выводы — в README.md (задание 7).")


if __name__ == "__main__":
    main()
