"""Задание 4. Произвольное зашумление изображения."""
import numpy as np

from utils import save_gray, psnr

RNG_SEED = 42


def gaussian_noise(img, sigma=0.12, rng=None):
    rng = rng or np.random.default_rng(RNG_SEED)
    return np.clip(img + rng.normal(0, sigma, img.shape), 0, 1)


def salt_pepper_noise(img, amount=0.05, rng=None):
    rng = rng or np.random.default_rng(RNG_SEED)
    out = img.copy()
    mask = rng.random(img.shape)
    out[mask < amount / 2] = 0.0
    out[(mask >= amount / 2) & (mask < amount)] = 1.0
    return out


def speckle_noise(img, sigma=0.25, rng=None):
    rng = rng or np.random.default_rng(RNG_SEED)
    return np.clip(img + img * rng.normal(0, sigma, img.shape), 0, 1)


def mixed_noise(img, rng=None):
    """Комбинация: гауссов шум + «соль-перец» (как «произвольное зашумление»)."""
    rng = rng or np.random.default_rng(RNG_SEED)
    return salt_pepper_noise(gaussian_noise(img, 0.08, rng), 0.03, rng)


NOISES = {
    "gaussian": ("Гауссов шум (σ=0.12)", gaussian_noise),
    "salt_pepper": ("Соль и перец (5%)", salt_pepper_noise),
    "speckle": ("Мультипликативный (спекл)", speckle_noise),
    "mixed": ("Смешанный: гаусс + соль/перец", mixed_noise),
}


def run(img: np.ndarray) -> dict:
    print("\n=== ЗАДАНИЕ 4. Зашумление ===")
    noisy = {k: fn(img) for k, (_, fn) in NOISES.items()}
    for k, (name, _) in NOISES.items():
        print(f"  {name}: PSNR = {psnr(img, noisy[k]):.2f} дБ")
    save_gray([img] + list(noisy.values()),
              ["Исходное"] + [f"{NOISES[k][0]}\nPSNR={psnr(img, v):.1f} дБ" for k, v in noisy.items()],
              "11_noise.png", cols=5, suptitle="Зашумление изображения")
    return noisy
