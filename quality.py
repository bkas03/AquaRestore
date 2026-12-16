"""Image-quality indicators; full-reference metrics require aligned reference."""
import cv2
import numpy as np
from skimage.color import rgb2lab
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from enhancement import validate


def indicators(image):
    validate(image)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    hist = np.bincount(gray.ravel(), minlength=256).astype(float)
    p = hist[hist > 0] / gray.size
    lab = rgb2lab(image)
    # Normalize CIELAB values consistently to a nominal 0–1 scale.
    light = lab[..., 0] / 100
    chroma = np.hypot(lab[..., 1], lab[..., 2]) / 100
    sat = chroma / np.maximum(np.hypot(chroma, light), 1e-8)
    contrast = np.percentile(light, 99) - np.percentile(light, 1)
    uciqe = .4680*np.std(chroma) + .2745*contrast + .2576*np.mean(sat)
    return {
        "UCIQE (normalized variant)": float(uciqe),
        "Contrast (gray std.)": float(gray.std()),
        "Entropy (bits)": float(-np.sum(p*np.log2(p))),
        "Sharpness (Laplacian variance)": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "Mean brightness": float(gray.mean()),
    }


def full_reference(image, reference):
    validate(image)
    validate(reference)
    if image.shape != reference.shape:
        raise ValueError("Reference must have identical dimensions and alignment.")
    if np.array_equal(image, reference):
        psnr = float("inf")
    else:
        psnr = float(peak_signal_noise_ratio(reference, image, data_range=255))
    win = min(7, min(image.shape[:2]))
    if win % 2 == 0:
        win -= 1
    ssim = float(structural_similarity(reference, image, channel_axis=2, data_range=255, win_size=win)) if win >= 3 else None
    return {"PSNR (dB)": psnr, "SSIM": ssim}
