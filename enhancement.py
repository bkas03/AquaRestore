"""Classical underwater enhancement in RGB order (uint8 H x W x 3)."""
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(frozen=True)
class Settings:
    color: float = 0.75
    dehaze: float = 0.45
    denoise: float = 0.65
    contrast: float = 0.35
    sharpen: float = 0.10
    gamma: float = 1.15

    def __post_init__(self):
        for name in ("color", "dehaze", "denoise", "contrast", "sharpen"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if not 0.4 <= self.gamma <= 2.5:
            raise ValueError("gamma must be between 0.4 and 2.5")


PRESETS = {
    "Balanced": Settings(),
    "Strong blue / green cast": Settings(.95, .45, .65, .4, .15, 1.1),
    "Murky / hazy": Settings(.65, .85, .7, .5, .2, 1.2),
    "Low light": Settings(.65, .4, .8, .45, .1, 1.35),
    "Gentle": Settings(.35, .2, .4, .2, .05, 1.0),
}


def validate(image):
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 1:
        raise ValueError("Expected a nonempty uint8 RGB image (height, width, 3).")


def as_u8(image):
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def blend(original, changed, strength):
    return cv2.addWeighted(original, 1-strength, changed, strength, 0)


def color_correct(image, strength):
    """Red compensation then bounded gray-world white balance."""
    if strength == 0:
        return image.copy()
    x = image.astype(np.float32) / 255
    means = x.mean(axis=(0, 1))
    # Red is preferentially absorbed by water; compensate only if deficient.
    x[..., 0] += .65 * max(float(means[1]-means[0]), 0) * (1-x[..., 0]) * x[..., 1]
    means = x.mean(axis=(0, 1))
    gains = np.clip(means.mean() / np.maximum(means, .035), .65, 2.4)
    corrected = as_u8(x * gains * 255)
    return blend(image, corrected, strength)


def dehaze_image(image, strength):
    """Underwater dark-channel-inspired scattering inversion (G/B prior).
    Bounded transmission and smooth refinement reduce halos and amplification.
    This is a heuristic, not physical recovery of unknown scene depths.
    """
    if strength == 0 or min(image.shape[:2]) < 3:
        return image.copy()
    x = image.astype(np.float32) / 255
    if float(x.std(axis=(0, 1)).max()) < 1e-5:
        return image.copy()
    h, w = x.shape[:2]
    k = max(3, min(15, (min(h, w)//30)*2+1))
    kernel = np.ones((k, k), np.uint8)
    dark = cv2.erode(np.min(x[..., 1:3], axis=2), kernel)
    n = max(1, int(dark.size * .01))
    idx = np.argpartition(dark.ravel(), -n)[-n:]
    candidates = x.reshape(-1, 3)[idx]
    # Estimate ambient veil using brightest green/blue candidate pixels.
    air = np.clip(candidates[np.argmax(candidates[:, 1:3].mean(axis=1))], .12, 1)
    relative = x[..., 1:3] / air[1:3]
    prior = cv2.erode(relative.min(axis=2), kernel)
    t = np.clip(1 - .80 * prior, .35, 1)
    # Guided filtering with luminance as guidance; all computations in float.
    guide = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
    radius = max(3, min(31, k*2+1))
    size = (radius, radius)
    box = lambda a: cv2.boxFilter(a, -1, size, normalize=True)
    m_i, m_t = box(guide), box(t)
    a = (box(guide*t) - m_i*m_t) / (box(guide*guide)-m_i*m_i + .001)
    b = m_t-a*m_i
    t = np.clip(box(a)*guide+box(b), .35, 1)
    restored = (x-air)/t[..., None]+air
    return blend(image, as_u8(restored*255), strength)


def denoise_image(image, strength):
    if strength == 0 or min(image.shape[:2]) < 7:
        return image.copy()
    # Bilateral smoothing preserves edges and is fast enough for CPU demos.
    filtered = cv2.bilateralFilter(image, 7, 20+35*strength, 20+35*strength)
    return blend(image, filtered, strength)


def clahe_image(image, strength):
    if strength == 0 or min(image.shape[:2]) < 8:
        return image.copy()
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=1+3*strength, tileGridSize=(8, 8)).apply(lab[..., 0])
    return blend(image, cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), strength)


def gamma_image(image, gamma):
    if gamma == 1:
        return image.copy()
    table = as_u8((np.arange(256)/255)**(1/gamma)*255)
    return cv2.LUT(image, table)


def sharpen_image(image, strength):
    if strength == 0:
        return image.copy()
    blurred = cv2.GaussianBlur(image, (0, 0), 1.1)
    return cv2.addWeighted(image, 1+.8*strength, blurred, -.8*strength, 0)


def enhance(image, settings=Settings(), return_stages=False):
    """Run the ordered pipeline; disabled stages are exact no-ops."""
    validate(image)
    stages = {"Original": image.copy()}
    x = denoise_image(image, settings.denoise)
    stages["Denoised"] = x
    x = dehaze_image(x, settings.dehaze)
    stages["Dehazed"] = x
    x = color_correct(x, settings.color)
    stages["Color corrected"] = x
    x = clahe_image(x, settings.contrast)
    stages["CLAHE contrast"] = x
    x = gamma_image(x, settings.gamma)
    stages["Gamma adjusted"] = x
    x = sharpen_image(x, settings.sharpen)
    stages["Enhanced"] = x
    return (x, stages) if return_stages else x
