# Verification results

## Automated tests

Executed: `python -m pytest -q --disable-warnings`

Result: **16 passed, 1 warning** (9.71 seconds in the development environment).

Coverage: five presets, RGB shape/dtype and preservation of the input image, exact disabled-stage bypass, tiny and constant images, color-cast reduction, PNG/JPEG encode and decode, invalid input, reference metrics, synthetic image processing, Streamlit app initialization, slider adjustment, preset switching, preset reset and empty upload mode. Streamlit AppTest executes the app and widget interactions, not a visual browser or a Windows installation test.

Environment: Linux, Python 3.12; OpenCV headless 5.1.0.95, NumPy 2.3.5, Streamlit 1.68.0, scikit-image 0.26.0, Pillow 13.0.0, pandas 2.2.3.

## Batch evaluation

The CLI processed a synthetic image with a matched reference successfully and wrote an enhanced PNG and metrics CSV. The bundled assets/demo_metrics.csv records measurements from that test.

## Actual synthetic demonstration result (Balanced preset)

| Metric | Original | Enhanced |
| --- | ---: | ---: |
| UCIQE (normalized variant) | 0.2321 | 0.2617 |
| Gray contrast (std. dev.) | 13.59 | 20.66 |
| Gray entropy (bits) | 5.550 | 5.860 |
| Laplacian variance | 87.48 | 158.98 |
| Mean brightness | 82.36 | 82.15 |
| PSNR (dB) vs known reference | 19.87 | 21.73 |
| SSIM vs known reference | 0.8774 | 0.8995 |

These are actual measurements on the generated illustrative test pair, not UIEB benchmark scores. Default parameters were revised after observing the synthetic example, so this is a demonstration and smoke test, not independent validation. Real photographs must still be evaluated. Increased sharpness/entropy can also indicate noise; do not interpret every increase as objectively better.

## Preview

See assets/comparison.png for the generated visual comparison.
