# AquaRestore
## Project 5 — Underwater Image Enhancement and Restoration System

A CPU-only classical computer vision prototype for the image-processing project from the supplied project brief. Corrects underwater color distortion, reduces haze, and improves visual clarity for marine imaging and underwater robotics demonstrations. No neural network, training, GPU, API key, camera or external service is required.

### 1. Run on Windows (VS Code)

1. Extract the ZIP. Open the extracted `Underwater_Enhancement` folder in VS Code (File → Open Folder).
2. Install Python 3.11 or 3.12 from python.org if needed. Enable "Add Python to PATH" during installation.
3. Open Terminal → New Terminal. Run:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

If you installed Python 3.11, use `py -3.11` in the first command. If the Python launcher is unavailable, use `python -m venv .venv`. Open http://localhost:8501 if the browser does not open automatically. Stop with Ctrl+C in the terminal. You do not need to activate the virtual environment; the commands above directly use its interpreter.

For Linux/macOS:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Internet is required only for dependency installation and downloading optional datasets. Use a fresh environment to avoid conflicts between OpenCV GUI and headless packages. To launch again, run the last command from the project folder.

### 2. Demonstration

- Start with the built-in reef scene. It is a **synthetic illustration**, degraded with selective RGB attenuation, scattering and noise; it is not a real underwater dataset photograph. Its known clean image is supplied for evaluation.
- Choose an image from UIEB or upload your own JPG/PNG/BMP/WebP.
- Pick a preset or adjust denoising, dehazing, red/green/blue balance, CLAHE contrast, brightness and sharpening individually. Reset restores the preset defaults.
- View original and enhanced images side by side, use the wipe slider, and inspect intermediate stages.
- Optionally upload a same-size, spatially aligned reference of the same scene. Do not upload a different scene or treat the raw image as ground truth.
- Inspect and download the metrics CSV and save the result as PNG or JPEG.
- For performance, images larger than 1600 pixels on the longest side are resized while maintaining aspect ratio. The downloaded image has the displayed processing dimensions. An input limit of 30 megapixels and Streamlit's 25 MB upload limit apply.

### 3. Architecture and methods

```mermaid
flowchart TD
    A[Image upload or demo] --> B[Decode RGB and validate]
    B --> C[Bilateral denoising]
    C --> D[Underwater dark-channel-style dehazing]
    D --> E[Red compensation and gray-world correction]
    E --> F[CLAHE on LAB luminance]
    F --> G[Gamma correction]
    G --> H[Unsharp masking]
    H --> I[Enhanced RGB image]
    I --> J[Comparison and downloads]
    I --> K[Quality metrics]
    A --> K
    R[Optional aligned reference] --> K
```

| Method | Purpose | Implementation |
|---|---|---|
| Bilateral filter | Reduce noise before enhancement | Edge-aware spatial/range weighting |
| Underwater dark-channel-inspired dehazing | Reduce blue/green scattering veil | Estimate ambient light from brightest G/B dark-channel candidates, estimate transmission, guided refinement and bounded inversion |
| Red compensation + gray-world | Reduce color cast | Recover some red-channel balance, then bounded channel gains |
| CLAHE | Improve local contrast without excessive global equalization | Adaptive histogram equalization on LAB L channel |
| Gamma | Adjust brightness | Output = 255 × (input / 255)^(1/gamma) |
| Unsharp masking | Make edges easier to see | Weighted original minus Gaussian blur |

Dehazing uses the approximate image formation model I = Jt + A(1−t), where I is observed RGB, J is estimated clean RGB, t is transmission, and A is estimated ambient light. This implementation uses a green/blue prior and clips t to [0.35, 1] to limit instability. It is a heuristic rather than a calibrated underwater optical model. Zero strength bypasses each processing stage exactly; gamma 1 is neutral.

### 4. Evaluation

| Metric | Meaning | Interpretation |
|---|---|---|
| UCIQE (normalized variant) | Weighted chroma spread, luminance contrast and saturation in CIELAB | Higher often indicates more vivid/contrasty appearance, not necessarily fidelity |
| Contrast | Standard deviation of grayscale intensity | Higher usually indicates more intensity spread |
| Entropy | Shannon entropy of the grayscale histogram | Higher may indicate detail or noise |
| Sharpness | Variance of grayscale Laplacian | Higher may indicate detail or noise |
| Mean brightness | Average gray intensity | No universal ideal |
| PSNR (dB) | Pixel fidelity to aligned reference | Higher is generally better; infinity means identical |
| SSIM | Structural similarity to aligned reference | Larger is better; 1 is identical |

The UCIQE implementation uses normalized CIELAB lightness and chroma (divided by 100), 1st–99th percentile luminance contrast and chroma/sqrt(chroma² + L²) saturation, combined with coefficients 0.4680, 0.2745 and 0.2576. It is labeled a normalized variant because implementations differ; do not compare its numbers directly to scores calculated with a different normalization. It measures appearance, not actual physical recovery.

PSNR = 10 log10(255² / MSE). SSIM uses scikit-image's RGB channel-aware implementation with data range 255 and window size 7 (smaller odd window for tiny images). These metrics are computed for the original and enhanced images against the *same* reference, never against each other as a restoration-quality claim. On images smaller than 3 pixels in either dimension SSIM is unavailable. No-reference indicators may increase due to excessive enhancement; assess image appearance alongside all scores.

### 5. Dataset testing

See [datasets/README.md](datasets/README.md). Try 10–20 real UIEB photos with different color casts, haze levels and lighting. Keep a fixed preset for a fair evaluation; do not select only the best results. No training split is needed for this classical method. Record settings and test filenames.

Batch process files in one folder:

```powershell
.venv\Scripts\python.exe evaluate.py --input datasets/raw --reference datasets/reference --output results --preset "Balanced"
```

Omit `--reference datasets/reference` when there are no references. Reference images must have corresponding exact filenames and dimensions; alignment is assumed. Output includes enhanced PNG files and a metrics CSV. The app and CLI both apply the same resizing policy.

### 6. Folder structure

```
Underwater_Enhancement/
├── app.py                # Streamlit interface
├── enhancement.py        # Algorithms and presets
├── quality.py            # Metrics
├── image_io.py           # Decode, resize and export
├── evaluate.py           # Batch evaluation
├── make_demo.py          # Reproducible synthetic example
├── assets/               # Demo input and reference
├── datasets/README.md    # Dataset setup
├── tests/                # Unit and Streamlit interaction tests
├── .streamlit/config.toml
├── requirements.txt
├── requirements-dev.txt
├── README.md
└── TEST_RESULTS.md
```

### 7. Run tests

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest -q
```

### 8. Two-day submission plan

**Day 1:** Run the project, understand each stage, download real UIEB test images, and capture before-after outputs with a fixed preset.
**Day 2:** Export results CSV, prepare an academic report and slides using actual measurements, and practice a live demo (upload → preset → comparison → metrics → download).

### 9. Known limitations

The system cannot recover information completely absorbed by water; it estimates appearance without scene depth, camera calibration or distance. Severe turbid images may show noise, halos, unnatural saturation or color changes. Results depend on scene and parameter values. The built-in sample is synthetic and not sufficient evidence of generalization. Real UIEB photographs and calibrated underwater references are not included in this ZIP. This is a college demonstration prototype, not a validated marine-navigation or scientific measurement system.

### 10. References

- Li et al., *An Underwater Image Enhancement Benchmark Dataset and Beyond*, IEEE Transactions on Image Processing, 2020. https://li-chongyi.github.io/proj_benchmark.html
- Yang and Sowmya, *An Underwater Color Image Quality Evaluation Metric*, IEEE Transactions on Image Processing, 2015.
- Drews et al., *Transmission Estimation in Underwater Single Images*, ICCV Workshops, 2013 (inspiration for the green/blue dark-channel prior).
- He et al., *Guided Image Filtering*, 2010 (guided smoothing).
- OpenCV, NumPy, Streamlit, scikit-image and Pillow open-source libraries.
