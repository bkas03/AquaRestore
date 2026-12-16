# Dataset setup

## Recommended: UIEB

Official project page: https://li-chongyi.github.io/proj_benchmark.html

The authors provide 950 real-world underwater images, including 890 with corresponding selected enhancement references, plus 60 difficult images without satisfactory references. References are perceptually selected enhanced images, not independently captured physical ground truth.

1. Visit the official project page and follow its dataset download links. Review any license/usage terms before redistribution.
2. Extract the raw images into `datasets/raw/`.
3. Extract reference images into `datasets/reference/`.
4. Ensure a corresponding reference has the same filename and dimensions as its raw image; do not rename files blindly without checking pairing. Check visual alignment.
5. For a two-day submission, select approximately 10–20 diverse images and document them. The app supports individual uploads; the batch CLI can evaluate the folder.
6. Keep challenging samples without references separate or report their reference scores as unavailable.

## Alternatives from the college brief

- EUVP: paired and unpaired underwater imagery; select matched pairs if computing PSNR/SSIM.
- SUIM: underwater imagery with semantic masks; useful for qualitative enhancement, but segmentation masks are not clean RGB reference images.

No external dataset is redistributed in this ZIP. The assets directory includes only the original synthetic test pair produced by make_demo.py. Use real photographs to complete the academic evaluation.
