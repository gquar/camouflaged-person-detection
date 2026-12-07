# Camouflaged Person Detection

We used image processing to locate camouflaged performers in Liu Bolin’s photographs and recover their silhouettes. Bounding-box detection starts from the image. Segmentation starts from a supplied box.

| Task | Result | Evaluation |
| --- | --- | --- |
| Bounding-box detection | F1 **0.500 → 0.609** | 25 targets across 22 test photos |
| Supplied-box segmentation | Mean mask IoU **0.511 → 0.863** | Four development photos, with a pose variant selected per photo |

## Bounding-box detection

| Original image | Gaussian-smoothed image |
| --- | --- |
| ![Photo 20 before preprocessing, showing the reference and original YOLOX-M proposal](docs/figures/detection-original.png) | ![Photo 20 after Gaussian smoothing, showing the reference and tighter YOLOX-M proposal](docs/figures/detection-gaussian.png) |

On Photo 20, Gaussian smoothing raised the performer proposal from **0.104 to 0.476**. Green outlines the reference and orange outlines the predicted box. Across the test set, we fused the original, Gaussian, and gamma views and rejected unusually wide boxes. The final pipeline found **14 of 25** performers with **7 false boxes**. All four hard targets remained undetected.

[Detector benchmark, fusion settings, and additional examples](docs/evaluation.md#bounding-box-detection)

## Pixel-level segmentation

![Photo 24 with original-photo overlays for the manual trace, selected pose transfer, and both Photoshop workflows](docs/figures/photo-24-segmentation.png)

On Photo 24, the upright donor missed the raised arms (**0.707 IoU**). Photoshop's unprompted selection followed by clipping reached **0.983 IoU**. On Photo 8, the pose transfer fit the upright silhouette at **0.930 IoU**. Yellow marks the trace-derived box used to evaluate segmentation.

[All three overlay comparisons](docs/evaluation.md#segmentation-on-photos-7-8-and-24) · [Evaluation and limits](docs/evaluation.md#pixel-level-segmentation)

## Run locally

Install the pinned dependencies with Python 3.13.5.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Use a photo you have permission to use. The [image credits](docs/credits.md#images-and-masks) link to identified works from the study. Put your own photo at `inputs/photo.jpg` and the official `yolox_m.onnx` checkpoint at `weights/yolox_m.onnx`. [YOLOX-M upstream release](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0)

```sh
python -m camouflaged_person_detection.detection \
  --image inputs/photo.jpg \
  --weights weights/yolox_m.onnx \
  --output runs/detection
```

The detector verifies the checkpoint SHA-256 and writes `detections.json` and `preview.png`. To replay the saved Photo 20 proposals, pass `--proposals examples/photo_20_yolox_views.json` and supply the matching oriented 2500 × 1932 image.

For segmentation, replace the example box below with one that fits your image. Coordinates are oriented-image `x0 y0 x1 y1` pixels, with exclusive right and bottom edges.

```sh
python -m camouflaged_person_detection.segmentation \
  --image inputs/photo.jpg --box 1247 974 2161 1888 \
  --method grabcut --output runs/segmentation
```

Use `--method bounded --donor-mask inputs/donor.png` to transfer an outline from another image. The donor mask must be an opaque grayscale PNG. Segmentation writes a source-size `mask.png` and an overlaid `preview.png`. Choose a new output directory for each run.

## Contributors

- **Sidak Singh ([@sidakssingh](https://github.com/sidakssingh))** worked on bounding-box detection and assembled the detector analysis.
- **Gabe Quarranttey ([@gquar](https://github.com/gquar))** worked on supplied-box segmentation and Photoshop comparisons and traced all four masks used for evaluation.
- **Olatunbosun Lapite ([@BosunL](https://github.com/BosunL))** selected the photos and ranked detection difficulty.

Developed for Princeton’s ECE 488, Fundamental Image Processing.

Photographs and camouflage work are credited to **Liu Bolin**. [Image credits and method references](docs/credits.md)

## License

The team’s software and accompanying documentation are distributed under the [MIT License](LICENSE). Redistribution of photographs, masks, comparison panels, saved predictions, and model weights depends on the permissions for those materials.
