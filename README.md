# Camouflaged Person Detection

Can image processing help find a painted performer who blends into the background? We studied photographs by Liu Bolin and tested two tasks. **Detection** predicts where the performer is. **Segmentation** recovers the performer’s outline given a supplied bounding box.

## Bounding-box detection

YOLOX-M predicts person boxes from the original image and Gaussian-smoothed and gamma-brightened views. We fuse overlapping boxes, then reject unusually wide candidates with a width-to-height limit estimated from the development set.

| Configuration | Hits / 25 | False boxes | F1 |
| --- | ---: | ---: | ---: |
| Original YOLOX-M | 11 | 8 | 0.500 |
| Original + Gaussian + gamma | 14 | 9 | 0.583 |
| Fusion + shape filter | 14 | 7 | 0.609 |

On Photo 20, Gaussian smoothing reduced fine texture around the performer. The YOLOX-M proposal score rose from 0.104 to 0.476, clearing the 0.30 cutoff. [Source photograph and credits](docs/credits.md#images-and-masks)

The benchmark used 22 test photos with 25 labeled targets. Each retained box could match one unmatched reference at box IoU ≥ 0.50. We compared configurations on the same test photos, and the final configuration missed all four hard targets.

## Pixel-level segmentation

We supplied tight boxes derived from four manual traces. We compared GrabCut with arms-down silhouettes transferred from other photos. The image and initial GrabCut mask guide part alignment.

| Method | Mean mask IoU |
| --- | ---: |
| Raw GrabCut | 0.511 |
| Best preprocessing per photo | 0.610 |
| Best pose variant per photo | 0.863 |

Photo 8 is a strong case for part alignment. On Photo 24, the upright donor misses the raised arms. The mean summarizes four development photos with known localization and separate per-photo method selection. [Methods and per-photo results](docs/evaluation.md)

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
