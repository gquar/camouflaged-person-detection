# Camouflaged Person Detection

Can image processing help find a painted performer who blends into the background? We studied photographs by Liu Bolin and tested two tasks. **Detection** predicts where the performer is. **Segmentation** recovers the performer’s outline given a supplied bounding box.

## Study design

The detection collection contained 30 photographs. Eight were assigned to development and 22 to test. One ambiguous development scene was unscored, leaving eight labeled development targets. Related scenes stayed in the same split. The test split contained 25 performers rated by the visibility of body cues: 11 easy, 10 medium, and 4 hard.

For detection, we matched retained boxes in score order. A box counted as a hit when it overlapped an unmatched performer reference by box IoU ≥ 0.50. Duplicate boxes, bystander detections, and other unmatched boxes counted as false positives. We computed precision, recall, and F1 from pooled counts. The segmentation study used four development photos with boxes derived from manual traces.

## Bounding-box detection

### Which detector works best before preprocessing?

We compared three classical configurations and eight pretrained neural detectors. The neural rows below use original images and a shared person-score cutoff of 0.30. Model scores are uncalibrated across architectures.

| Classical configuration | Hits / 25 | False boxes |
| --- | ---: | ---: |
| HOG/SVM, default | 0 | 90 |
| HOG/SVM, Daimler | 4 | 1,929 |
| Haar full-body cascade | 0 | 35 |
| HOG/SVM, Daimler cutoff tuned on development | 1 | 69 |

| Neural detector | Hits / 25 | False boxes | F1 | Easy / 11 | Medium / 10 | Hard / 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **YOLOX-M** | 11 | 8 | **0.500** | 9 | 2 | 0 |
| YOLO11m | 11 | 9 | 0.489 | 9 | 2 | 0 |
| RetinaNet v2 | 12 | 16 | 0.453 | 8 | 4 | 0 |
| RT-DETR-L | 9 | 13 | 0.383 | 6 | 3 | 0 |
| FCOS | 12 | 39 | 0.316 | 8 | 4 | 0 |
| Faster R-CNN v2 | 14 | 52 | 0.308 | 7 | 7 | 0 |
| NanoDet-Plus | 5 | 14 | 0.227 | 4 | 1 | 0 |
| SSDLite320 | 3 | 5 | 0.182 | 2 | 1 | 0 |

YOLOX-M led on F1, so we used it for follow-up experiments. Four of its eight original false boxes matched bystanders. In the visual-cue review, both YOLO models found all three striped targets and missed all 11 targets tagged with repeated textures. Faster R-CNN v2 found four of those 11, with 52 false boxes overall.

### How preprocessing and shape filtering change the result

1. Run YOLOX-M on the original image and on two versions of its Lab lightness channel. Gaussian blur uses σ equal to 0.002 times the long edge. Gamma brightening uses γ = 0.72.
2. Keep candidate boxes with scores ≥ 0.10. Group overlapping boxes at IoU ≥ 0.55, using at most one box per view in each group. Average coordinates by confidence and multiply the mean score by 1 plus 0.10 per additional view. Retain fused scores ≥ 0.30.
3. Reject boxes with width/height above 0.934. The ceiling is the widest development reference ratio multiplied by 1.20. It removes some portrait-like false boxes and may discard a crouching or sideways performer.

![Detection results. From original YOLOX-M to Gaussian fusion, gamma fusion, and shape filtering, hits are 11, 13, 14, and 14, while false boxes are 8, 8, 9, and 7.](docs/detection-results.png)

The final configuration raised F1 from 0.500 to 0.609 and retained all 11 original hits. Recall rose from 44% to 56%, and precision rose from 57.9% to 66.7%. All four hard targets remained undetected. A permissive crop trial found one hard performer while producing 17 false boxes.

| Additional YOLOX-M trial | Hits / 25 | False boxes | F1 |
| --- | ---: | ---: | ---: |
| CLAHE alone | 12 | 8 | 0.533 |
| Gaussian alone | 10 | 8 | 0.465 |
| High boost alone | 10 | 8 | 0.465 |
| Original + CLAHE | 13 | 8 | 0.565 |
| CLAHE fusion + candidate zoom | 13 | 9 | 0.553 |
| CLAHE fusion + overlapping strips | 13 | 16 | 0.481 |
| Gaussian and gamma fusion + mirrored views | 14 | 10 | 0.571 |

Two cases illustrate why the original view is retained. On Photo 20, blur reduced local Laplacian RMS from 29.4 to 2.5 and raised the performer proposal score from 0.104 to 0.476. On Photo 3, CLAHE raised the child’s proposal from 0.166 to 0.613 and increased local grayscale standard deviation from 32.8 to 55.7. Either filter used alone also lost some original hits. [Sources for Photos 3 and 20](docs/credits.md#images-and-masks)

## Pixel-level segmentation

### Recovering a silhouette inside a known box

GrabCut initializes foreground and background from the supplied box, then alternates between estimating their color models and refining the pixel labels with a graph cut. We used five iterations and capped the working long edge at 1,200 pixels. We compared raw GrabCut with contrast enhancement, diffusion, and mask closing. We also transferred an arms-down silhouette from a different photo and tested adjustments to its head, torso, and legs using image gradients and agreement with the initial GrabCut mask.

We scored masks at the original resolution. Mask IoU is the intersection of predicted and traced foreground pixels divided by their union. We selected the highest-scoring tested preprocessing and pose variants separately for each photo.

![Mask overlays for Photos 8 and 24 comparing the manual trace, pose transfer, Photoshop with a box prompt, and unprompted Photoshop followed by clipping. Teal shows overlap, gold shows missed foreground, and purple shows extra foreground.](docs/mask-overlap-comparison.png)

Pose transfer recovers Photo 8’s upright outline at 0.930 IoU. On Photo 24 it misses the raised arms, while unprompted Photoshop followed by clipping reaches 0.983 IoU.

![Per-photo mask IoU for raw GrabCut, the best preprocessing, and the selected pose transfer on Photos 7, 8, 17, and 24.](docs/segmentation-results.png)

| Photo | Raw GrabCut | Best preprocessing | Selected pose transfer | Photoshop prompted | Photoshop unprompted, clipped |
| --- | ---: | ---: | --- | ---: | ---: |
| 7 | 0.580 | 0.703 | 0.901 · centered stretch from Photo 17 | 0.699 | 0.703 |
| 8 | 0.393 | 0.523 | 0.930 · connected part fit from Photo 7 | 0.372 | 0.217 |
| 17 | 0.782 | 0.800 | 0.915 · 2 px boundary GrabCut from Photo 7 | 0.961 | 0.873 |
| 24 | 0.288 | 0.413 | 0.707 · aspect-preserving bounded fit from Photo 7 | 0.545 | 0.983 |
| **Mean** | **0.511** | **0.610** | **0.863** | **0.644** | **0.694** |

The Photoshop prompt boxes were drawn by hand and their coordinates were unrecorded. In the unprompted condition, Photoshop selected from the whole photo before we clipped the mask to the trace box. The pose method performed best on Photos 7 and 8. Photo 24’s raised arms exposed the limitation of an upright donor.

We also ran six segmentation methods on 36 boxes for 216 scores. Expanding both dimensions to 125% where possible reduced mean GrabCut IoU from 0.511 to 0.414. Photo 7 benefited from a wider box at its best tested expansion, improving from 0.580 to 0.692. [Evaluation details](docs/evaluation.md)

### Limits

Detection configurations were compared on the same small test collection. Segmentation used manually supplied boxes, donors from other evaluated photos, and per-photo variant selection. The reported means summarize these specific experiments. End-to-end segmentation from automatically detected boxes remains unevaluated.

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
