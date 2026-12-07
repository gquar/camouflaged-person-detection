# Camouflaged Person Detection

Camouflaged scenes challenge two different computer-vision tasks: **finding a person in the full image**, and **tracing a person’s silhouette after a box is supplied**. We evaluated both tasks on photographs of Liu Bolin’s camouflage performances. The detector predicts boxes from the image; the segmentation methods receive trace-derived boxes and return pixel masks.

| Task | Main result | Data and scoring |
| --- | --- | --- |
| Bounding-box detection | YOLOX-M F1 **0.500**; fusion plus a shape filter **0.609** | 25 targets in 22 test photos; a hit requires one-to-one box IoU ≥ 0.50 |
| Pixel-level segmentation | Raw GrabCut mean IoU **0.511**; selected pose transfer **0.863** | Four development photos; each method receives a box derived from a manual trace |

The task scores are not directly comparable: detection must locate the person, while segmentation is evaluated after the person’s approximate location is given. The selected segmentation score is the mean of the best tested pose variant for each development photo.

## Finding the performer: bounding-box detection

### Detector comparison

We evaluated pretrained detectors on original images using a shared person-score cutoff of 0.30. The table reports pooled hits and unmatched predicted boxes across the test set. F1 depends on both: a duplicate or a box on a bystander counts as a false box. Neural-network confidence scores are not calibrated across models.

| Detector | Hits / 25 | False boxes | F1 | Easy / 11 | Medium / 10 | Hard / 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **YOLOX-M** | 11 | 8 | **0.500** | 9 | 2 | 0 |
| YOLO11m | 11 | 9 | 0.489 | 9 | 2 | 0 |
| RetinaNet v2 | 12 | 16 | 0.453 | 8 | 4 | 0 |
| RT-DETR-L | 9 | 13 | 0.383 | 6 | 3 | 0 |
| FCOS | 12 | 39 | 0.316 | 8 | 4 | 0 |
| Faster R-CNN v2 | 14 | 52 | 0.308 | 7 | 7 | 0 |
| NanoDet-Plus | 5 | 14 | 0.227 | 4 | 1 | 0 |
| SSDLite320 | 3 | 5 | 0.182 | 2 | 1 | 0 |

Classical baselines were weaker overall: default HOG/SVM found 0 targets with 90 false boxes; the Daimler HOG detector found 4 with 1,929 false boxes; and a Haar full-body cascade found 0 with 35 false boxes. Tuning the Daimler score cutoff on development data gave 1 hit and 69 false boxes.

### What the image transformations change

The examples show why a transformed view can help a proposal while still needing the original view in the detector. Green marks the reference box; orange marks a model proposal.

| Photo 3 · CLAHE | Photo 20 · Gaussian smoothing |
| --- | --- |
| ![Original Photo 3 with the reference and YOLOX-M proposal](docs/figures/detection-photo3-original.jpg) | ![Original Photo 20 with the reference and YOLOX-M proposal](docs/figures/detection-original.png) |
| ![Photo 3 after CLAHE, with the reference and proposal](docs/figures/detection-photo3-clahe.jpg) | ![Photo 20 after Gaussian smoothing, with the reference and proposal](docs/figures/detection-gaussian.png) |

On Photo 3, CLAHE raised the child’s proposal score from **0.166 to 0.613**. On Photo 20, Gaussian smoothing raised the performer proposal score from **0.104 to 0.476**. Neither transformation was a reliable standalone detector: individual filters also lost original detections, so the final experiment fused proposals from the original, Gaussian, and gamma views.

A shape gate then removed unusually wide boxes. This example shows a false portrait detection removed; the small camouflaged performer remains missed.

| Before shape filtering | After shape filtering |
| --- | --- |
| ![Photo 16 before shape filtering, including a wide portrait false positive](docs/figures/shape-before.png) | ![Photo 16 after the wide portrait proposal is removed](docs/figures/shape-after.png) |

| YOLOX-M configuration | Hits / 25 | False boxes | F1 |
| --- | ---: | ---: | ---: |
| Original-image baseline | 11 | 8 | 0.500 |
| Original + Gaussian and gamma proposal fusion | 14 | 9 | 0.583 |
| Fusion + width-to-height shape gate | 14 | 7 | 0.609 |

Fusion groups overlapping candidates at box IoU ≥ 0.55, combines coordinates by confidence, and retains fused scores ≥ 0.30. The shape gate rejects widths above 0.934 times box height, a ceiling selected from development references. The final pipeline retained all 11 original hits and reduced false boxes from 8 to 7 while finding three additional targets. It still missed **all four hard targets**. Detector configurations were compared on this same small test collection, so the result is an experiment on these scenes rather than an independent estimate of general performance.

![Detection pipeline results: original YOLOX-M, Gaussian fusion, Gaussian and gamma fusion, and shape filtering, with hits and false boxes for each configuration.](docs/detection-results.png)

[Full detector baselines, additional trials, and evaluation details](docs/evaluation.md#bounding-box-detection)

## Recovering a silhouette: pixel-level segmentation

Segmentation answers a narrower question than detection: **given a box around the person, which pixels belong to the silhouette?** It does not search the whole image for a performer. We compared GrabCut, image-preprocessing variants, a transferred pose outline, and two Photoshop selection workflows. Each panel below overlays the masks on the source photograph. Teal shows overlap with the manual trace, gold shows missed trace pixels, and purple shows extra predicted pixels; the yellow rectangle is the trace-derived evaluation box.

### Photo 7

![Photo 7 source image with the manual trace, selected pose transfer, and two Photoshop mask comparisons](docs/figures/photo-7-segmentation.png)

The centered pose transfer from Photo 17 scored **0.901 IoU**. Its full scores are in the table below.

### Photo 8

![Photo 8 source image with the manual trace, selected pose transfer, and two Photoshop mask comparisons](docs/figures/photo-8-segmentation.png)

The connected-part pose fit from Photo 7 reached **0.930 IoU**, compared with **0.393** for raw GrabCut. The selected donor is from another photo, so it supplies a silhouette shape rather than a same-image annotation.

### Photo 24

![Photo 24 source image with the manual trace, selected pose transfer, and two Photoshop mask comparisons](docs/figures/photo-24-segmentation.png)

Photo 24 has raised arms. The upright pose transferred from Photo 7 reached **0.707 IoU** and missed the raised arms. Photoshop’s unprompted selection followed by clipping to the trace box reached **0.983 IoU**. This case shows why one pose template does not fit every body position.

### Mask IoU by photo

Mask intersection-over-union (IoU) is the number of pixels shared by the predicted and traced masks divided by the number of pixels in either mask. Raw GrabCut uses the same setup across the four photos. The best tested preprocessing and pose-transfer variants were selected separately for each photo; those columns summarize per-photo selection, not a single fixed configuration.

| Development photo | Raw GrabCut | Best preprocessing | Selected pose-transfer variant | Photoshop with box prompt | Photoshop selection, then clipped |
| --- | ---: | ---: | --- | ---: | ---: |
| 7 | 0.580 | 0.703 | 0.901 · centered stretch from Photo 17 | 0.699 | 0.703 |
| 8 | 0.393 | 0.523 | 0.930 · connected-part fit from Photo 7 | 0.372 | 0.217 |
| 17 | 0.782 | 0.800 | 0.915 · 2 px boundary GrabCut from Photo 7 | 0.961 | 0.873 |
| 24 | 0.288 | 0.413 | 0.707 · aspect-preserving fit from Photo 7 | 0.545 | 0.983 |
| **Mean** | **0.511** | **0.610** | **0.863** | **0.644** | **0.694** |

The Photoshop prompt boxes were drawn by hand and their coordinates were not recorded. In the unprompted condition, Photoshop selected from the full image before the mask was clipped to the trace-derived box. The manual traces for all four evaluation photos were drawn by Gabe Quarranttey.

The box sensitivity experiment tested six segmentation methods on 36 box variants, giving 216 method-by-box scores. Expanding both box dimensions to 125% where possible reduced mean GrabCut IoU from 0.511 to 0.414. Photo 7 was an exception: its best tested wider box raised GrabCut IoU from 0.580 to 0.692.

[Segmentation methods, all comparisons, and study limitations](docs/evaluation.md#pixel-level-segmentation) · [Image credits and method references](docs/credits.md)

## Running the code

Install the pinned dependencies with Python 3.13.5:

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

To run bounding-box detection, provide a photo you are permitted to use and the official YOLOX-M ONNX checkpoint. The detector checks the checkpoint’s SHA-256 before inference. See the [YOLOX-M release](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0) for the checkpoint.

```sh
python -m camouflaged_person_detection.detection \
  --image inputs/photo.jpg \
  --weights weights/yolox_m.onnx \
  --output runs/detection
```

The command writes `detections.json` and `preview.png`. The JSON contains box coordinates, scores, and the inference configuration. For segmentation, pass an image and a box in oriented-image `x0 y0 x1 y1` pixel coordinates; right and bottom edges are exclusive.

```sh
python -m camouflaged_person_detection.segmentation \
  --image inputs/photo.jpg --box 1247 974 2161 1888 \
  --method grabcut --output runs/segmentation
```

Use `--method bounded --donor-mask inputs/donor.png` to transfer a silhouette outline. The donor mask must be an opaque grayscale PNG. Segmentation writes a source-size `mask.png` and an overlaid `preview.png`. Use a new output directory for each run.

## Contributors

- **Sidak Singh ([@sidakssingh](https://github.com/sidakssingh))** — bounding-box detection and detector analysis.
- **Gabe Quarranttey ([@gquar](https://github.com/gquar))** — segmentation from supplied boxes, Photoshop comparisons, and all four manually traced evaluation masks.
- **Olatunbosun Lapite ([@BosunL](https://github.com/BosunL))** — photo selection and difficulty ranking.

Developed for Princeton’s ECE 488, Fundamental Image Processing. Photographs and camouflage work are credited to **Liu Bolin**. Method and image sources are listed in [credits](docs/credits.md).

## License

The team’s software and accompanying documentation are distributed under the [MIT License](LICENSE). Photographs and comparison panels reproduce Liu Bolin’s artwork; their use is credited in [image sources](docs/credits.md).
