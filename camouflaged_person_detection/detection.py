"""YOLOX-M inference, view fusion, and upright-body filtering."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps


MIN_SCORE = .10
FINAL_SCORE = .30
GAUSSIAN_FRACTION = .002
GAMMA = .72
DEFAULT_SHAPE_BOUND = .9338028169014083


def area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def iou(first, second):
    intersection = area((max(first[0], second[0]), max(first[1], second[1]),
                         min(first[2], second[2]), min(first[3], second[3])))
    union = area(first) + area(second) - intersection
    return intersection / union if union else 0.0


def suppress(predictions, threshold):
    retained = []
    for score, box in sorted(predictions, key=lambda item: (-item[0], item[1])):
        if all(iou(box, kept_box) <= threshold for _, kept_box in retained):
            retained.append((score, box))
    return retained


def match(predictions, targets, bystanders, threshold):
    # Predictions arrive in descending score order. A target can be claimed once.
    available = set(range(len(targets)))
    outcomes = []
    for rank, (score, box) in enumerate(predictions, 1):
        maximum = max((iou(box, target) for target in targets), default=0.0)
        best = max(sorted(available), key=lambda j: iou(box, targets[j]), default=None)
        overlap = iou(box, targets[best]) if best is not None else 0.0
        if best is not None and overlap >= threshold:
            available.remove(best)
            outcomes.append((rank, score, box, "target", best+1, overlap))
            continue
        bystander_iou = max((iou(box, person) for person in bystanders), default=0.0)
        kind = "duplicate" if maximum >= threshold else (
            "bystander" if bystander_iou >= threshold else "background_or_unmatched"
        )
        outcomes.append((rank, score, box, kind, None, maximum))
    return outcomes


def fuse_views(views, minimum_views=1):
    """Greedily cluster spanning boxes, averaging one detection per view."""
    proposals = sorted(((score, tuple(box), view)
                        for view, items in views.items() for score, box in items),
                       key=lambda item: (-item[0], item[1], item[2]))
    fused = []
    while proposals:
        seed, *proposals = proposals
        cluster = {seed[2]: seed}
        pending = []
        for item in proposals:
            if iou(seed[1], item[1]) >= .55:
                cluster.setdefault(item[2], item)
            else:
                pending.append(item)
        proposals = pending
        support = len(cluster)
        if support < minimum_views:
            continue
        members = list(cluster.values())
        scores = np.asarray([member[0] for member in members])
        boxes = [member[1] for member in members]
        coordinates = tuple(map(int, np.rint(np.average(boxes, axis=0, weights=scores))))
        rank = float(scores.mean() * (1 + .10 * (support-1)))
        fused.append((rank, coordinates, support))
    return sorted(fused, key=lambda item: (-item[0], item[1]))


def check_hash(path, expected):
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
            raise ValueError(f"Checkpoint hash mismatch: {path}")


def yolox_detector(weights, min_score=.30):
    import cv2

    check_hash(weights, "21ff6cfdeb53b013bac2249599e55f00bff3cfdfdab37ed7a4620818c1d15b3f")
    network = cv2.dnn.readNetFromONNX(str(weights))
    network.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    network.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    side = 640
    grids = []
    scales = []
    for stride in (8, 16, 32):
        grid_side = side // stride
        x, y = np.meshgrid(np.arange(grid_side), np.arange(grid_side))
        grids.append(np.stack((x, y), axis=2).reshape(-1, 2))
        scales.append(np.full((grid_side * grid_side, 1), stride))
    grid = np.concatenate(grids).astype(np.float32)
    scale = np.concatenate(scales).astype(np.float32)

    def predict(rgb):
        h, w = rgb.shape[:2]
        ratio = side / max(h, w)
        resized = cv2.resize(rgb[:, :, ::-1], (max(1, int(w * ratio)), max(1, int(h * ratio))),
                             interpolation=cv2.INTER_LINEAR)
        padded = np.full((side, side, 3), 114, dtype=np.uint8)
        padded[:resized.shape[0], :resized.shape[1]] = resized
        batch = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32)
        network.setInput(batch)
        raw = network.forward()[0]
        scores = raw[:, 4:5] * raw[:, 5:]
        classes = np.argmax(scores, axis=1)
        confidence = np.max(scores, axis=1)
        keep = confidence >= .10
        centers = (raw[keep, :2] + grid[keep]) * scale[keep] / ratio
        half_sizes = np.exp(raw[keep, 2:4]) * scale[keep] / (2 * ratio)
        boxes = np.column_stack((centers - half_sizes, centers + half_sizes))
        # Mirror the official class-agnostic suppression before filtering for person.
        # Keep floats until mapping the retained coordinates to original pixels.
        proposals = [(float(score), (*map(float, xyxy), int(category)))
                     for score, xyxy, category in zip(confidence[keep], boxes, classes[keep])]
        retained = suppress(proposals, .45)
        detections = []
        for score, (x0, y0, x1, y1, category) in retained:
            if category != 0 or score < min_score:
                continue
            box = (max(0, round(x0)), max(0, round(y0)), min(w, round(x1)), min(h, round(y1)))
            if area(box):
                detections.append((score, box))
        return detections

    return predict


def transformed_views(rgb):
    import cv2

    yield 'original', rgb
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    luminance = lab[:, :, 0].copy()
    sigma = GAUSSIAN_FRACTION * max(luminance.shape)
    lab[:, :, 0] = cv2.GaussianBlur(luminance, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101)
    yield 'gaussian', cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    lookup = (255 * (np.arange(256, dtype=np.float32) / 255) ** GAMMA).round().astype(np.uint8)
    lab[:, :, 0] = cv2.LUT(luminance, lookup)
    yield 'gamma', cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


VIEWS = ('original', 'gaussian', 'gamma')


def selected_boxes(proposals, *, shape_bound=DEFAULT_SHAPE_BOUND):
    """Return original, fused and shape-filtered boxes from the same proposals."""
    original = [(score, box) for score, box in proposals['original'] if score >= FINAL_SCORE]
    fused = [(score, box) for score, box, _ in fuse_views(
        {view: [(score, box) for score, box in proposals[view] if score >= MIN_SCORE]
         for view in VIEWS}
    ) if score >= FINAL_SCORE]
    gated = [(score, box) for score, box in fused
             if (box[2] - box[0]) / (box[3] - box[1]) <= shape_bound]
    return {'original': original, 'fused': fused, 'shape_filtered': gated}


def load_proposals(path, size):
    width, height = size
    raw = json.loads(path.read_text())
    proposals = {}
    for view in VIEWS:
        rows = []
        for score, box in raw[view]:
            if not isinstance(score, (int, float)) or not 0 <= score <= 1:
                raise ValueError(f'{view} proposal scores must be between 0 and 1.')
            if len(box) != 4 or any(type(value) is not int for value in box):
                raise ValueError(f'{view} boxes must have four integer coordinates.')
            x0, y0, x1, y1 = box
            if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
                raise ValueError(f'{view} contains an invalid box for the image.')
            rows.append((float(score), tuple(box)))
        proposals[view] = sorted(rows, key=lambda row: (-row[0], row[1]))
    return proposals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, required=True)
    input_choice = parser.add_mutually_exclusive_group(required=True)
    input_choice.add_argument('--weights', type=Path, help='Official YOLOX-M ONNX checkpoint.')
    input_choice.add_argument('--proposals', type=Path, help='Original, Gaussian and gamma proposal JSON.')
    parser.add_argument('--output', type=Path, required=True, help='A new directory for generated files.')
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory.")

    try:
        with Image.open(args.image) as raw:
            image = ImageOps.exif_transpose(raw).convert('RGB')
        if args.proposals:
            proposals = load_proposals(args.proposals, image.size)
        else:
            predict = yolox_detector(args.weights, min_score=MIN_SCORE)
            proposals = {view: predict(pixels) for view, pixels in
                         transformed_views(np.asarray(image))}
        detections = {
            mode: [{'score': score, 'xyxy': box} for score, box in rows]
            for mode, rows in selected_boxes(proposals).items()
        }
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))

    preview = image.copy()
    draw = ImageDraw.Draw(preview)
    for row in detections['shape_filtered']:
        x0, y0, x1, y1 = row['xyxy']
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline='#ff8a2a',
                       width=max(2, round(max(image.size) / 400)))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'detections.json').write_text(
        json.dumps({'size': image.size, **detections}, indent=2) + '\n'
    )
    preview.save(args.output / 'preview.png')


if __name__ == '__main__':
    main()
