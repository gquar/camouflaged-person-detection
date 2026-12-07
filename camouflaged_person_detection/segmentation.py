"""Recover a silhouette from an image and a supplied bounding box."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps


SEED, ITERATIONS, LONG_EDGE = 488, 5, 1200
THRESHOLD = 128
EDGE_TOLERANCE = 2
CUTS = np.array([0., .24, .64, 1.])
CENTERS = (CUTS[1:] + CUTS[:-1]) / 2
SHIFTS = (-.06, -.03, 0., .03, .06)
WIDTH_SCALES = (.86, .93, 1., 1.07)
VERTICAL_SHIFTS = (-.04, 0., .04)
PASSES = 2
BOUNDED_SHIFTS = (-.04, -.02, 0., .02, .04)
BOUNDED_WIDTH_SCALES = (.95, 1., 1.05)
BOUNDED_VERTICAL_SHIFTS = (-.02, 0., .02)
ASPECT_BUDGET = .10


def load_mask(path, size, *, require_foreground=False):
    with Image.open(path) as raw:
        if raw.format != "PNG" or raw.size != size:
            raise ValueError(f"{path} must be a PNG at the oriented image size {size}.")
        rgba = np.asarray(raw.convert("RGBA"))
    gray = rgba[:, :, 0]
    if np.any(rgba[:, :, 3] != 255) or np.any(rgba[:, :, 1:3] != gray[:, :, None]):
        raise ValueError(f"{path} must contain only opaque grayscale pixels.")
    mask = gray >= THRESHOLD
    if require_foreground and not mask.any():
        raise ValueError(f"{path} has no foreground after thresholding.")
    return mask


def fill_holes(mask):
    bounds = Image.fromarray(mask).getbbox()
    if bounds is None:
        return mask.copy()
    x0, y0, x1, y1 = bounds
    # Background connected to the border can escape via the one-pixel padding.
    crop = mask[y0:y1, x0:x1].astype(np.uint8)
    padded = Image.fromarray(np.pad(crop, 1)).copy()
    ImageDraw.floodfill(padded, (0, 0), 2)
    result = mask.copy()
    result[y0:y1, x0:x1] = np.asarray(padded)[1:-1, 1:-1] != 2
    return result


def working_rect(box, size, work_size):
    w, h = size
    work_w, work_h = work_size
    x0, y0, x1, y1 = box
    # Round outward in working pixels so the source rectangle stays covered.
    left, top = x0 * work_w // w, y0 * work_h // h
    right = (x1 * work_w + w - 1) // w
    bottom = (y1 * work_h + h - 1) // h
    return left, top, right - left, bottom - top


def restore_mask(mask, rectangle):
    if mask.shape != rectangle.shape:
        pixels = Image.fromarray(mask.astype(np.uint8))
        size = rectangle.shape[::-1]
        mask = np.asarray(pixels.resize(size, Image.Resampling.NEAREST)) != 0
    return mask & rectangle


def process_box(bgr, size, box, cv2):
    w, h = size
    x0, y0, x1, y1 = box
    rectangle = np.zeros((h, w), dtype=bool)
    rectangle[y0:y1, x0:x1] = True
    rect = working_rect(box, size, bgr.shape[1::-1])
    labels = np.zeros(bgr.shape[:2], dtype=np.uint8)
    bg_model = np.zeros((1, 65), dtype=np.float64)
    fg_model = np.zeros_like(bg_model)
    cv2.setRNGSeed(SEED)
    cv2.grabCut(bgr, labels, rect, bg_model, fg_model, ITERATIONS, cv2.GC_INIT_WITH_RECT)
    mask = (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)
    return rectangle, restore_mask(mask, rectangle)


def to_working(mask, size):
    if mask.shape[::-1] == size:
        return mask.copy()
    return np.asarray(Image.fromarray(mask).resize(size, Image.Resampling.NEAREST))


def morph(mask, filter_type, radius=1):
    image = Image.fromarray(mask.astype(np.uint8) * 255)
    return np.asarray(image.filter(filter_type(2 * radius + 1))) != 0


def local_mean(image, radius):
    padded = np.pad(image, radius, mode="edge")
    sums = np.pad(padded, ((1, 0), (1, 0))).cumsum(0, dtype=np.float64).cumsum(1)
    side = 2 * radius + 1
    return (sums[side:, side:] - sums[:-side, side:]
            - sums[side:, :-side] + sums[:-side, :-side]) / side**2


def luminance(bgr):
    return bgr @ np.array([.114, .587, .299], dtype=np.float32)


def gray_gradient(image):
    gray = luminance(image)
    return np.gradient(local_mean(gray, 1))


def oriented_support(image):
    """At each pixel, retain nearby edges with a compatible normal direction."""
    dy, dx = gray_gradient(image)
    magnitude = np.hypot(dx, dy)
    unit = max(1., float(np.quantile(magnitude, .85)))
    maps = []
    for angle in np.arange(4) * np.pi / 4:
        projected = np.abs(dx * np.cos(angle) + dy * np.sin(angle))
        response = projected**2 / np.maximum(magnitude * unit, 1e-6)
        pixels = Image.fromarray(np.rint(255 * np.minimum(1, response)).astype(np.uint8))
        maps.append(np.asarray(pixels.filter(ImageFilter.MaxFilter(2 * EDGE_TOLERANCE + 1))))
    return np.stack(maps) / 255


def soft_mask(mask, radius):
    return np.asarray(Image.fromarray(mask.astype(np.uint8) * 255)
                      .filter(ImageFilter.GaussianBlur(radius))) / 255


def warp(prototype, x_controls, width_controls, y_shifts, horizontal_coordinates=None):
    """Apply an invertible row warp. Adjacent parts share a continuous mapping."""
    height, width = prototype.shape
    rows = (np.arange(height) + .5) / height
    desired = CUTS + np.array((0., *y_shifts, 0.))
    source_rows = np.interp(rows, desired, CUTS)
    original_y = np.minimum(height - 1, (source_rows * height).astype(int))
    shifts = np.interp(source_rows, CENTERS, x_controls)
    widths = np.interp(source_rows, CENTERS, width_controls)
    u = ((np.arange(width) + .5) / width if horizontal_coordinates is None
         else horizontal_coordinates)
    source_u = .5 + (u[None, :] - .5 - shifts[:, None]) / widths[:, None]
    original_x = (source_u * width).astype(int)
    valid = (source_u >= 0) & (source_u < 1)
    mask = prototype[original_y[:, None], np.clip(original_x, 0, width - 1)] & valid
    return mask, source_rows


def connected(mask):
    y, x = np.nonzero(mask)
    if not len(x):
        return False
    pixels = Image.fromarray(mask.astype(np.uint8) * 255).copy()
    ImageDraw.floodfill(pixels, (int(x[0]), int(y[0])), 128)
    return not np.any(np.asarray(pixels) == 255)


def align_parts(image, base, prototype, *, shifts=SHIFTS, width_scales=WIDTH_SCALES,
                vertical_shifts=VERTICAL_SHIFTS, change_penalty=0., frame=None,
                aspect_budget=None):
    edges = oriented_support(image)
    base_count = np.count_nonzero(base)
    centered = prototype
    if frame is not None:
        left, top, width, height = frame
        # Sample beyond the box so candidates that would clip are rejected.
        halo = int(np.ceil(width * (max(map(abs, shifts)) + (max(width_scales) - 1) / 2))) + 1
        box_width = base.shape[1]
        coordinates = (np.arange(-halo, box_width + halo) + .5 - left) / width
        centered = np.zeros_like(base)
        centered[top:top + height, left:left + width] = prototype
        initial_aspect = mask_aspect(centered)

    def evaluate(x, widths, vertical):
        if frame is None:
            shape, source_rows = warp(prototype, x, widths, vertical)
        else:
            local, local_rows = warp(prototype, x, widths, vertical, coordinates)
            if local[:, :halo].any() or local[:, -halo:].any():
                return None
            shape = np.zeros_like(base)
            source_rows = np.zeros(base.shape[0])
            shape[top:top + height] = local[:, halo:-halo]
            source_rows[top:top + height] = local_rows
            if aspect_budget is not None and shape.any() and (
                abs(mask_aspect(shape) / initial_aspect - 1) > aspect_budget
            ):
                return None
        padded = np.pad(shape, 2)
        boundary = shape & ~morph(padded, ImageFilter.MinFilter)[2:-2, 2:-2]
        iy, ix = np.nonzero(boundary)
        if not len(iy) or not connected(shape):
            return None
        dy, dx = np.gradient(soft_mask(padded, 1))
        theta = np.arctan2(dy[iy + 2, ix + 2], dx[iy + 2, ix + 2])
        directions = np.rint(theta / (np.pi / 4)).astype(int) % 4
        samples = edges[directions, iy, ix]
        sections = np.searchsorted(CUTS[1:-1], source_rows[iy], side="right")
        band_edges = [float(samples[sections == band].mean()) if np.any(sections == band)
                      else 0. for band in range(3)]
        overlap = 2 * np.count_nonzero(base & shape) / (base_count + np.count_nonzero(shape))
        displacement = float(np.mean(np.abs(x)) + np.mean(np.abs(np.asarray(widths) - 1))
                             + np.mean(np.abs(vertical)))
        # Equal edge weights per body region prevent a long torso perimeter from
        # overwhelming the head and shoe evidence.
        score = .72 * np.mean(band_edges) + .28 * overlap - .30 * displacement
        if change_penalty:
            score -= change_penalty * np.count_nonzero(shape ^ centered) / np.count_nonzero(centered)
        return float(score), shape, band_edges, float(overlap)

    state = [[0., 0., 0.], [1., 1., 1.], [0., 0.]]
    result = evaluate(*state)
    if result is None:
        raise ValueError("Transferred prototype must form one connected foreground component.")
    first_score = result[0]
    for _ in range(PASSES):
        for band in range(3):
            best_parameters = state
            for shift, width in product(shifts, width_scales):
                candidate = [part.copy() for part in state]
                candidate[0][band], candidate[1][band] = shift, width
                tested = evaluate(*candidate)
                if tested is not None and tested[0] > result[0] + 1e-10:
                    result, best_parameters = tested, candidate
            state = best_parameters
        for boundary in range(2):
            best_parameters = state
            for shift in vertical_shifts:
                candidate = [part.copy() for part in state]
                candidate[2][boundary] = shift
                tested = evaluate(*candidate)
                if tested is not None and tested[0] > result[0] + 1e-10:
                    result, best_parameters = tested, candidate
            state = best_parameters
    score, mask, band_scores, dice = result
    return mask, dict(centered_alignment_score=first_score, fitted_alignment_score=score,
                      x_shifts=state[0], width_scales=state[1], vertical_shifts=state[2],
                      per_part_edge_support=band_scores, grabcut_dice=dice)


def mask_aspect(mask):
    x0, y0, x1, y1 = Image.fromarray(mask).getbbox()
    return (x1 - x0) / (y1 - y0)


def centered_fit(donor, shape):
    box_h, box_w = shape
    donor_h, donor_w = donor.shape
    scale = min(box_w / donor_w, box_h / donor_h)
    width, height = max(1, round(scale * donor_w)), max(1, round(scale * donor_h))
    left, top = (box_w - width) // 2, (box_h - height) // 2
    local = to_working(donor, (width, height))
    centered = np.zeros(shape, dtype=bool)
    centered[top:top + height, left:left + width] = local
    return centered, local, (left, top, width, height), scale


def segment(image, box, method, donor, cv2):
    """Return a source-size boolean silhouette for an exclusive xyxy box."""
    width, height = image.size
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError('The supplied box must have positive area within the image.')
    if box == (0, 0, width, height):
        raise ValueError('Leave some background outside the box for GrabCut.')
    scale = min(1., LONG_EDGE / max(image.size))
    size = tuple(max(1, round(length * scale)) for length in image.size)
    work = image if image.size == size else image.resize(size, Image.Resampling.LANCZOS)
    bgr = np.ascontiguousarray(np.asarray(work)[:, :, ::-1])
    x, y, w, h = working_rect(box, image.size, size)
    if w < 2 or h < 2 or (w, h) == size:
        raise ValueError('The box must retain foreground and background at the working resolution.')
    rectangle, base = process_box(bgr, image.size, box, cv2)
    if method == 'grabcut':
        return base
    if donor is None:
        raise ValueError('Provide a donor mask from a different image for pose transfer.')

    crop = np.s_[y:y + h, x:x + w]
    initial = to_working(base, size)[crop]
    if method == 'bounded':
        _, local, frame, _ = centered_fit(donor, initial.shape)
        fitted, _ = align_parts(
            bgr[crop], initial, fill_holes(local), frame=frame, shifts=BOUNDED_SHIFTS,
            width_scales=BOUNDED_WIDTH_SCALES, vertical_shifts=BOUNDED_VERTICAL_SHIFTS,
            aspect_budget=ASPECT_BUDGET,
        )
    else:
        fitted = to_working(donor, (w, h))
        if method == 'part-fit':
            fitted, _ = align_parts(bgr[crop], initial, fill_holes(fitted))
    full_mask = np.zeros(bgr.shape[:2], dtype=bool)
    full_mask[crop] = fitted
    return restore_mask(full_mask, rectangle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--box', type=int, nargs=4, required=True,
                        metavar=('X0', 'Y0', 'X1', 'Y1'))
    parser.add_argument('--method', choices=('grabcut', 'stretch', 'part-fit', 'bounded'),
                        default='grabcut')
    parser.add_argument('--donor-mask', type=Path, help='Opaque grayscale donor PNG.')
    parser.add_argument('--output', type=Path, required=True, help='A new directory for generated files.')
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory.")

    import cv2

    cv2.setNumThreads(1)
    try:
        with Image.open(args.image) as raw:
            image = ImageOps.exif_transpose(raw).convert('RGB')
        donor = None
        if args.donor_mask:
            with Image.open(args.donor_mask) as source:
                donor_size = source.size
            mask = Image.fromarray(load_mask(args.donor_mask, donor_size, require_foreground=True))
            donor = np.asarray(mask.crop(mask.getbbox()))
        mask = segment(image, tuple(args.box), args.method, donor, cv2)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    args.output.mkdir(parents=True, exist_ok=False)
    Image.fromarray(mask.astype(np.uint8) * 255).save(args.output / 'mask.png')
    alpha = Image.fromarray((mask * 150).astype(np.uint8))
    preview = Image.composite(Image.new('RGB', image.size, '#ff4049'), image, alpha)
    x0, y0, x1, y1 = args.box
    ImageDraw.Draw(preview).rectangle((x0, y0, x1 - 1, y1 - 1), outline='#ffdf29', width=3)
    preview.save(args.output / 'preview.png')


if __name__ == '__main__':
    main()
