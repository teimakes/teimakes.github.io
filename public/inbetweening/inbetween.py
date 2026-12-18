"""Inbetweening baselines on a synthetic cel-style character.

Two key drawings are rendered from a known motion, so the true middle drawing
is available. Two classical ways to synthesize it are compared against it:
a cross-fade and an optical-flow warp. Each case runs twice, once with flat
colour fills and once with a texture that moves with the character.

Run:  python inbetween.py            (needs numpy and opencv-python)
Writes metrics.json and comparison.png next to this file.
"""
import json
import math
from pathlib import Path

import cv2
import numpy as np

SIZE = 256
SHIFTS = (4, 8, 16, 32, 64)          # horizontal travel between the two keys, in pixels
OUTLINE = (40, 40, 40)
SKIN, SHIRT = (170, 200, 245), (190, 140, 70)   # BGR
NOISE = np.random.default_rng(7).random((SIZE, SIZE)).astype(np.float32)
NOISE = cv2.GaussianBlur(NOISE, (0, 0), 1.2)
NOISE = (NOISE - NOISE.min()) / (NOISE.max() - NOISE.min())


def render(t, shift, textured):
    """Draw the character at time t in [0, 1]. The arm swings 2 degrees per pixel of travel."""
    image = np.full((SIZE, SIZE, 3), 255, np.uint8)
    cx, cy = 70 + round(shift * t), 128
    angle = math.radians(-70 + min(120, 2 * shift) * t)
    shoulder = (cx + 8, cy + 2)
    hand = (round(shoulder[0] + 62 * math.cos(angle)), round(shoulder[1] + 62 * math.sin(angle)))

    for colour, grow in ((OUTLINE, 3), (SHIRT, 0)):                       # body
        cv2.ellipse(image, (cx, cy + 34), (26 + grow, 44 + grow), 0, 0, 360, colour, -1, cv2.LINE_AA)
    for colour, width in ((OUTLINE, 16), (SKIN, 10)):                      # arm
        cv2.line(image, shoulder, hand, colour, width, cv2.LINE_AA)
    for colour, grow in ((OUTLINE, 3), (SKIN, 0)):                         # head
        cv2.circle(image, (cx, cy - 36), 24 + grow, colour, -1, cv2.LINE_AA)

    if textured:
        # Multiply the fills by a noise pattern that travels with the character.
        pattern = np.roll(NOISE, round(shift * t), axis=1)
        inside = (image < 250).any(axis=2)
        shaded = image.astype(np.float32) * (0.55 + 0.45 * pattern[..., None])
        image[inside] = shaded[inside].astype(np.uint8)
    return image


def crossfade(a, b):
    return ((a.astype(np.float32) + b.astype(np.float32)) / 2).round().astype(np.uint8)


def flow_warp(a, b):
    """Estimate dense flow both ways, pull each key halfway, average the two."""
    gray_a, gray_b = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (a, b))
    settings = dict(pyr_scale=0.5, levels=6, winsize=21, iterations=5,
                    poly_n=7, poly_sigma=1.5, flags=0)
    a_to_b = cv2.calcOpticalFlowFarneback(gray_a, gray_b, None, **settings)
    b_to_a = cv2.calcOpticalFlowFarneback(gray_b, gray_a, None, **settings)
    xs, ys = np.meshgrid(np.arange(SIZE, dtype=np.float32), np.arange(SIZE, dtype=np.float32))
    # Backward warp. Assumes the flow at a pixel of the middle frame is close
    # to the flow at the same pixel of the key frame.
    half_a = cv2.remap(a, xs - 0.5 * a_to_b[..., 0], ys - 0.5 * a_to_b[..., 1],
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    half_b = cv2.remap(b, xs - 0.5 * b_to_a[..., 0], ys - 0.5 * b_to_a[..., 1],
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return crossfade(half_a, half_b), a_to_b


def psnr(prediction, truth):
    mse = np.mean((prediction.astype(np.float64) - truth.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * math.log10(255 ** 2 / mse)


def main():
    here = Path(__file__).resolve().parent
    rows, panels = [], []
    print("PSNR in dB against the true middle drawing (higher is closer).")
    print("est. shift = median horizontal flow inside the character of key 1, in pixels.")
    print(f"{'shift':>5} {'fill':>9} {'crossfade':>10} {'flow warp':>10} {'est. shift':>11}")
    for shift in SHIFTS:
        for textured in (False, True):
            first, middle, last = (render(t, shift, textured) for t in (0.0, 0.5, 1.0))
            faded = crossfade(first, last)
            warped, flow = flow_warp(first, last)
            character = (first < 250).any(axis=2)
            row = {"shift_px": shift, "fill": "textured" if textured else "flat",
                   "crossfade_psnr": round(psnr(faded, middle), 2),
                   "flow_warp_psnr": round(psnr(warped, middle), 2),
                   "estimated_shift_px": round(float(np.median(flow[..., 0][character])), 1)}
            rows.append(row)
            print(f"{shift:>5} {row['fill']:>9} {row['crossfade_psnr']:>10.2f} "
                  f"{row['flow_warp_psnr']:>10.2f} {row['estimated_shift_px']:>11.1f}")
            if shift in (8, 64):
                panels.append(np.hstack([first, last, middle, faded, warped]))

    (here / "metrics.json").write_text(json.dumps(
        {"opencv": cv2.__version__, "numpy": np.__version__, "size": SIZE, "rows": rows}, indent=2))
    sheet = np.vstack(panels)
    for i, label in enumerate(("key 1", "key 2", "true middle", "cross-fade", "flow warp")):
        cv2.putText(sheet, label, (i * SIZE + 8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(here / "comparison.png"), sheet)
    print("wrote metrics.json and comparison.png")


if __name__ == "__main__":
    main()
