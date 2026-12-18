---
layout: '../../layouts/Post.astro'
title: 'Animation Inbetweening: Cross-Fade vs. Optical-Flow Warp'
description: 'Two classical ways to synthesize the drawing between two key drawings, run on a synthetic character. PSNR against the true middle drawing and the estimated shift show the effect of travel distance and texture.'
date: '2025-03-10'
updatedDate: '2026-12-19'
tags: ['animation', 'computer-vision', 'python']
---

Inbetweening is the job of drawing the frames that go between two key drawings. Automating it has the same form as video frame interpolation: the input is the drawing before and the drawing after, and the output is the drawing between them.

This post runs the two simplest methods. One is a cross-fade, which averages the pixels of the two drawings. The other is a flow warp, which estimates optical flow, moves each drawing halfway, and blends the two. Neither needs training and both run with OpenCV alone. Measuring the conditions under which they fail shows what learned interpolation models are built to solve.

The full code is [inbetween.py](/inbetweening/inbetween.py). The numbers below come from [output.txt](/inbetweening/output.txt), produced with OpenCV 5.1.0 and NumPy 2.5.5, and the same values are in [metrics.json](/inbetweening/metrics.json).

## Experiment design

The character is drawn by code, so that the size of the motion can be set to any value and the true middle drawing is available. It is a 256×256 image of three shapes with dark outlines: a head (circle), a body (ellipse), and an arm (line).

`render(t, shift, textured)` returns the drawing at time `t`. Between the two keys the character moves `shift` pixels to the right, and the arm rotates 2 degrees per pixel of travel, up to 120 degrees. `t = 0` and `t = 1` are the key drawings and `t = 0.5` is the ground truth.

```python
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
```

With `textured=True` the fills are multiplied by a noise pattern. The pattern follows the horizontal travel of the character and does not follow the rotation of the arm. This condition is there to compare motion estimation on uniform fills and on fills with texture.

The travel distance takes five values: 4, 8, 16, 32, and 64 pixels. The body is 58 pixels wide including its outline. At 64 pixels, therefore, the head and body of the two key drawings do not overlap.

## Two methods

### Cross-fade

```python
def crossfade(a, b):
    return ((a.astype(np.float32) + b.astype(np.float32)) / 2).round().astype(np.uint8)
```

No motion is estimated. Any part that sits at a different position in the two drawings appears twice at half strength.

### Flow warp

```python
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
```

`cv2.calcOpticalFlowFarneback` is a dense optical flow function that estimates a motion vector for every pixel. The flow is estimated twice, from key 1 to key 2 and from key 2 to key 1. Each key drawing is then moved by half of its estimated motion, and the two results are averaged.

The implementation contains one approximation. `remap` reads the flow value at each pixel coordinate of the output image, and that value was estimated at the same coordinate of the key drawing. It is correct only where a pixel of the middle drawing and the pixel at the same coordinate of the key drawing belong to the same object. The larger the motion, the more pixels fall outside this condition.

### Evaluation

```python
def psnr(prediction, truth):
    mse = np.mean((prediction.astype(np.float64) - truth.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * math.log10(255 ** 2 / mse)
```

PSNR is the mean squared error against the ground truth converted to decibels, and higher means closer. Both methods have almost no error on the white background, so the differences in the numbers come from the pixels around the character.

The estimated shift is recorded as well. It is the median horizontal component of the estimated flow inside the character region of key 1. When the estimate is right it equals `shift`.

## Results

```text
PSNR in dB against the true middle drawing (higher is closer).
est. shift = median horizontal flow inside the character of key 1, in pixels.
shift      fill  crossfade  flow warp  est. shift
    4      flat      22.48      35.44         4.0
    4  textured      23.01      36.64         4.0
    8      flat      19.64      25.76         8.0
    8  textured      19.83      29.18         8.0
   16      flat      18.21      24.06        15.1
   16  textured      17.97      23.70        16.0
   32      flat      17.03      19.77        25.9
   32  textured      16.46      20.70        32.0
   64      flat      15.70      14.56       -40.0
   64  textured      14.68      13.09       -42.4
wrote metrics.json and comparison.png
```

At 4 pixels the flow warp is about 13 dB above the cross-fade. The gap shrinks as the travel grows, to 2.7 to 4.2 dB at 32 pixels, and at 64 pixels the flow warp is 1.1 to 1.6 dB below the cross-fade.

![Two key drawings, the true middle drawing, the cross-fade result, and the flow warp result side by side](/inbetweening/comparison.png)

The rows are, from the top, 8 pixels flat, 8 pixels textured, 64 pixels flat, and 64 pixels textured. The columns are, from the left, key 1, key 2, true middle, cross-fade, and flow warp.

### Small travel

In the flow warp result at 8 pixels, the head and body are drawn once, at the same position as in the true middle drawing. The estimated shift is 8.0. The arm appears doubled. The head and body only translate, while the arm rotates 16 degrees as it moves and is a thin shape 16 pixels wide.

### Large travel

At 64 pixels the estimated shift is −40.0 and −42.4. The real travel is +64, so the direction is reversed. In the image warped with this flow, a partly cut copy of the character remains at each key position, and the character is not drawn once in the middle as in the ground truth. The cross-fade also shows the character twice, but the shapes are intact, which gives it the higher PSNR.

### The effect of texture

The estimated shift is more accurate with texture. At 16 pixels it is 15.1 for flat fills and 16.0 for textured fills, and at 32 pixels it is 25.9 and 32.0. Inside a flat fill, the pixel values are the same whichever way the region is moved. The information that can fix the flow exists only near the outlines.

In PSNR the effect of texture is not consistent. The textured version is 3.4 dB higher at 8 pixels and 0.9 dB higher at 32 pixels, and 0.4 dB lower at 16 pixels. Inside a flat fill a misalignment produces no error, while with texture the same misalignment produces error inside the fill. The PSNR values of the two conditions cannot be compared with each other directly, and the effect of texture has to be read from the estimated shift.

## The same problem as stated in papers

[Deep Animation Video Interpolation in the Wild](https://arxiv.org/abs/2104.02495) by Li Siyao et al. (CVPR 2021) gives two reasons why interpolating animation frames is hard. The first is that cartoons consist of lines and smooth color pieces without texture, which makes accurate motion estimation difficult. The second is that exaggerated expression produces non-linear and extremely large motion. The paper proposes AnimeInterp, made of two modules that address these in turn, Segment-Guided Matching and Recurrent Flow Refinement, and builds ATD-12K, a dataset of 12,000 frame triplets.

The texture condition and the travel condition of the experiment above confirm these two points at a small scale. On flat fills the estimated shift was smaller than the real travel, and at 64 pixels the estimate failed.

[ToonCrafter: Generative Cartoon Interpolation](https://arxiv.org/abs/2405.17933) by Xing et al. (2024) takes a different approach. It regards correspondence-based methods, which find matching points and move pixels, as poorly suited to large non-linear motion and occlusion. It generates the intermediate frames by adapting the motion priors of a video generation model trained on live-action video to cartoons. The components the paper proposes are toon rectification learning, a dual-reference-based 3D decoder, and a sketch encoder that lets the user control the result with sketches.

Neither model was run for this post. The descriptions above are the content of each paper's abstract.

## What this experiment does not cover

- There is one character made of three shapes, on a white background.
- The motion is translation and rotation only. Between real key drawings the shapes change, and parts that were hidden come into view.
- Only one Farneback setting was used, `levels=6` and `winsize=21`. Other settings give other numbers.
- PSNR is an average of pixel errors. Quality differences such as blurred lines were not measured separately.

## Running it

```bash
pip install numpy opencv-python
python inbetween.py
```

The script writes `metrics.json` and `comparison.png` to its own folder. Two changes are worth trying.

1. Put 40, 48, and 56 into `SHIFTS` to find the distance between 32 and 64 at which the estimated shift starts to go wrong.
2. Change `winsize` and `levels` in `flow_warp()` and see whether the estimated shift at 64 pixels changes.

## References

- Li Siyao et al., [Deep Animation Video Interpolation in the Wild](https://arxiv.org/abs/2104.02495), CVPR 2021.
- Jinbo Xing et al., [ToonCrafter: Generative Cartoon Interpolation](https://arxiv.org/abs/2405.17933), 2024.
- Gunnar Farnebäck, Two-Frame Motion Estimation Based on Polynomial Expansion, SCIA 2003. This is the algorithm that `calcOpticalFlowFarneback` implements.
