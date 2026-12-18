---
layout: '../../layouts/Post.astro'
title: '애니메이션 인비트위닝: 크로스페이드와 광학 흐름 워프 비교'
description: '키 그림 두 장에서 가운데 그림을 만드는 고전적 방법 두 가지를 합성 캐릭터로 실행하고, 정답 그림과의 PSNR과 추정 이동량으로 이동 거리와 질감의 영향을 측정합니다.'
date: '2025-03-10'
updatedDate: '2026-12-19'
tags: ['animation', 'computer-vision', 'python']
---

인비트위닝(inbetweening)은 키 그림 두 장 사이에 들어갈 그림을 그리는 작업입니다. 이 작업을 자동화하는 문제는 비디오 프레임 보간과 형태가 같습니다. 입력은 앞뒤 그림 두 장이고 출력은 그 사이의 그림입니다.

이 글은 가장 단순한 방법 두 가지를 실행합니다. 하나는 두 그림의 픽셀을 평균하는 크로스페이드이고, 다른 하나는 광학 흐름(optical flow)을 추정해 두 그림을 절반씩 옮긴 뒤 합치는 흐름 워프입니다. 둘 다 학습 없이 OpenCV만으로 실행됩니다. 두 방법이 틀리는 조건을 측정하면 학습 기반 보간 모델이 풀려는 문제가 무엇인지 확인할 수 있습니다.

전체 코드는 [inbetween.py](/inbetweening/inbetween.py)입니다. 아래 수치는 OpenCV 5.1.0, NumPy 2.5.5에서 실행한 [output.txt](/inbetweening/output.txt)의 값이고, 같은 값이 [metrics.json](/inbetweening/metrics.json)에 들어 있습니다.

## 실험 설계

움직임의 크기를 원하는 값으로 정하고 가운데 그림의 정답을 얻으려고 캐릭터를 코드로 그렸습니다. 머리(원), 몸통(타원), 팔(선) 세 도형에 어두운 외곽선을 두른 256×256 그림입니다.

`render(t, shift, textured)`는 시간 `t`의 그림을 돌려줍니다. 캐릭터는 두 키 그림 사이에 오른쪽으로 `shift`픽셀 이동하고, 팔은 이동 1픽셀마다 2도씩, 최대 120도까지 회전합니다. `t = 0`과 `t = 1`이 키 그림이고 `t = 0.5`가 정답입니다.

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

`textured=True`이면 색 면에 잡음 무늬를 곱합니다. 무늬는 캐릭터의 수평 이동을 따라가고 팔의 회전은 따라가지 않습니다. 색이 균일한 면과 질감이 있는 면에서 움직임 추정이 어떻게 달라지는지 보려고 넣은 조건입니다.

이동 거리는 4, 8, 16, 32, 64픽셀 다섯 가지입니다. 몸통의 폭은 외곽선을 포함해 58픽셀입니다. 그래서 64픽셀 조건에서는 두 키 그림의 머리와 몸통이 서로 겹치지 않습니다.

## 두 가지 방법

### 크로스페이드

```python
def crossfade(a, b):
    return ((a.astype(np.float32) + b.astype(np.float32)) / 2).round().astype(np.uint8)
```

움직임을 추정하지 않습니다. 두 그림에서 위치가 다른 부분은 절반의 농도로 두 번 나타납니다.

### 흐름 워프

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

`cv2.calcOpticalFlowFarneback`은 픽셀마다 이동 벡터를 추정하는 밀집 광학 흐름 함수입니다. 키 1에서 키 2 방향, 키 2에서 키 1 방향으로 두 번 추정한 뒤, 각 키 그림을 추정된 이동의 절반만큼 옮기고 평균합니다.

이 구현에는 근사가 하나 있습니다. `remap`은 출력 그림의 각 픽셀 좌표에서 흐름 값을 읽는데, 그 값은 키 그림의 같은 좌표에서 추정한 것입니다. 가운데 그림의 한 픽셀과 키 그림의 같은 좌표 픽셀이 같은 물체에 속할 때만 맞습니다. 이동이 클수록 이 조건에서 벗어나는 픽셀이 늘어납니다.

### 평가

```python
def psnr(prediction, truth):
    mse = np.mean((prediction.astype(np.float64) - truth.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * math.log10(255 ** 2 / mse)
```

PSNR은 정답과의 평균제곱오차를 데시벨로 바꾼 값이고, 높을수록 정답에 가깝습니다. 흰 배경에서는 두 방법 모두 오차가 거의 없으므로 수치의 차이는 캐릭터 주변 픽셀에서 나옵니다.

추정 이동량도 함께 기록합니다. 키 1의 캐릭터 영역에서 추정된 흐름의 수평 성분 중앙값입니다. 추정이 맞으면 `shift`와 같은 값이 나옵니다.

## 결과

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

4픽셀에서는 흐름 워프가 크로스페이드보다 약 13 dB 높습니다. 차이는 이동이 커질수록 줄어 32픽셀에서는 2.7 dB(단색)와 4.2 dB(질감)가 됩니다. 64픽셀에서는 흐름 워프가 단색에서 1.1 dB, 질감에서 1.6 dB 낮습니다.

![키 그림 두 장, 정답, 크로스페이드 결과, 흐름 워프 결과를 나란히 놓은 그림](/inbetweening/comparison.png)

행은 위에서부터 8픽셀 단색, 8픽셀 질감, 64픽셀 단색, 64픽셀 질감입니다. 열은 왼쪽부터 키 1, 키 2, 정답, 크로스페이드, 흐름 워프입니다.

### 이동이 작을 때

8픽셀 조건의 흐름 워프 결과에서 머리와 몸통은 정답과 같은 위치에 한 번만 그려집니다. 추정 이동량도 8.0입니다. 팔은 두 겹으로 나타납니다. 머리와 몸통은 평행 이동만 하지만, 팔은 이동하면서 16도 회전하고 폭이 16픽셀인 가는 도형입니다.

### 이동이 클 때

64픽셀 조건의 추정 이동량은 −40.0과 −42.4입니다. 실제 이동은 +64이므로 방향이 반대입니다. 이 흐름으로 옮긴 결과에서는 캐릭터가 두 키 그림의 위치에 각각 일부가 잘린 모양으로 남고, 정답처럼 가운데에 한 번 그려지지 않습니다. 크로스페이드 결과도 캐릭터가 두 번 나타나는 것은 같지만 도형의 모양이 그대로여서 PSNR이 더 높습니다.

### 질감의 영향

추정 이동량은 질감이 있을 때 더 정확합니다. 16픽셀에서 단색은 15.1, 질감은 16.0이고, 32픽셀에서 단색은 25.9, 질감은 32.0입니다. 단색 면의 안쪽은 어느 방향으로 옮겨도 픽셀 값이 같습니다. 흐름을 정할 수 있는 정보가 외곽선 근처에만 있습니다.

PSNR에서는 질감의 효과가 일정하지 않습니다. 질감 쪽이 8픽셀에서 3.4 dB, 32픽셀에서 0.9 dB 높고, 16픽셀에서는 0.4 dB 낮습니다. 단색 면의 안쪽은 정렬이 어긋나도 오차가 생기지 않는데, 질감이 있으면 같은 크기의 어긋남에서도 면 안쪽에 오차가 생깁니다. 두 조건의 PSNR은 서로 직접 비교할 수 없고, 질감의 효과는 추정 이동량에서 확인해야 합니다.

## 논문이 정리한 같은 문제

Li Siyao 등의 [Deep Animation Video Interpolation in the Wild](https://arxiv.org/abs/2104.02495)(CVPR 2021)는 애니메이션 프레임 보간이 어려운 이유를 두 가지로 듭니다. 첫 번째는 만화 그림이 선과 매끄러운 색 면으로 이루어져 질감이 없고, 그래서 움직임을 정확히 추정하기 어렵다는 점입니다. 두 번째는 과장된 표현 때문에 움직임이 비선형이고 매우 크다는 점입니다. 논문은 각각에 대응하는 Segment-Guided Matching과 Recurrent Flow Refinement 두 모듈로 된 AnimeInterp를 제안하고, 연속한 세 프레임 묶음 12,000개로 된 데이터셋 ATD-12K를 만들었습니다.

위 실험의 질감 조건과 이동 거리 조건은 이 두 가지를 작은 규모로 확인한 것입니다. 단색 면에서는 추정 이동량이 실제보다 작았고, 64픽셀에서는 추정이 실패했습니다.

Xing 등의 [ToonCrafter: Generative Cartoon Interpolation](https://arxiv.org/abs/2405.17933)(2024)은 접근이 다릅니다. 대응점을 찾아 픽셀을 옮기는 방식은 큰 비선형 움직임과 가려짐을 다루기 어렵다고 보고, 실사 영상으로 학습한 비디오 생성 모델의 움직임 사전 지식을 만화에 맞게 조정해 중간 프레임을 생성합니다. 논문이 제안하는 구성 요소는 toon rectification learning, dual-reference-based 3D decoder, 그리고 사용자가 스케치로 결과를 제어하는 sketch encoder입니다.

두 모델은 이 글에서 실행하지 않았습니다. 위 설명은 각 논문 초록의 내용입니다.

## 이 실험이 다루지 않는 것

- 캐릭터는 도형 세 개로 된 한 가지이고 배경은 흰색입니다.
- 움직임은 평행 이동과 회전뿐입니다. 실제 키 그림 사이에서는 형태가 바뀌고, 가려져 있던 부분이 새로 드러납니다.
- Farneback 설정은 `levels=6`, `winsize=21` 한 가지만 썼습니다. 설정을 바꾸면 수치가 달라집니다.
- PSNR은 픽셀 오차의 평균입니다. 선이 흐려졌는지 같은 품질 차이는 따로 재지 않았습니다.

## 직접 실행하기

```bash
pip install numpy opencv-python
python inbetween.py
```

실행하면 같은 폴더에 `metrics.json`과 `comparison.png`를 씁니다. 바꿔서 확인해 볼 만한 것이 두 가지 있습니다.

1. `SHIFTS`에 40, 48, 56을 넣어 32와 64 사이의 어느 거리에서 추정 이동량이 틀리기 시작하는지 찾습니다.
2. `flow_warp()`의 `winsize`와 `levels`를 바꿔 64픽셀 조건의 추정 이동량이 달라지는지 봅니다.

## 참고 자료

- Li Siyao et al., [Deep Animation Video Interpolation in the Wild](https://arxiv.org/abs/2104.02495), CVPR 2021.
- Jinbo Xing et al., [ToonCrafter: Generative Cartoon Interpolation](https://arxiv.org/abs/2405.17933), 2024.
- Gunnar Farnebäck, Two-Frame Motion Estimation Based on Polynomial Expansion, SCIA 2003. `calcOpticalFlowFarneback`이 구현한 알고리즘입니다.
