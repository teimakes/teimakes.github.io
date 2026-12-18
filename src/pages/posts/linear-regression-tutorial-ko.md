---
layout: '../../layouts/Post.astro'
title: "선형 회귀 튜토리얼: 데이터에서 적합까지"
description: "scikit-learn, 정규방정식, 직접 구현한 경사 하강법으로 같은 직선을 구하고, 표본 80개로 추정한 기울기가 참값에서 얼마나 벗어날 수 있는지 측정합니다."
date: "2025-04-05"
updatedDate: "2026-12-19"
tags: ["tutorial", "machine-learning", "notebook"]
---
이 글은 합성 데이터에 직선을 맞추는 계산을 세 가지 방법으로 실행합니다. scikit-learn, NumPy로 푸는 정규방정식, 직접 작성한 경사 하강법입니다. 데이터를 만든 직선을 알고 있으므로 추정값을 참값인 절편 4, 기울기 3과 바로 비교할 수 있습니다.

후반부에서는 다른 질문을 다룹니다. 표본 80개로 맞춘 직선은 정확히 4와 3을 돌려주지 않습니다. 그 차이가 어느 정도까지 나올 수 있는지를 표준오차 공식으로 계산하고, 데이터를 2,000번 새로 만들어 다시 맞춘 결과로 그 공식을 확인합니다.

이 글의 수치와 그림은 모두 [노트북](https://github.com/teimakes/teimakes.github.io/blob/main/notebooks/linear-regression-tutorial.ipynb)을 처음부터 끝까지 실행한 출력입니다. 영문판과 같은 노트북을 쓰기 때문에 출력과 그림의 글자는 영어입니다.

## 데이터 생성하기

데이터는 `y = 4 + 3x + 잡음`을 따릅니다. `x`는 [0, 2) 구간의 균등분포에서 뽑고, 잡음은 표준편차 0.8인 정규분포에서 뽑습니다. 100개 중 80개로 직선을 맞추고 20개는 평가용으로 남깁니다.


```python
import numpy as np
import scipy
import sklearn
import matplotlib
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

print('numpy', np.__version__, '| scikit-learn', sklearn.__version__,
      '| scipy', scipy.__version__, '| matplotlib', matplotlib.__version__)

rng = np.random.RandomState(42)
X = 2 * rng.rand(100, 1)
y = 4 + 3 * X.ravel() + rng.randn(100) * 0.8

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f'Train samples: {len(X_train)}, Test samples: {len(X_test)}')
```

    numpy 2.5.5 | scikit-learn 1.10.0 | scipy 1.18.1 | matplotlib 3.11.2
    Train samples: 80, Test samples: 20
    

## scikit-learn으로 맞추기

`LinearRegression`은 최소제곱법으로 직선을 구합니다. 이 예제에서는 조정할 하이퍼파라미터가 없습니다.


```python
model = LinearRegression()
model.fit(X_train, y_train)

print(f'Intercept: {model.intercept_:.3f}')
print(f'Slope: {model.coef_[0]:.3f}')
print(f'R² score on test set: {model.score(X_test, y_test):.3f}')
```

    Intercept: 4.114
    Slope: 2.839
    R² score on test set: 0.874
    

결과는 4.114와 2.839이고, 4와 3이 아닙니다. 기울기는 0.161만큼 다릅니다. 이 차이가 큰지 판단하기 전에, 다음 두 절에서 scikit-learn 없이 같은 두 숫자를 다시 구해 `fit()`이 무엇을 계산했는지 확인합니다.

## 정규방정식

`x` 열 옆에 1로 채운 열을 붙인 행렬을 `A`라고 합시다. 직선 하나는 벡터 `b = [절편, 기울기]`로 나타낼 수 있고, 그 직선의 예측값은 `A @ b`입니다. 최소제곱법은 오차 제곱합 `‖Ab − y‖²`가 가장 작은 `b`를 고릅니다.

이 제곱합을 `b`로 미분한 값을 0으로 두면 미지수가 두 개인 연립방정식이 나옵니다.

```text
AᵀA b = Aᵀy
```

특성이 하나일 때 `AᵀA`는 2×2 행렬이고, 표본 수, `x`의 합, `x²`의 합이 들어 있습니다.


```python
A = np.column_stack([np.ones(len(X_train)), X_train.ravel()])
print('AᵀA =')
print(A.T @ A)

beta = np.linalg.solve(A.T @ A, A.T @ y_train)
print('normal equation:', beta)
print('largest difference from scikit-learn:',
      np.abs(beta - [model.intercept_, model.coef_[0]]).max())
```

    AᵀA =
    [[80.         74.89576987]
     [74.89576987 97.2586427 ]]
    normal equation: [4.11433066 2.83945893]
    largest difference from scikit-learn: 1.199040866595169e-14
    

두 결과의 차이는 약 1e-14이고, 부동소수점 반올림 수준입니다.

코드는 `inv(A.T @ A)`를 구해서 곱하지 않고 `np.linalg.solve`를 호출합니다. 연립방정식을 직접 풀면 계산량이 적고 정밀도 손실도 작습니다. 열이 두 개일 때는 차이가 드러나지 않습니다. 상관관계가 큰 특성이 많아지면 `AᵀA`가 특이행렬에 가까워지므로 차이가 생깁니다. scikit-learn은 `AᵀA`를 아예 만들지 않습니다. 밀집 행렬 입력에 대해 `LinearRegression`은 평균을 뺀 데이터를 `scipy.linalg.lstsq`에 넘기고, 이 함수는 `A`의 특이값 분해로 해를 구합니다.

## 경사 하강법 직접 구현하기

정규방정식을 풀려면 행렬 분해가 필요합니다. 경사 하강법은 행렬과 벡터의 곱만으로 같은 최솟값에 도달합니다. 파라미터가 수백만 개인 모델에 쓸 수 있는 방법이 경사 하강법인 이유입니다.

손실은 평균제곱오차이고, `b`에 대한 기울기는 다음과 같습니다.

```text
L(b)  = mean((Ab − y)²)
∇L(b) = (2/n) Aᵀ(Ab − y)
```

한 단계마다 `b`를 기울기의 반대 방향으로 `lr`배만큼 옮깁니다.


```python
def gradient_descent(A, y, lr, steps):
    """Run plain gradient descent on mean squared error from b = 0."""
    b = np.zeros(A.shape[1])
    history = []
    for _ in range(steps):
        error = A @ b - y
        history.append(float(np.mean(error ** 2)))
        b = b - lr * (2 / len(y)) * (A.T @ error)
    return b, history

for steps in (50, 200, 500):
    b, _ = gradient_descent(A, y_train, lr=0.1, steps=steps)
    print(f'lr=0.1, {steps:>3} steps: b = {np.round(b, 5)}, '
          f'distance from exact = {np.abs(b - beta).max():.1e}')
```

    lr=0.1,  50 steps: b = [3.95036 2.98562], distance from exact = 1.6e-01
    lr=0.1, 200 steps: b = [4.11328 2.8404 ], distance from exact = 1.1e-03
    lr=0.1, 500 steps: b = [4.11433 2.83946], distance from exact = 4.3e-08
    

50단계 뒤의 추정값은 정확한 해와 아직 0.16 차이가 납니다. 소수점 일곱째 자리까지 맞으려면 500단계가 필요합니다. 절편과 기울기가 수렴하는 속도가 크게 다른데, 그 이유는 손실의 곡률에서 확인할 수 있습니다.

### 학습률은 얼마까지 키울 수 있을까

손실이 이차식이면 곡률은 상수 행렬 `H = (2/n) AᵀA`입니다. `H`의 고유벡터 방향마다, 경사 하강 한 단계는 남은 오차에 `1 − lr·λ`를 곱합니다. 이 값의 절댓값이 1보다 작으려면 `lr < 2/λ`여야 하므로, 가장 큰 고유값이 학습률의 상한을 정합니다.


```python
H = (2 / len(y_train)) * (A.T @ A)
eigenvalues = np.linalg.eigvalsh(H)
print('eigenvalues of H:', np.round(eigenvalues, 4))
print('step size limit 2/λmax:', round(2 / eigenvalues.max(), 4))
print('condition number λmax/λmin:', round(eigenvalues.max() / eigenvalues.min(), 2))

for lr in (0.48, 0.50):
    b, history = gradient_descent(A, y_train, lr=lr, steps=200)
    print(f'lr={lr:.2f}: loss after 200 steps = {history[-1]:.4g}')
```

    eigenvalues of H: [0.331  4.1005]
    step size limit 2/λmax: 0.4877
    condition number λmax/λmin: 12.39
    lr=0.48: loss after 200 steps = 0.5426
    lr=0.50: loss after 200 steps = 1.446e+10
    

상한은 0.4877입니다. 학습률 0.48은 수렴하고 0.50은 손실이 계속 커집니다. 두 실행에서 다른 것은 설정값 하나의 0.02입니다.

앞에서 수렴이 느렸던 이유는 작은 고유값입니다. `lr = 0.1`일 때 그 방향의 오차는 한 단계에 `1 − 0.1 × 0.331 = 0.967`배로 줄어들므로, 오차의 99.9%를 없애는 데 약 200단계가 걸립니다.


```python
fig, ax = plt.subplots(figsize=(8, 4.5))
for lr in (0.01, 0.1, 0.3):
    _, history = gradient_descent(A, y_train, lr=lr, steps=200)
    ax.plot(history, label=f'lr = {lr}')
ax.axhline(np.mean((A @ beta - y_train) ** 2), color='gray', linestyle='--',
           linewidth=1, label='loss at exact solution')
ax.set_yscale('log')
ax.set_xlabel('step')
ax.set_ylabel('training MSE (log scale)')
ax.set_title('Gradient descent on the same data with three step sizes')
ax.legend()
plt.tight_layout()
plt.show()
```


    
![png](/notebook-assets/linear-regression-tutorial/linear-regression-tutorial_15_0.png)
    


### 특성의 평균 빼기

두 고유값이 크게 벌어진 이유는 1로 채운 열과 `x` 열의 방향이 비슷하기 때문입니다. `x`가 모두 양수라서 그렇습니다. `x`에서 평균을 빼면 두 열이 직교합니다. 기울기는 바뀌지 않고, 절편은 `x`의 평균 지점에서의 예측값으로 바뀝니다.


```python
x_mean = X_train.mean()
A_centered = np.column_stack([np.ones(len(X_train)), X_train.ravel() - x_mean])
eig_centered = np.linalg.eigvalsh((2 / len(y_train)) * (A_centered.T @ A_centered))
print('eigenvalues after centering:', np.round(eig_centered, 4))
print('condition number:', round(eig_centered.max() / eig_centered.min(), 2))

for name, design in (('raw x', A), ('centered x', A_centered)):
    b, _ = gradient_descent(design, y_train, lr=0.3, steps=50)
    print(f'{name:>10}, lr=0.3, 50 steps: slope error = {abs(b[1] - beta[1]):.1e}')
```

    eigenvalues after centering: [0.6785 2.    ]
    condition number: 2.95
         raw x, lr=0.3, 50 steps: slope error = 4.2e-03
    centered x, lr=0.3, 50 steps: slope error = 3.2e-05
    

조건수가 12.39에서 2.95로 줄었고, 같은 50단계에서 기울기 오차는 4.2e-03에서 3.2e-05로 줄었습니다. 경사 기반 최적화로 학습하기 전에 특성을 표준화하는 이유를 특성 하나짜리 예에서 확인한 것입니다.

## 적합 결과 시각화하기

아래 그림에는 학습 데이터, 맞춘 직선, 데이터를 생성한 직선이 있습니다.


```python
fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(X_train, y_train, alpha=0.6, label='Training data')
x_line = np.linspace(0, 2, 100).reshape(-1, 1)
ax.plot(x_line, model.predict(x_line), color='crimson', linewidth=2, label='Regression fit')
ax.plot(x_line, 4 + 3 * x_line.ravel(), color='gray', linestyle='--', linewidth=1.5, label='Ground truth')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.legend()
ax.set_title('Linear Regression Fit')
plt.tight_layout()
plt.show()
```


    
![png](/notebook-assets/linear-regression-tutorial/linear-regression-tutorial_20_0.png)
    


맞춘 직선은 실제 직선보다 조금 완만하고, `x = 0.7` 근처에서 실제 직선과 만납니다.

## 잔차와 R²

잔차는 관측한 `y`에서 예측값을 뺀 값입니다. 모델의 형태가 맞다면 잔차는 더해 준 잡음과 비슷해야 합니다. 평균이 0 근처이고, 퍼진 정도가 0.8 근처이고, `x`에 따라 달라지는 모양이 없어야 합니다.


```python
residuals = y_test - model.predict(X_test)
print(f'test residuals: mean = {residuals.mean():.3f}, '
      f'std = {residuals.std(ddof=1):.3f}, RMSE = {np.sqrt(np.mean(residuals ** 2)):.3f}')

ss_res = np.sum(residuals ** 2)
ss_tot = np.sum((y_test - y_test.mean()) ** 2)
print(f'R² by hand: 1 - {ss_res:.3f} / {ss_tot:.3f} = {1 - ss_res / ss_tot:.3f}')

train_residuals = y_train - model.predict(X_train)
w_stat, p_value = stats.shapiro(train_residuals)
print(f'Shapiro-Wilk on 80 training residuals: W = {w_stat:.3f}, p = {p_value:.2f}')
```

    test residuals: mean = 0.179, std = 0.638, RMSE = 0.647
    R² by hand: 1 - 8.367 / 66.413 = 0.874
    Shapiro-Wilk on 80 training residuals: W = 0.985, p = 0.49
    


```python
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].hist(train_residuals, bins=15, color='steelblue', edgecolor='white')
axes[0].axvline(0, color='crimson', linestyle='--')
axes[0].set_xlabel('Residual')
axes[0].set_ylabel('Count')
axes[0].set_title('Training residuals (n = 80)')

axes[1].scatter(X_train, train_residuals, alpha=0.6, label='train')
axes[1].scatter(X_test, residuals, alpha=0.9, marker='x', color='crimson', label='test')
axes[1].axhline(0, color='gray', linestyle='--', linewidth=1)
axes[1].set_xlabel('x')
axes[1].set_ylabel('Residual')
axes[1].set_title('Residuals against x')
axes[1].legend()
plt.tight_layout()
plt.show()
```


    
![png](/notebook-assets/linear-regression-tutorial/linear-regression-tutorial_23_0.png)
    


R²는 1에서 두 제곱합의 비를 뺀 값입니다. 분자는 모델의 오차 제곱합이고, 분모는 항상 `y`의 평균만 예측하는 모델의 오차 제곱합입니다. 직접 계산한 값은 `model.score`가 돌려준 0.874와 같습니다.

테스트 잔차 20개의 평균은 0.179, 표준편차는 0.638입니다. 20개로는 분포의 모양을 판단하기 어려워서, 히스토그램과 정규성 검정에는 학습 잔차 80개를 사용했습니다. Shapiro-Wilk 검정의 p값은 0.49이고, 정규분포라는 가정을 기각할 근거가 없습니다. 잡음을 정규분포에서 뽑았으므로 예상한 결과입니다. 실제 데이터에서는 모델의 형태가 틀렸을 때 이 단계에서 먼저 드러납니다. 대개 오른쪽 그림에서 잔차가 곡선을 그리거나 `x`가 커질수록 넓게 퍼지는 모양으로 나타납니다.

## 표본 80개로는 얼마나 벗어날 수 있을까

모델의 가정이 성립하면 최소제곱 추정값의 공분산은 `σ² (AᵀA)⁻¹`입니다. 실제로는 잡음의 분산 `σ²`를 모르므로 학습 잔차로 추정합니다. 파라미터 두 개를 맞췄기 때문에 분모는 `n − 2`입니다.


```python
n, p = A.shape
sigma_hat = np.sqrt(np.sum((y_train - A @ beta) ** 2) / (n - p))
standard_errors = sigma_hat * np.sqrt(np.diag(np.linalg.inv(A.T @ A)))
t_crit = stats.t.ppf(0.975, n - p)

print(f'estimated noise std: {sigma_hat:.3f} (true value 0.8)')
for name, estimate, se in zip(('intercept', 'slope'), beta, standard_errors):
    print(f'{name:>9}: {estimate:.3f} ± {t_crit * se:.3f}  '
          f'-> 95% CI [{estimate - t_crit * se:.3f}, {estimate + t_crit * se:.3f}]')
```

    estimated noise std: 0.746 (true value 0.8)
    intercept: 4.114 ± 0.314  -> 95% CI [3.800, 4.429]
        slope: 2.839 ± 0.285  -> 95% CI [2.554, 3.125]
    

기울기의 95% 구간은 [2.554, 3.125]이고 참값 3이 들어 있습니다. 절편의 구간에도 4가 들어 있습니다. 기울기 차이 0.161은 표준오차 0.143의 1.1배 정도이고, 표본 하나에서 흔히 나오는 크기입니다.

여기서는 데이터 생성 과정을 알고 있으므로 공식을 직접 확인할 수 있습니다. 다음 코드는 80개짜리 학습 데이터를 2,000번 새로 만들어 각각 직선을 맞추고, 기울기와 그 95% 구간에 3이 들어가는지를 기록합니다.


```python
slopes = []
covered = 0
for seed in range(2000):
    r = np.random.RandomState(1000 + seed)
    x_new = 2 * r.rand(80)
    y_new = 4 + 3 * x_new + r.randn(80) * 0.8
    B = np.column_stack([np.ones(80), x_new])
    b_new = np.linalg.solve(B.T @ B, B.T @ y_new)
    s = np.sqrt(np.sum((y_new - B @ b_new) ** 2) / 78)
    se_slope = s * np.sqrt(np.linalg.inv(B.T @ B)[1, 1])
    covered += abs(b_new[1] - 3) <= t_crit * se_slope
    slopes.append(b_new[1])
slopes = np.array(slopes)

as_far = np.mean(np.abs(slopes - 3) >= abs(beta[1] - 3))
print(f'slope over 2000 refits: mean = {slopes.mean():.3f}, std = {slopes.std(ddof=1):.3f}\n'
      f'range: {slopes.min():.3f} to {slopes.max():.3f}\n'
      f'95% intervals that contain 3: {covered / 2000:.1%}\n'
      f'refits at least as far from 3 as ours: {as_far:.1%}')
```

    slope over 2000 refits: mean = 3.002, std = 0.158
    range: 2.499 to 3.696
    95% intervals that contain 3: 95.2%
    refits at least as far from 3 as ours: 30.7%
    


```python
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(slopes, bins=40, color='steelblue', edgecolor='white')
ax.axvline(3, color='gray', linestyle='--', label='true slope')
ax.axvline(beta[1], color='crimson', label='slope from this notebook')
ax.set_xlabel('fitted slope')
ax.set_ylabel('count')
ax.set_title('Slope estimates from 2,000 datasets of 80 points')
ax.legend()
plt.tight_layout()
plt.show()
```


    
![png](/notebook-assets/linear-regression-tutorial/linear-regression-tutorial_29_0.png)
    


2,000개 기울기의 평균은 3.002, 표준편차는 0.158입니다. 앞에서 표본 하나로 공식을 계산한 값은 0.143이었습니다. 그 표본의 잡음 추정값이 0.746으로 실제 0.8보다 작았기 때문에 공식 값도 작게 나왔습니다. 2,000개 구간 중 95.2%에 실제 기울기가 들어 있고, 명목 수준 95%와 맞습니다. 이 글 처음에 얻은 2.839만큼 또는 그보다 더 3에서 벗어난 결과는 전체의 30.7%입니다.

이 절의 질문에 답하면 이렇습니다. 표본 80개, 잡음 0.8, `x`의 범위 2라는 조건에서는 기울기 추정값이 참값에서 ±0.3 안쪽으로 벗어나는 것이 보통이고, 이 시뮬레이션에서는 2.50부터 3.70까지 나왔습니다.

## 특성이 늘어나면 달라지는 것

다중 회귀에도 같은 코드를 씁니다. 특성 하나마다 `A`에 열이 하나, `beta`에 값이 하나 늘어나고, `solve`, `gradient_descent`, 표준오차 공식은 그대로 동작합니다. 달라지는 것은 조건수입니다. 특성끼리 상관관계가 있으면 `AᵀA`의 고유값 비가 여기서 본 12.39보다 커지고, 그만큼 경사 하강법이 느려지며, 상관된 계수들의 표준오차도 커집니다. 그럴 때는 앞 절처럼 각 열의 평균을 빼고 크기를 맞추는 것부터 해 봅니다.
