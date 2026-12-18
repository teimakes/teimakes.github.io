---
layout: "../../layouts/Post.astro"
title: "Linear Regression Tutorial: From Data to Fit"
description: "Fit a line with scikit-learn, the normal equation, and hand-written gradient descent, then measure how far an estimate from 80 points can sit from the true slope."
date: "2025-04-05"
tags: ["tutorial", "machine-learning", "notebook"]
updatedDate: "2026-12-19"
---
This notebook fits a straight line to synthetic data three ways: with scikit-learn, with the normal equation in NumPy, and with gradient descent written by hand. The data is generated from a known line, so every estimate can be compared with the true intercept (4) and the true slope (3).

The second half asks a different question. A fit on 80 points does not return 4 and 3 exactly. How far off can it be? The notebook answers with the standard error formula and then checks that formula by refitting 2,000 freshly generated datasets.

Every number and plot on this page comes from running the notebook top to bottom.

## Generating the data

The data follows `y = 4 + 3x + noise`. `x` is uniform on [0, 2) and the noise is Gaussian with standard deviation 0.8. Of the 100 points, 80 are used for fitting and 20 are held out for evaluation.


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
    

## Fitting with scikit-learn

`LinearRegression` fits ordinary least squares. It has no hyperparameters to tune here.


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
    

The fit returns 4.114 and 2.839, not 4 and 3. The slope is off by 0.161. Before deciding whether that gap is large, the next two sections reproduce the same two numbers without scikit-learn, to make clear what `fit()` computed.

## The normal equation

Put a column of ones next to the `x` column and call the result `A`. A candidate line is a vector `b = [intercept, slope]`, and its predictions are `A @ b`. Least squares picks the `b` that minimizes the sum of squared errors `‖Ab − y‖²`.

Setting the gradient of that sum to zero gives a linear system with two unknowns:

```text
AᵀA b = Aᵀy
```

With one feature, `AᵀA` is a 2×2 matrix that holds the sample count, the sum of `x`, and the sum of `x²`.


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
    

The two answers differ by about 1e-14, which is floating-point rounding.

The code calls `np.linalg.solve` instead of computing `inv(A.T @ A)` and multiplying. Solving the system directly does less work and loses less precision. For two columns the difference cannot be seen. It starts to matter when there are many correlated features, because `AᵀA` then becomes close to singular. scikit-learn avoids forming `AᵀA` at all: for dense input, `LinearRegression` passes the centered data to `scipy.linalg.lstsq`, which works from a singular value decomposition of `A`.

## Gradient descent by hand

The normal equation needs a matrix factorization. Gradient descent reaches the same minimum using only matrix-vector products, which is why it is the method that carries over to models with millions of parameters.

The loss is the mean squared error, and its gradient with respect to `b` is:

```text
L(b)  = mean((Ab − y)²)
∇L(b) = (2/n) Aᵀ(Ab − y)
```

Each step moves `b` against the gradient by a factor `lr`.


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
    

After 50 steps the estimate is still 0.16 away from the exact solution. It takes 500 steps to agree to seven decimal places. The intercept and slope converge at very different speeds, and the reason is visible in the curvature of the loss.

### How large can the step be?

For a quadratic loss, the curvature is the constant matrix `H = (2/n) AᵀA`. Along each eigenvector of `H`, one gradient step multiplies the remaining error by `1 − lr·λ`. That factor has absolute value below 1 only if `lr < 2/λ`, so the largest eigenvalue sets the limit for the whole run.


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
    

The limit is 0.4877. A step of 0.48 still converges, and 0.50 makes the loss grow without bound. The two runs differ by 0.02 in one setting.

The small eigenvalue explains the slow convergence seen above. With `lr = 0.1` the error along that direction shrinks by a factor of `1 − 0.1 × 0.331 = 0.967` per step, so removing 99.9% of it takes about 200 steps.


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
    


### Centering the feature

The two eigenvalues are far apart because the column of ones and the `x` column point in similar directions: every `x` is positive. Subtracting the mean of `x` makes the two columns orthogonal. The slope does not change. The intercept becomes the prediction at the mean of `x`.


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
    

The condition number drops from 12.39 to 2.95, and with the same 50 steps the slope error falls from 4.2e-03 to 3.2e-05. This is the one-feature version of the reason features are standardized before training with gradient-based optimizers.

## Visualizing the fit

The plot shows the training points, the fitted line, and the line that generated the data.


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
    


The fitted line is slightly flatter than the true one and crosses it near `x = 0.7`.

## Residuals and R²

A residual is the observed `y` minus the prediction. If the model form is right, the residuals should look like the noise that was added: centered on zero, with a spread near 0.8, and with no pattern against `x`.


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
    


R² is one minus the ratio of two sums of squares: the squared errors of the model, and the squared errors of a model that always predicts the mean of `y`. The hand computation gives the same 0.874 that `model.score` returned.

The 20 test residuals have a mean of 0.179 and a standard deviation of 0.638. Twenty points are too few to say much about the shape of a distribution, so the histogram and the normality test use the 80 training residuals. The Shapiro-Wilk p-value is 0.49, which gives no reason to reject normality. That is the expected result here, because the noise was drawn from a normal distribution. On real data this check is where a wrong model form usually shows up first, most often as a curve or a funnel in the right-hand plot.

## How far off can 80 points be?

Under the model assumptions, the covariance of the least squares estimate is `σ² (AᵀA)⁻¹`. The noise variance `σ²` is unknown in practice, so it is estimated from the training residuals with `n − 2` in the denominator, because two parameters were fitted.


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
    

The 95% interval for the slope is [2.554, 3.125], and it contains the true value 3. The interval for the intercept contains 4. The 0.161 gap in the slope is a little more than one standard error (0.143), which is an ordinary result for one sample.

The formula can be checked directly, because here the data generator is available. The next cell draws 2,000 new training sets of 80 points, fits each one, and records the slope and whether its 95% interval covers 3.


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
    


The slopes average 3.002 with a standard deviation of 0.158. The formula gave 0.143 from the single sample above. It came out lower because that sample's noise estimate was 0.746, below the true 0.8. Of the 2,000 intervals, 95.2% contain the true slope, which matches the nominal 95%. And 30.7% of the refits land at least as far from 3 as the 2.839 at the top of this page.

So the answer to the question in this section: with 80 points, noise of 0.8 and `x` spread over a range of 2, a slope estimate within about ±0.3 of the truth is the normal outcome, and individual fits between 2.50 and 3.70 occurred in this simulation.

## What changes with more features

Multiple regression uses the same code. `A` gets one more column per feature, `beta` gets one more entry, and `solve`, `gradient_descent` and the standard error formula work unchanged. What does change is the conditioning: with correlated features the eigenvalues of `AᵀA` spread further apart than the 12.39 ratio seen here, gradient descent slows down accordingly, and the standard errors of the correlated coefficients grow. Centering and scaling the columns, as in the section above, is the first thing to try in that case.
