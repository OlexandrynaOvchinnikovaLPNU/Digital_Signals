import os
import matplotlib.pyplot as plt
import numpy as np

N_VARIANT = 16
N_HARMONICS = 10
X_MIN, X_MAX = -np.pi, np.pi


def exact_function(x):
  n = N_VARIANT
  return (x**n) * np.exp(-(x**2) / n)


def compute_fourier_coefficients(func, N_harmonics, x_min, x_max, steps=1000):
  x = np.linspace(x_min, x_max, steps)
  dx = x[1] - x[0]
  y = func(x)

  a_coeffs = np.zeros(N_harmonics + 1)
  for k in range(N_harmonics + 1):
    integrand = y * np.cos(k * x)
    a_coeffs[k] = (2 / (x_max - x_min)) * np.sum(integrand) * dx

  b_coeffs = np.zeros(N_harmonics + 1)
  for k in range(1, N_harmonics + 1):
    integrand = y * np.sin(k * x)
    b_coeffs[k] = (1 / np.pi) * np.sum(integrand) * dx

  return a_coeffs, b_coeffs


def fourier_series_approximation(x_vals, a_coeffs, b_coeffs, N):
  approximation = a_coeffs[0] / 2
  for k in range(1, N + 1):
    if k < len(a_coeffs):
      approximation += a_coeffs[k] * np.cos(k * x_vals)
    if k < len(b_coeffs):
      approximation += b_coeffs[k] * np.sin(k * x_vals)
  return approximation


x_vals = np.linspace(X_MIN, X_MAX, 500)
y_exact = exact_function(x_vals)
a_k, b_k = compute_fourier_coefficients(
    exact_function, N_HARMONICS, X_MIN, X_MAX
)
y_approx = fourier_series_approximation(x_vals, a_k, b_k, N_HARMONICS)


def calculate_error(y_true, y_approx):
  numerator = np.sqrt(np.sum((y_true - y_approx) ** 2))
  denominator = np.sqrt(np.sum(y_true**2))
  return numerator / denominator if denominator != 0 else 0.0


relative_error = calculate_error(y_exact, y_approx)
print(
    f"Відносна похибка апроксимації для N = {N_HARMONICS}:"
    f" {relative_error:.5f}"
)

os.makedirs("results", exist_ok=True)
filename = "results/fourier_results_var16.txt"
with open(filename, "w", encoding="utf-8") as f:
  f.write(f"Порядок апроксимації N: {N_HARMONICS}\n")
  f.write(f"Відносна похибка: {relative_error:.2%}\n\n")
  f.write("ак (косинуси):\n")
  for k, val in enumerate(a_k):
    f.write(f"a_{k} = {val:.6f}\n")
  f.write("\nbk (синуси):\n")
  for k, val in enumerate(b_k):
    if k > 0:
      f.write(f"b_{k} = {val:.6f}\n")
print(f"Результати збережено у '{filename}'")


plt.figure(figsize=(10, 7))

plt.subplot(3, 1, 2)
plt.plot(x_vals, y_exact, label="Точна функція f(x)", color="blue", linewidth=2)
plt.plot(
    x_vals,
    y_approx,
    label=f"Ряд Фур'є (N={N_HARMONICS})",
    color="red",
    linestyle="--",
    linewidth=2,
)
plt.title(
    f"Наближення функції рядом Фур'є (Варіант {N_VARIANT})",
    fontsize=10,
    fontweight="bold",
)
plt.xlabel("x")
plt.ylabel("f(x)")
plt.legend()
plt.grid(True)

# 3. (косинуси)
plt.subplot(3, 2, 5)
k_indices = np.arange(len(a_k))
plt.stem(k_indices, a_k, basefmt=" ")
plt.title("Частотна область: ak (косинуси)")
plt.xlabel("k")
plt.ylabel("ak")
plt.grid(True)

# 4. (синуси)
plt.subplot(3, 2, 6)
k_indices_b = np.arange(1, len(b_k))
plt.stem(k_indices_b, b_k[1:], basefmt=" ")
plt.title("Частотна область: bk (синуси)")
plt.xlabel("k")
plt.ylabel("bk")
plt.ylim(min(a_k) * 1.1, max(a_k) * 1.1)
plt.grid(True)

plt.tight_layout()
plt.show()