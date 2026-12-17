"""
  (2.5)   C_k = (1/N) * Sum_i f_i * exp(-j*2*pi*k*i/N)
  (2.7)   C_k = A_k + j*B_k
  (2.7.1) A_k =  (1/N) * Sum_i f_i * cos(2*pi*k*i/N)
  (2.7.2) B_k = -(1/N) * Sum_i f_i * sin(2*pi*k*i/N)
  (2.8)   f_i = Sum_k [ A_k*cos(2*pi*k*i/N) - B_k*sin(2*pi*k*i/N) ]
  (2.9)   |C_k| = sqrt(A_k^2 + B_k^2)
  (2.10)  arg C_k = arctg(B_k / A_k)
  (2.11)  спектр потужності = |C_k|^2
"""

import time
import numpy as np
import matplotlib.pyplot as plt

N_VARIANT = 8
N = 10 + N_VARIANT


def dft_summand(f_i, i, k, N, ops=None):
    angle = 2.0 * np.pi * k * i / N
    if ops is not None:
        ops["mul"] += 2   # f_i*cos  та  f_i*sin
        ops["trig"] += 2  # обчислення cos та sin
    return f_i * np.cos(angle) - 1j * f_i * np.sin(angle)


def series_term(A_k, B_k, k, i, N):

    angle = 2.0 * np.pi * k * i / N
    return A_k * np.cos(angle) - B_k * np.sin(angle)


def fourier_coefficient(f, k, N, ops=None):
    acc = 0.0 + 0.0j
    for i in range(N):
        acc += dft_summand(f[i], i, k, N, ops)
        if ops is not None:
            ops["add"] += 2
    if ops is not None:
        ops["mul"] += 2
    return acc / N


def dft_naive(f, ops=None):
    N = len(f)
    return np.array([fourier_coefficient(f, k, N, ops) for k in range(N)])


def idft_series(C, N):
    A, B = C.real, C.imag
    return np.array(
        [sum(series_term(A[k], B[k], k, i, N) for k in range(N)) for i in range(N)]
    )


def dft_matrix(N):
    k = np.arange(N).reshape(-1, 1)
    i = np.arange(N).reshape(1, -1)
    return np.exp(-2j * np.pi * k * i / N) / N


def dft_vectorized(f):
    return dft_matrix(len(f)) @ f


def bench(func, *args, repeat=20):
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        func(*args)
        best = min(best, time.perf_counter() - t0)
    return best


def main():
    rng = np.random.default_rng(seed=N_VARIANT)
    f = rng.uniform(-5, 5, size=N)

    print(f"Варіант n = {N_VARIANT},  N = {N}")
    print("Вхідний вектор f_i:")
    print(np.round(f, 4), "\n")


    ops = {"mul": 0, "add": 0, "trig": 0}
    C = dft_naive(f, ops)
    C_vec = dft_vectorized(f)
    C_fft = np.fft.fft(f) / N
    print(f"Розбіжність наївний / векторизований: {np.max(np.abs(C - C_vec)):.2e}")
    print(f"Розбіжність наївний / numpy.fft:       {np.max(np.abs(C - C_fft)):.2e}\n")

    mul_theory = N * (2 * N + 2)
    add_theory = N * 2 * N
    print("Кількість операцій наївного ДПФ (підраховано в коді / за формулою):")
    print(f"  множень:   {ops['mul']}  /  N(2N+2) = {mul_theory}")
    print(f"  додавань:  {ops['add']}  /  2N^2    = {add_theory}")
    print(f"  викликів cos/sin: {ops['trig']}  /  2N^2 = {2 * N * N}")
    print(f"  (для порівняння FFT: порядку N*log2(N) = {N * np.log2(N):.0f} "
          f"комплексних операцій замість N^2 = {N * N})\n")

    t_naive = bench(dft_naive, f)
    t_vec = bench(dft_vectorized, f)
    t_fft = bench(np.fft.fft, f)
    print("Час обчислення (найкращий із 20 запусків):")
    print(f"  наївний цикл:           {t_naive * 1e6:9.1f} мкс")
    print(f"  векторизований (numpy): {t_vec * 1e6:9.1f} мкс")
    print(f"  numpy.fft.fft:          {t_fft * 1e6:9.1f} мкс\n")

    f_back = idft_series(C, N)
    print(f"Відновлення f_i за (2.8): макс. похибка {np.max(np.abs(f_back - f)):.2e}")
    parseval_time = np.sum(f ** 2) / N
    parseval_freq = np.sum(np.abs(C) ** 2)
    print(f"Парсеваль: (1/N)*Sum f^2 = {parseval_time:.6f},  Sum |C_k|^2 = {parseval_freq:.6f}\n")

    A, B = C.real, C.imag
    amp = np.sqrt(A ** 2 + B ** 2)          # (2.9)
    phase = np.angle(C)                      # (2.10), аналог arctg(B/A) з урахуванням чверті
    power = amp ** 2                         # (2.11)

    print("k   A_k          B_k          |C_k|       arg C_k, рад")
    for k in range(N):
        print(f"{k:<3d} {A[k]:+11.6f}  {B[k]:+11.6f}  {amp[k]:10.6f}  {phase[k]:+9.6f}")

    k_axis = np.arange(N)
    fig, ax = plt.subplots(2, 1, figsize=(9, 8))
    ax[0].stem(k_axis, amp, basefmt=" ")
    ax[0].set(title=f"Спектр амплітуд |C_k| (N = {N})", xlabel="k", ylabel="|C_k|")
    ax[1].stem(k_axis, phase, basefmt=" ")
    ax[1].set(title=f"Спектр фаз arg C_k (N = {N})", xlabel="k", ylabel="arg C_k, рад")
    for a in ax:
        a.grid(True)
    plt.tight_layout()
    plt.savefig("part1_spectrum.png", dpi=130)
    plt.close()

    Ns = [8, 16, 32, 64, 128, 256]
    tn, tv, tf = [], [], []
    for m in Ns:
        x = np.random.default_rng(0).uniform(-1, 1, size=m)
        tn.append(bench(dft_naive, x, repeat=3))
        tv.append(bench(dft_vectorized, x, repeat=20))
        tf.append(bench(np.fft.fft, x, repeat=20))
    plt.figure(figsize=(8, 5))
    plt.plot(Ns, tn, "o-", label="наївний цикл, O(N^2)")
    plt.plot(Ns, tv, "s-", label="матриця numpy, O(N^2)")
    plt.plot(Ns, tf, "^-", label="numpy.fft, O(N log N)")
    plt.yscale("log")
    plt.xlabel("N")
    plt.ylabel("час, с")
    plt.title("Час обчислення ДПФ залежно від N")
    plt.legend()
    plt.grid(True, which="both")
    plt.tight_layout()
    plt.savefig("part1_timing_comparison.png", dpi=130)
    plt.close()

    with open("part1_results.txt", "w", encoding="utf-8") as fh:
        fh.write(f"Варіант n = {N_VARIANT}, N = {N}\n\nf_i:\n")
        fh.write(", ".join(f"{v:.4f}" for v in f) + "\n\n")
        fh.write("k, A_k, B_k, |C_k|, arg C_k (рад)\n")
        for k in range(N):
            fh.write(f"{k}, {A[k]:+.6f}, {B[k]:+.6f}, {amp[k]:.6f}, {phase[k]:+.6f}\n")
        fh.write(f"\nОперації: множень {ops['mul']}, додавань {ops['add']}, "
                 f"cos/sin {ops['trig']}\n")
        fh.write(f"Час, мкс: наївний {t_naive*1e6:.1f}, векторизований {t_vec*1e6:.1f}, "
                 f"fft {t_fft*1e6:.1f}\n")
    print("\nЗбережено: part1_spectrum.png, part1_timing_comparison.png, part1_results.txt")


if __name__ == "__main__":
    main()