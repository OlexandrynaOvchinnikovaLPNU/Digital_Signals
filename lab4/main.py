import numpy as np
import matplotlib.pyplot as plt

n = 8
N = 100 * n
K = 20
H = 0.005
T_LIST = [4, 8, 16, 32, 64, 128]

t = np.arange(-N, N + H / 2, H)
if len(t) % 2 == 0:
    t = t[:-1]
w_simpson = np.ones(len(t))
w_simpson[1:-1:2] = 4
w_simpson[2:-1:2] = 2
w_simpson *= H / 3


def f(t):
    """f(t) = t^(2n)"""
    return t ** (2 * n)


def fourier_k(k, T):
    wk = (2 * np.pi * k) / T
    ft = f(t)
    re = np.sum(w_simpson * ft * np.cos(-wk * t))
    im = np.sum(w_simpson * ft * np.sin(-wk * t))
    return re, im


def amplitude(re, im):
    """Спектр амплітуд |F(w_k)| = sqrt(Re^2 + Im^2)."""
    return np.sqrt(re ** 2 + im ** 2)


for T in T_LIST:
    ks = np.arange(0, K + 1)
    wk = 2 * np.pi * ks / T
    re_arr, im_arr = [], []
    for k in ks:
        re, im = fourier_k(k, T)
        re_arr.append(re)
        im_arr.append(im)
    re_arr, im_arr = np.array(re_arr), np.array(im_arr)
    amp_arr = amplitude(re_arr, im_arr)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].stem(wk, re_arr)
    ax[0].set_yscale('symlog', linthresh=1e40)
    ax[0].set_title(f"Re F(w_k), T = {T}")
    ax[0].set_xlabel("w_k");
    ax[0].grid(True)

    ax[1].stem(wk, amp_arr)
    ax[1].set_yscale('log')
    ax[1].set_title(f"|F(w_k)|, T = {T}")
    ax[1].set_xlabel("w_k")
    ax[1].grid(True)

    plt.tight_layout()
    plt.savefig(f"lab4_T{T}.png", dpi=150)
    plt.show()

re0, _ = fourier_k(0, 4)
print("k=0 чисельно:", re0)
print("k=0 точно   :", 2 * N ** (2 * n + 1) / (2 * n + 1))