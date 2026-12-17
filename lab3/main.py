import time
import numpy as np
import matplotlib.pyplot as plt

N_VARIANT = 8

def dft_naive(f, ops=None):
    N = len(f)
    C = np.zeros(N, dtype=complex)
    for k in range(N):
        acc = 0.0 + 0.0j
        for i in range(N):
            angle = 2.0 * np.pi * k * i / N
            cos_val = np.cos(angle)
            sin_val = np.sin(angle)
            re = f[i] * cos_val
            im = -f[i] * sin_val
            acc += re + 1j * im
            if ops is not None:
                ops["mul"] += 2
                ops["add"] += 2
                ops["trig"] += 2
        C[k] = acc / N
        if ops is not None:
            ops["mul"] += 2
    return C

def bit_reverse_indices(N):
    num_bits = int(np.log2(N))
    rev_indices = np.zeros(N, dtype=int)
    for i in range(N):
        rev = 0
        for b in range(num_bits):
            if (i >> b) & 1:
                rev |= (1 << (num_bits - 1 - b))
        rev_indices[i] = rev
    return rev_indices

def bit_reverse_reorder(f):
    return f[bit_reverse_indices(len(f))]

def fft_butterfly(f, ops=None):
    N = len(f)
    if (N & (N - 1)) != 0:
        raise ValueError("N must be power of 2")
    a = np.array(bit_reverse_reorder(f), dtype=complex)
    num_stages = int(np.log2(N))
    for stage in range(1, num_stages + 1):
        m = 1 << stage
        m2 = m // 2
        w_m_angle = -2.0 * np.pi / m
        for k in range(0, N, m):
            for j in range(m2):
                angle = w_m_angle * j
                w = np.cos(angle) + 1j * np.sin(angle)
                if ops is not None:
                    ops["trig"] += 2
                u = a[k + j]
                v = a[k + j + m2] * w
                if ops is not None:
                    ops["mul"] += 4
                    ops["add"] += 2
                    ops["add"] += 4
                a[k + j] = u + v
                a[k + j + m2] = u - v
    a = a / N
    if ops is not None:
        ops["mul"] += 2 * N
    return a

def bench(func, *args, repeat=20):
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        func(*args)
        best = min(best, time.perf_counter() - t0)
    return best


def count_ops(func, x):

    o = {"mul": 0, "add": 0, "trig": 0}
    func(x, o)
    return o


def theory_dft(N):
    return {"mul": N * (2 * N + 2), "add": 2 * N * N, "trig": 2 * N * N}


def theory_fft(N):
    B = (N // 2) * int(np.log2(N))
    return {"mul": 4 * B + 2 * N, "add": 6 * B, "trig": 2 * B}


def main():
    N = 16
    rng = np.random.default_rng(seed=N_VARIANT)
    f_signal = rng.uniform(-5, 5, size=N)

    print(f"\n1. Перевірка алгоритмів (варіант n = {N_VARIANT}, N = {N}):")
    print("   Вхідні дані = перші 16 з 18 відліків вектора з лабораторної №2 (той самий seed).")
    print("  ", np.round(f_signal, 4))

    C_dft = dft_naive(f_signal)
    C_fft = fft_butterfly(f_signal)
    C_numpy = np.fft.fft(f_signal) / N
    print(f"\n   Розбіжність ДПФ та ШПФ:       {np.max(np.abs(C_dft - C_fft)):.2e}")
    print(f"   Розбіжність ШПФ та numpy.fft: {np.max(np.abs(C_fft - C_numpy)):.2e}")

    s8 = np.array([0, 1, 1, 0, 1, 0, 0, 0], dtype=float)
    C8 = fft_butterfly(s8)
    print("\n   Сигнал із лаб. №2 (ч. II): s = [0,1,1,0,1,0,0,0], ШПФ дає:")
    for k in range(5):
        print(f"     C_{k} = {C8[k].real:+.4f} {'+' if C8[k].imag >= 0 else '-'} {abs(C8[k].imag):.4f}j"
              f"   |C_{k}| = {abs(C8[k]):.4f}")
    print(f"   Збігається з ДПФ з лаб. №2: {np.allclose(C8, dft_naive(s8))}")

    o_dft = count_ops(dft_naive, f_signal)
    o_fft = count_ops(fft_butterfly, f_signal)
    print("\n2. Кількість операцій (N = 16, один виклик):")
    print(f"   ДПФ: множень {o_dft['mul']} (теорія {theory_dft(N)['mul']}), "
          f"додавань {o_dft['add']} (теорія {theory_dft(N)['add']}), cos/sin {o_dft['trig']}")
    print(f"   ШПФ: множень {o_fft['mul']} (теорія {theory_fft(N)['mul']}), "
          f"додавань {o_fft['add']} (теорія {theory_fft(N)['add']}), cos/sin {o_fft['trig']}")
    ratio_ops = (o_dft['mul'] + o_dft['add']) / (o_fft['mul'] + o_fft['add'])
    print(f"   -> множень+додавань у {ratio_ops:.2f} разів менше")

    print("\n3. Порівняльний аналіз для різних N:")
    sizes = [8, 16, 32, 64, 128, 256, 512, 1024]
    t_dft_list, t_fft_list, t_numpy_list = [], [], []
    ops_dft_list, ops_fft_list = [], []

    print(f"{'N':<6} | {'ДПФ (мкс)':<12} | {'ШПФ (мкс)':<12} | {'NumPy (мкс)':<12} | {'Прискорення':<12} | {'Опер. ДПФ/ШПФ':<14}")
    print("-" * 82)
    for n_size in sizes:
        x = np.random.default_rng(0).uniform(-1, 1, size=n_size)

        t_dft = bench(dft_naive, x, repeat=3 if n_size <= 256 else 1)
        t_fft = bench(fft_butterfly, x, repeat=10)
        t_num = bench(np.fft.fft, x, repeat=20)

        o_d = count_ops(dft_naive, x)
        o_f = count_ops(fft_butterfly, x)

        t_dft_list.append(t_dft * 1e6)
        t_fft_list.append(t_fft * 1e6)
        t_numpy_list.append(t_num * 1e6)
        ops_dft_list.append(o_d['mul'] + o_d['add'])
        ops_fft_list.append(o_f['mul'] + o_f['add'])

        print(f"{n_size:<6d} | {t_dft * 1e6:<12.1f} | {t_fft * 1e6:<12.1f} | {t_num * 1e6:<12.2f} | "
              f"{t_dft / t_fft:<11.2f}x | {ops_dft_list[-1] / ops_fft_list[-1]:<.2f}x")

    amp = np.abs(C_fft)
    phase = np.angle(C_fft)
    k_axis = np.arange(N)

    fig, ax = plt.subplots(2, 1, figsize=(9, 7))
    ax[0].stem(k_axis, amp, basefmt=" ")
    ax[0].set(title=f"Спектр амплітуд |C_k| (ШПФ, N = {N})", xlabel="k (номер гармоніки)", ylabel="|C_k|")
    ax[1].stem(k_axis, phase, basefmt=" ")
    ax[1].set(title=f"Спектр фаз arg C_k (ШПФ, N = {N})", xlabel="k (номер гармоніки)", ylabel="arg C_k, рад")
    for a in ax:
        a.grid(True)
    plt.tight_layout()
    plt.savefig("lab3_fft_spectrum.png", dpi=130)
    plt.close()

    plt.figure(figsize=(9, 5.5))
    plt.plot(sizes, t_dft_list, "o-", color="crimson", linewidth=2, label="ДПФ (O(N²))")
    plt.plot(sizes, t_fft_list, "s-", color="royalblue", linewidth=2, label="ШПФ, метелик (O(N log₂N))")
    plt.plot(sizes, t_numpy_list, "^-", color="forestgreen", linewidth=2, label="NumPy FFT (C)")
    plt.yscale("log"); plt.xscale("log", base=2)
    plt.xticks(sizes, [str(s) for s in sizes])
    plt.xlabel("Розмір вибірки N (степені 2)")
    plt.ylabel("Час обчислення, мкс (логарифмічна шкала)")
    plt.title("Порівняння швидкодії ДПФ та ШПФ")
    plt.legend(); plt.grid(True, which="both", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig("lab3_timing_comparison.png", dpi=130)
    plt.close()

    plt.figure(figsize=(9, 5.5))
    plt.plot(sizes, ops_dft_list, "o-", color="crimson", linewidth=2, label="ДПФ: множення + додавання")
    plt.plot(sizes, ops_fft_list, "s-", color="royalblue", linewidth=2, label="ШПФ: множення + додавання")
    plt.yscale("log"); plt.xscale("log", base=2)
    plt.xticks(sizes, [str(s) for s in sizes])
    plt.xlabel("Розмір вибірки N")
    plt.ylabel("Кількість операцій (логарифмічна шкала)")
    plt.title("Кількість арифметичних операцій ДПФ та ШПФ")
    plt.legend(); plt.grid(True, which="both", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig("lab3_operations_comparison.png", dpi=130)
    plt.close()

    with open("lab3_results.txt", "w", encoding="utf-8") as fh:
        fh.write(f"РЕЗУЛЬТАТИ ЛАБОРАТОРНОЇ РОБОТИ №3\nВаріант n = {N_VARIANT}, N = {N}\n\n")
        fh.write("k | Re(C_k) | Im(C_k) | |C_k| | arg(C_k) рад\n")
        for k in range(N):
            fh.write(f"{k:2d} | {C_fft[k].real:+.6f} | {C_fft[k].imag:+.6f} | {amp[k]:.6f} | {phase[k]:+.6f}\n")
        fh.write("\nN | ДПФ (мкс) | ШПФ (мкс) | Прискорення | Опер. ДПФ | Опер. ШПФ\n")
        for i, s_val in enumerate(sizes):
            fh.write(f"{s_val:4d} | {t_dft_list[i]:10.1f} | {t_fft_list[i]:10.1f} | "
                     f"{t_dft_list[i] / t_fft_list[i]:6.2f}x | {ops_dft_list[i]} | {ops_fft_list[i]}\n")
    print("\nЗбережено: lab3_fft_spectrum.png, lab3_timing_comparison.png, "
          "lab3_operations_comparison.png, lab3_results.txt")


if __name__ == "__main__":
    main()