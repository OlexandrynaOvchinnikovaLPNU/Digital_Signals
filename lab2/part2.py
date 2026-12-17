"""
  (2.15.a) C_k = (1/N) * Sum_{n=0}^{N-1} s(nT) * exp(-j*2*pi*k*n/N),  k = 0..N-1
  (2.16)   s(t) = C_0 + 2|C_1|cos(2*pi*t/Tc + phi_1) + ...
                      + |C_{N/2}|cos(N*pi*t/Tc + phi_{N/2})
  (2.4)    s(nT) = Sum_{k=0}^{N-1} C_k * exp(+j*2*pi*k*n/N)          (ОДПФ)
"""

import numpy as np
import matplotlib.pyplot as plt

N_VARIANT = 8
N_BASE = 96 + N_VARIANT

def generate_samples(n_base, variant):

    bits = format(n_base, "07b")
    bits = ("1" if variant % 2 != 0 else "0") + bits
    return np.array([int(b) for b in bits], dtype=float), bits

def dft(s):
    N = len(s)
    k = np.arange(N).reshape(-1, 1)
    n = np.arange(N).reshape(1, -1)
    return (np.exp(-2j * np.pi * k * n / N) / N) @ s


def clean(z, tol=1e-12):
    z = np.asarray(z, dtype=complex)
    return np.where(np.abs(z.real) < tol, 0, z.real) + 1j * np.where(np.abs(z.imag) < tol, 0, z.imag)


def s_of_t(t, C, Tc):
    N = len(C)
    x = 2 * np.pi * t / Tc
    res = C[0].real + 0 * t
    for k in range(1, N // 2):
        res = res + 2 * np.abs(C[k]) * np.cos(k * x + np.angle(C[k]))
    res = res + np.abs(C[N // 2]) * np.cos((N // 2) * x + np.angle(C[N // 2]))
    return res


def s_of_t_formula(C):
    N = len(C)
    parts = [f"{C[0].real:.4f}"]
    for k in range(1, N // 2):
        a, ph = 2 * np.abs(C[k]), np.angle(C[k])
        parts.append(f"{a:.4f}*cos({2*k}*pi*t/Tc {'+' if ph >= 0 else '-'} {abs(ph):.4f})")
    ph = np.angle(C[N // 2])
    parts.append(f"{np.abs(C[N // 2]):.4f}*cos({N}*pi*t/Tc {'+' if ph >= 0 else '-'} {abs(ph):.4f})")
    return "s(t) = " + "\n       + ".join(parts)


def idft_sample(C, n):
    """s(nT) = Sum_k C_k exp(j*2*pi*k*n/N)."""
    N = len(C)
    k = np.arange(N)
    return np.sum(C * np.exp(2j * np.pi * k * n / N))


def analytic_sample(C, n, show=True):
    N = len(C)
    lines, total = [], C[0].real
    lines.append(f"Re C0 = {C[0].real:+.6f}")
    for k in range(1, N // 2):
        v = 2 * np.real(C[k] * np.exp(2j * np.pi * k * n / N))
        total += v
        lines.append(f"2*Re[C{k}*e^(j*{2*k*n}*pi/{N})] = {v:+.6f}")
    v = np.real(C[N // 2] * np.exp(1j * np.pi * n))
    total += v
    lines.append(f"Re[C{N//2}*e^(j*{n}*pi)] = {v:+.6f}")
    if show:
        print(f"  s({n}*T) = " + "\n         + ".join(lines))
        print(f"         = {total:.6f}")
    return total


def main():
    s, bits = generate_samples(N_BASE, N_VARIANT)
    N = len(s)

    print("ЧАСТИНА II")
    print(f"N_BASE = 96 + {N_VARIANT} = {N_BASE};  двійковий запис: {bin(N_BASE)[2:]}")
    print(f"Після вставки {bits[0]} у 8-й розряд: {bits}")
    print(f"Відліки s(nT), n = 0..7: {s.astype(int)}\n")

    C = clean(dft(s))
    amp, phase = np.abs(C), np.angle(C)
    print("k   C_k = A_k + jB_k          |C_k|      arg C_k, рад   показникова форма")
    for k in range(N):
        sign = "+" if C[k].imag >= 0 else "-"
        print(f"{k}   {C[k].real:+.6f} {sign} {abs(C[k].imag):.6f}j   {amp[k]:.6f}   {phase[k]:+.6f}     "
              f"{amp[k]:.4f}*exp({'+' if phase[k] >= 0 else '-'}j*{abs(phase[k]):.4f})")
    print("\nПеревірка: C_5, C_6, C_7 = комплексно спряжені до C_3, C_2, C_1:",
          np.allclose(C[5:], np.conj(C[3:0:-1])))

    print("\nВираз первинного аналогового сигналу за (2.16):")
    print(s_of_t_formula(C))

    Tdelta = 1.0
    Tc = N * Tdelta
    t = np.linspace(0, Tc, 1000, endpoint=False)
    st = s_of_t(t, C, Tc)
    at_samples = s_of_t(np.arange(N) * Tdelta, C, Tc)
    print(f"\nЗначення s(t) у вузлах t = nT: {np.round(at_samples, 6) + 0.0}")
    print(f"Вихідні відліки:               {s.astype(int)}")

    plt.figure(figsize=(9, 4.5))
    plt.plot(t / Tc, st, label="відтворений сигнал s(t)")
    markerline, stemlines, baseline = plt.stem(np.arange(N) / N, s, linefmt="r-", markerfmt="ro", basefmt=" ")
    plt.setp(stemlines, linewidth=1)
    plt.title("Частина II: відтворений сигнал s(t) та відліки s(nT)")
    plt.xlabel("t / Tc")
    plt.ylabel("s(t)")
    plt.legend(["s(t) за формулою (2.16)", "відліки s(nT)"])
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("part2_signal_reconstruction.png", dpi=130)
    plt.close()

    fig, ax = plt.subplots(2, 1, figsize=(8, 7))
    ax[0].stem(np.arange(N), amp, basefmt=" ")
    ax[0].set(title="Спектр амплітуд |C_k|", xlabel="k", ylabel="|C_k|")
    ax[1].stem(np.arange(N), phase, basefmt=" ")
    ax[1].set(title="Спектр фаз arg C_k", xlabel="k", ylabel="рад")
    for a in ax:
        a.grid(True)
    plt.tight_layout()
    plt.savefig("part2_spectrum.png", dpi=130)
    plt.close()

    print("ЧАСТИНА III (ОДПФ)")
    rec = np.array([idft_sample(C, n) for n in range(N)])
    print("п.1  s(nT) = Sum_k C_k exp(j*2*pi*k*n/8):")
    for n in range(N):
        print(f"  n={n}:  {rec[n].real:+.6f}  (уявна частина {abs(rec[n].imag):.1e})   вихідний відлік: {int(s[n])}")
    print(f"  макс. похибка відновлення: {np.max(np.abs(rec - s)):.2e}\n")

    print("п.2  Аналітичні вирази (використано C_{N-k} = спряжене C_k):")
    print("  s(0*T) = C0+C1+...+C7 = Re C0 + 2Re C1 + 2Re C2 + 2Re C3 + Re C4")
    analytic_sample(C, 0)
    print()
    print("  s(1*T) = Sum_k C_k exp(j*pi*k/4)")
    analytic_sample(C, 1)

    with open("part2_3_results.txt", "w", encoding="utf-8") as fh:
        fh.write(f"Варіант n = {N_VARIANT}; N_BASE = {N_BASE}; біти: {bits}\n")
        fh.write(f"s(nT) = {s.astype(int).tolist()}\n\n")
        for k in range(N):
            fh.write(f"C_{k} = {C[k].real:+.6f} {'+' if C[k].imag >= 0 else '-'} {abs(C[k].imag):.6f}j; "
                     f"|C_{k}| = {amp[k]:.6f}; arg = {phase[k]:+.6f} рад\n")
        fh.write("\n" + s_of_t_formula(C) + "\n\n")
        fh.write("ОДПФ: " + str(np.round(rec.real, 6).tolist()) + "\n")


if __name__ == "__main__":
    main()