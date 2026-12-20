import sys
import os
import time
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.setrecursionlimit(200000)

from Core.fourier import Fourier
from Core.integrating import Integrator

# ============================================================
# Настройки matplotlib для LaTeX-подобного рендеринга
# ============================================================
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['font.family']      = 'serif'
plt.rcParams['font.size']        = 11
plt.rcParams['axes.titlesize']   = 13
plt.rcParams['axes.labelsize']   = 12
plt.rcParams['legend.fontsize']  = 10
plt.rcParams['axes.unicode_minus'] = False


# ============================================================
# 1. Тесты численного интегрирования (по одному графику + время)
# ============================================================
def test_integrators():
    integrator = Integrator()

    integrals = [
        (r"$\int_0^1 x^2\,dx = \frac{1}{3}$",
         lambda x: x**2,         0, 1,       1/3),
        (r"$\int_0^\pi \sin x\,dx = 2$",
         lambda x: np.sin(x),    0, np.pi,   2.0),
        (r"$\int_0^1 e^x\,dx = e-1$",
         lambda x: np.exp(x),    0, 1,       np.e - 1),
        (r"$\int_{-1}^{1} \frac{dx}{1+x^2} = \frac{\pi}{2}$",
         lambda x: 1/(1+x**2),   -1, 1,      np.pi/2),
    ]

    counts = np.array([10, 20, 50, 100, 200, 500, 1000])
    orders = [1, 3, 5]
    markers = {1: 'o', 3: 's', 5: '^'}
    repeats = 5  # повторов для замера времени

    for idx, (name, func, a, b, exact) in enumerate(integrals):
        print(f"\n[{idx+1}/4] {name}")
        print("-" * 70)

        # Словари для хранения времени: {(method, order): [times]}
        times = {}

        # Считаем ошибки и замеряем время
        errs_nc = {order: [] for order in orders}
        errs_g  = {order: [] for order in orders}

        for order in orders:
            times[('nc', order)] = []
            times[('g',  order)] = []

            for n in counts:
                # Ньютон-Котес
                t0 = time.perf_counter()
                for _ in range(repeats):
                    try:
                        r = integrator.Newton_Cotes(func, a, b, order, n)
                        err = abs(r - exact)
                    except Exception:
                        err = np.nan
                t1 = time.perf_counter()
                times[('nc', order)].append((t1 - t0) / repeats)
                errs_nc[order].append(err)

                # Гаусс
                t0 = time.perf_counter()
                for _ in range(repeats):
                    try:
                        r = integrator.Gauss_tensor(func, a, b, order, n)
                        if isinstance(r, np.ndarray):
                            r = r[0]
                        err = abs(r - exact)
                    except Exception:
                        err = np.nan
                t1 = time.perf_counter()
                times[('g', order)].append((t1 - t0) / repeats)
                errs_g[order].append(err)

        # Вывод таблицы времени
        print(f"{'Метод':<18} {'Пор.':<5} {'N=10':<12} {'N=100':<12} {'N=1000':<12}")
        for order in orders:
            nc = times[('nc', order)]
            g  = times[('g',  order)]
            print(f"{'Ньютон-Котес':<18} {order:<5} {nc[0]:<12.2e} {nc[3]:<12.2e} {nc[6]:<12.2e}")
            print(f"{'Гаусс':<18} {order:<5} {g[0]:<12.2e} {g[3]:<12.2e} {g[6]:<12.2e}")

        # График сходимости (отдельное окно)
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.set_title(name, fontsize=14, fontweight='bold')
        ax.set_xlabel(r"Число разбиений $N$")
        ax.set_ylabel(r"$\left| I - I_{\mathrm{точн}} \right|$")
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.grid(True, which='both', alpha=0.3)

        # Ньютон-Котес — чёрный
        for order in orders:
            ax.plot(counts, errs_nc[order], color='black', marker=markers[order],
                    linestyle='-', linewidth=1.5, markersize=7,
                    label=rf"Ньютон–Котес, пор. {order}" if order == 5 else None)

        # Гаусс — красный
        for order in orders:
            ax.plot(counts, errs_g[order], color='red', marker=markers[order],
                    linestyle='-', linewidth=1.5, markersize=7,
                    label=rf"Гаусс, пор. {order}" if order == 5 else None)

        from matplotlib.lines import Line2D
        main_leg = ax.legend(fontsize=9, loc='lower left', framealpha=0.9)
        ax.add_artist(main_leg)

        marker_legend = [
            Line2D([0], [0], color='gray', marker='o', linestyle='None',
                   markersize=8, label=r'порядок 1'),
            Line2D([0], [0], color='gray', marker='s', linestyle='None',
                   markersize=8, label=r'порядок 3'),
            Line2D([0], [0], color='gray', marker='^', linestyle='None',
                   markersize=8, label=r'порядок 5'),
        ]
        ax.legend(handles=marker_legend, fontsize=8, loc='upper right',
                  framealpha=0.9, title=r"маркер = порядок", title_fontsize=9)

        plt.tight_layout()
        plt.show()  # <-- каждое окно показывается отдельно


# ============================================================
# 2. Производительность ДПФ / БПФ
# ============================================================
def timeit(func, *args, repeats=3):
    best = float('inf')
    for _ in range(repeats):
        t0 = time.perf_counter()
        func(*args)
        best = min(best, time.perf_counter() - t0)
    return best


def test_fourier_perf():
    fourier = Fourier()
    rng = np.random.default_rng(42)

    sizes = [64, 128, 256, 512, 1024, 2048, 4096, 8192]
    t_dft, t_fft, t_np = [], [], []

    print("\n[Производительность Фурье]")
    print(f"{'N':>6} | {'ДПФ, с':>10} | {'БПФ, с':>10} | {'np.fft, с':>10}")
    print("-" * 50)

    for N in sizes:
        x = rng.standard_normal(N)
        td = timeit(fourier._dft, x)
        tf = timeit(fourier._fft, x)
        tn = timeit(np.fft.fft, x)
        t_dft.append(td)
        t_fft.append(tf)
        t_np.append(tn)
        print(f"{N:>6} | {td:>10.4f} | {tf:>10.4f} | {tn:>10.6f}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(r"Сравнение алгоритмов дискретного преобразования Фурье",
                 fontsize=14, fontweight='bold')

    ax = axes[0]
    ax.plot(sizes, t_dft, marker='o',
            label=r"Самописное ДПФ, $O(N^2)$", linewidth=2)
    ax.plot(sizes, t_fft, marker='s',
            label=r"Самописное БПФ (Кули–Тьюки), $O(N\log_2 N)$", linewidth=2)
    ax.plot(sizes, t_np, marker='^',
            label=r"NumPy FFT, $O(N\log_2 N)$", linewidth=2)
    ax.set_xlabel(r"Длина сигнала $N$")
    ax.set_ylabel(r"Время выполнения $t$, с")
    ax.set_title(r"Зависимость времени от $N$")
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(fontsize=10)

    ax = axes[1]
    speedup = np.array(t_dft) / np.array(t_fft)
    ax.plot(sizes, speedup, marker='o', color='red', linewidth=2)
    ax.set_xlabel(r"Длина сигнала $N$")
    ax.set_ylabel(r"Ускорение $\dfrac{t_{\mathrm{ДПФ}}}{t_{\mathrm{БПФ}}}$")
    ax.set_title(r"Во сколько раз БПФ быстрее ДПФ")
    ax.set_xscale('log', base=2)
    ax.grid(True, alpha=0.3)
    for N, s in zip(sizes, speedup):
        ax.annotate(rf"{s:.1f}$\times$", (N, s),
                    textcoords="offset points", xytext=(5, 5), fontsize=9)

    plt.tight_layout()
    plt.show()


# ============================================================
# 3. Точность ДПФ / БПФ на тестовом сигнале
# ============================================================
def test_fourier_accuracy():
    fourier = Fourier()

    N = 1024
    t = np.arange(N) / N
    x = np.sin(2 * np.pi * 50 * t) + 0.5 * np.sin(2 * np.pi * 120 * t)

    X_dft = np.abs(fourier._dft(x)) * (2 * np.pi)
    X_fft = np.abs(fourier._fft(x))
    X_np  = np.abs(np.fft.fft(x))

    k = np.arange(N)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        r"Спектр сигнала $x(t) = \sin(2\pi\cdot 50\,t) + 0.5\sin(2\pi\cdot 120\,t)$",
        fontsize=14, fontweight='bold')

    ax = axes[0]
    ax.plot(k, X_dft, label=r"ДПФ", alpha=0.7, linewidth=1.2)
    ax.plot(k, X_fft, label=r"БПФ", alpha=0.7, linewidth=1.2)
    ax.plot(k, X_np,  label=r"NumPy FFT", linestyle='--', linewidth=1.2)
    ax.set_xlabel(r"Номер бина $k$")
    ax.set_ylabel(r"$|X[k]|$")
    ax.set_title(r"Полный спектр ($0 \le k \le N$)")
    ax.set_xlim(0, N)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)

    ax = axes[1]
    ax.plot(k[:200], X_dft[:200], label=r"ДПФ",   alpha=0.7, linewidth=1.5)
    ax.plot(k[:200], X_fft[:200], label=r"БПФ",   alpha=0.7, linewidth=1.5)
    ax.plot(k[:200], X_np[:200],  label=r"NumPy", linestyle='--', linewidth=1.5)
    ax.axvline(50,  color='green', linestyle=':', alpha=0.6)
    ax.axvline(120, color='red',   linestyle=':', alpha=0.6)
    ax.text(52,  480, r"$k_1 = 50$",  color='green', fontsize=10)
    ax.text(122, 240, r"$k_2 = 120$", color='red',   fontsize=10)
    ax.set_xlabel(r"Номер бина $k$")
    ax.set_ylabel(r"$|X[k]|$")
    ax.set_title(r"Увеличение области пиков")
    ax.set_xlim(0, 200)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)

    plt.tight_layout()
    plt.show()


# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("Тесты численного интегрирования и преобразования Фурье")
    print("=" * 60)

    test_integrators()       # 4 отдельных окна + таблица времени в консоли
    test_fourier_perf()      # 1 окно
    test_fourier_accuracy()  # 1 окно

    print("\n✓ Все тесты завершены.")