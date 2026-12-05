import numpy as np
from Core.integrating import Integrator


class Fourier:
    def __init__(self):
        self.integrator = Integrator()

    def analytical(self, func, a, b, start, end, w_points=1000,
                   integration_splitting=1000, integration_order=5):
        """
        Непрерывное преобразование Фурье через численное интегрирование.
        Вычисляет F(w) = integral_{a}^{b} f(x) * exp(-i*w*x) dx
        для w из диапазона [start, end].
        """
        ws = np.linspace(start, end, w_points)
        ws_3d = ws[:, np.newaxis, np.newaxis]
        grand_function_real = lambda x: func(x) * np.cos(ws_3d * x)
        grand_function_im = lambda x: -func(x) * np.sin(ws_3d * x)
        I_r = self.integrator.Gauss_tensor(
            grand_function_real, a, b, integration_order, integration_splitting
        )
        I_im = self.integrator.Gauss_tensor(
            grand_function_im, a, b, integration_order, integration_splitting
        )
        spectrum = I_r**2 + I_im**2
        return (ws, spectrum)

    def discret(self, xs, ys, method="БПФ"):
        """
        Дискретное преобразование Фурье.
        xs — массив значений аргумента (используется для вычисления частот),
        ys — массив значений сигнала.
        method: "ДПФ" или "БПФ".
        Возвращает (частоты, спектр_мощности).
        """
        N = len(ys)
        if N == 0:
            return np.array([]), np.array([])

        # Определяем шаг дискретизации
        if N > 1:
            dt = (xs[-1] - xs[0]) / (N - 1)
        else:
            dt = 1.0

        # Для БПФ длина сигнала должна быть степенью 2
        if method == "БПФ":
            N_padded = 1
            while N_padded < N:
                N_padded *= 2
            if N_padded != N:
                ys_padded = np.zeros(N_padded, dtype=complex)
                ys_padded[:N] = ys
                ys = ys_padded
                N = N_padded
            spectrum_complex = self._fft(ys)
        else:  # ДПФ
            spectrum_complex = self._dft(ys)

        # Частоты
        freqs = np.fft.fftfreq(N, d=dt)
        # Берём только положительную часть спектра
        half = N // 2
        freqs = freqs[:half]
        spectrum_power = np.abs(spectrum_complex[:half])**2

        return freqs, spectrum_power

    def _dft(self, x):
        """Самописное прямое ДПФ (O(N^2))."""
        N = len(x)
        n = np.arange(N)
        k = n.reshape((N, 1))
        # Матрица преобразования W_{kn} = exp(-2*pi*i*k*n/N)
        W = np.exp(-2j * np.pi * k * n / N)
        return W @ x

    def _fft(self, x):
        """Самописное БПФ (алгоритм Кули-Тьюки, radix-2, O(N log N))."""
        N = len(x)
        if N <= 1:
            return np.array(x, dtype=complex)

        # Рекурсивное разделение на чётные и нечётные индексы
        even = self._fft(x[0::2])
        odd = self._fft(x[1::2])

        # "Бабочка"
        T = np.exp(-2j * np.pi * np.arange(N // 2) / N) * odd
        return np.concatenate([even + T, even - T])