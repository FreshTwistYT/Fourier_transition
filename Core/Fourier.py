import numpy as np
from Core.integrating import Integrator


class Fourier:
    def __init__(self):
        self.integrator = Integrator()

    def analytical(self, func, a, b, start, end, w_points=1000,
                   integration_splitting=1000, integration_order=5):
        """
        Непрерывное преобразование Фурье с коэффициентом 1/(2π):
        F(ω) = (1/2π) ∫ f(t) e^{-iωt} dt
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
        
        # Коэффициент 1/(2π)
        normalization = 1.0 / (2 * np.pi)
        I_r *= normalization
        I_im *= normalization
        
        spectrum = I_r**2 + I_im**2
        return (ws, spectrum)

    def discret(self, xs, ys, method="БПФ"):
        N = len(ys)
        if N == 0:
            return np.array([]), np.array([])

        if N > 1:
            dt = (xs[-1] - xs[0]) / (N - 1)
        else:
            dt = 1.0

        if method == "БПФ":
            target = max(16384, N * 64)
            N_padded = 1
            while N_padded < target:
                N_padded *= 2

            ys_padded = np.zeros(N_padded, dtype=float)
            ys_padded[:N] = ys

            spectrum_complex = self._fft(ys_padded)
            half = N_padded // 2 + 1
            spectrum_complex = spectrum_complex[:half]
            freqs = np.fft.rfftfreq(N_padded, d=dt) * 2 * np.pi
        else:
            spectrum_complex = self._dft(ys)
            freqs = np.fft.fftfreq(N, d=dt) * 2 * np.pi
            half = N // 2 + 1
            freqs = freqs[:half]
            spectrum_complex = spectrum_complex[:half]

        # Нормировка: умножаем на dt (переход от суммы к интегралу) и делим на 2π
        spectrum_complex *= (dt / (2 * np.pi))

        spectrum_power = np.abs(spectrum_complex)**2
        return freqs, spectrum_power

    def _dft(self, x):
        """
        Самописное прямое ДПФ (матричное умножение, O(N²)):
        X[k] = (1/2π) Σ x[n] e^{-i2πkn/N}
        """
        N = len(x)
        n = np.arange(N)
        k = n.reshape((N, 1))
        W = np.exp(-2j * np.pi * k * n / N)
        return (W @ x) / (2 * np.pi)

    def _fft(self, x):
        """
        Самописное БПФ по алгоритму Кули-Тьюки (radix-2, O(N log N)).
        Требует, чтобы длина x была степенью двойки.
        """
        N = len(x)
        if N <= 1:
            return np.array(x, dtype=complex)
        
        # Рекурсивное разделение на чётные и нечётные индексы
        even = self._fft(x[0::2])
        odd = self._fft(x[1::2])
        
        # Формула "бабочки"
        T = np.exp(-2j * np.pi * np.arange(N // 2) / N) * odd
        return np.concatenate([even + T, even - T])