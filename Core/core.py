import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import parse_expr
from Core.fourier import Fourier


class Core:
    def __init__(self):
        self.t = sp.Symbol('t')
        self.fourier = Fourier()

    def process_function(self, expr_str, method, order, a, b,
                         w_start, w_end, w_points, splitting):
        """
        Вычисляет непрерывный спектр функции через интеграл Фурье.
        """
        try:
            expr = parse_expr(expr_str, local_dict={'t': self.t})
            f_lambdified = sp.lambdify(self.t, expr, modules=['numpy'])
        except Exception as e:
            raise ValueError(f"Ошибка парсинга функции: {e}")

        # Для аналитического метода всегда используем Гаусса (как в Fourier.analytical)
        ws, spectrum = self.fourier.analytical(
            f_lambdified, a, b, w_start, w_end,
            w_points=w_points,
            integration_splitting=splitting,
            integration_order=order
        )
        return ws, spectrum

    def process_discrete(self, signal, sample_rate, method="БПФ"):
        """
        Вычисляет спектр дискретного сигнала через ДПФ или БПФ.
        """
        N = len(signal)
        xs = np.arange(N) / sample_rate
        freqs, spectrum = self.fourier.discret(xs, signal, method=method)
        return freqs, spectrum