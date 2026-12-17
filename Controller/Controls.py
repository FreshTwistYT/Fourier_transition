import numpy as np

class Controller:
    def __init__(self):
        from Core.core import Core
        from View.view import View

        self.core = Core()
        self.view = View(self)

    def run(self):
        self.view.root.mainloop()

    def on_function_click(self):
        def handle_params(params):
            try:
                ws, spectrum = self.core.process_function(
                    params['expr'], params['method'], params['order'],
                    params['a'], params['b'],
                    params['w_start'], params['w_end'],
                    params['w_points'], params['splitting']
                )
                self.view.show_plot(
                    "Спектр функции (аналитический метод)",
                    ws, spectrum,
                    x_label="Частота w",
                    y_label="|F(w)|^2"
                )
            except Exception as e:
                from tkinter import messagebox
                messagebox.showerror("Ошибка вычислений", str(e))

        self.view.show_function_dialog(handle_params)

    def on_file_click(self):
        def handle_data(xs, signal):
            if signal is not None:
                # Вычисляем реальную частоту дискретизации из исходных данных
                if len(xs) > 1:
                    dt_original = (xs[-1] - xs[0]) / (len(xs) - 1)
                    fs_original = 1.0 / dt_original
                else:
                    fs_original = 1000.0
                
                # Интерполяция для увеличения количества точек
                from scipy.interpolate import interp1d
                N_target = 4096
                xs_fine = np.linspace(xs[0], xs[-1], N_target)
                interp_func = interp1d(xs, signal, kind='cubic', fill_value='extrapolate')
                signal_fine = interp_func(xs_fine)
                
                # Пересчитываем частоту дискретизации для интерполированного сигнала
                dt_fine = (xs_fine[-1] - xs_fine[0]) / (len(xs_fine) - 1)
                fs_fine = 1.0 / dt_fine
                
                freqs, spectrum = self.core.process_discrete(
                    signal_fine, sample_rate=fs_fine, method="БПФ"
                )
                self.view.show_plot(
                    "Спектр сигнала из файла (БПФ)",
                    freqs, spectrum,
                    x_label="Частота",
                    auto_xlim=True
                )

        self.view.show_file_dialog(handle_data)
    def on_draw_click(self):
        def handle_signal(xs, signal):
            if signal is not None:
                # Вычитаем среднее (убираем DC-компоненту)
                signal_centered = signal - np.mean(signal)
                
                freqs, spectrum = self.core.process_discrete(
                    signal_centered, sample_rate=len(signal_centered), method="БПФ"
                )
                
                # Нормализуем спектр для наглядности
                if len(spectrum) > 0:
                    max_val = np.max(spectrum)
                    if max_val > 0:
                        spectrum_norm = spectrum / max_val
                    else:
                        spectrum_norm = spectrum
                else:
                    spectrum_norm = spectrum
                
                self.view.show_plot(
                    "Спектр нарисованной функции (БПФ)",
                    freqs, spectrum_norm,
                    x_label="Частота",
                    y_label="|F(w)|^2 (норм.)",
                    auto_xlim=True  # Теперь автоподбор работает хорошо, т.к. точек много
                )

        self.view.show_drawing_window(handle_signal)

    def on_mic_click(self):
        def handle_audio(xs, signal):
            # Этот коллбек не используется в реальном времени, 
            # так как микрофон обрабатывается внутри View
            pass

        self.view.show_mic_window(handle_audio)