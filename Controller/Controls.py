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
                freqs, spectrum = self.core.process_discrete(
                    signal, sample_rate=1000.0, method="БПФ"
                )
                self.view.show_plot(
                    "Спектр сигнала из файла (БПФ)",
                    freqs, spectrum
                )

        self.view.show_file_dialog(handle_data)

    def on_draw_click(self):
        def handle_signal(xs, signal):
            if signal is not None:
                # Для нарисованного сигнала — условная частота дискретизации
                fs = 512.0
                freqs, spectrum = self.core.process_discrete(
                    signal, sample_rate=fs, method="БПФ"
                )
                self.view.show_plot(
                    "Спектр нарисованной функции (БПФ)",
                    freqs, spectrum
                )

        self.view.show_drawing_window(handle_signal)

    def on_mic_click(self):
        def handle_audio(xs, signal):
            if signal is not None:
                fs = 44100.0
                freqs, spectrum = self.core.process_discrete(
                    signal, sample_rate=fs, method="БПФ"
                )
                self.view.show_plot(
                    "Спектр звука с микрофона (БПФ)",
                    freqs, spectrum
                )

        self.view.show_mic_window(handle_audio)