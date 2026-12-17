import matplotlib
matplotlib.use('TkAgg')  # ОБЯЗАТЕЛЬНО ДО ОСТАЛЬНЫХ ИМПОРТОВ MATPLOTLIB

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import numpy as np
import sounddevice as sd

class View:
    def __init__(self, controller):
        self.controller = controller
        self.root = tk.Tk()
        self.root.title("Численный Фурье-анализ")
        self.root.geometry("600x400")
        self._create_main_menu()

    def _create_main_menu(self):
        for widget in self.root.winfo_children():
            widget.destroy()

        tk.Label(self.root, text="Выберите источник данных",
                 font=("Arial", 16)).pack(pady=30)

        btn_frame = tk.Frame(self.root)
        btn_frame.pack(pady=20)

        buttons = [
            ("Ввести функцию", self.controller.on_function_click),
            ("Чтение из файла", self.controller.on_file_click),
            ("Рисование", self.controller.on_draw_click),
            ("Ввод с микрофона", self.controller.on_mic_click)
        ]

        for text, cmd in buttons:
            tk.Button(btn_frame, text=text, command=cmd,
                      width=20, height=2, font=("Arial", 12)).pack(pady=10)

    def show_function_dialog(self, callback):
        dialog = tk.Toplevel(self.root)
        dialog.title("Настройки функции")
        dialog.geometry("400x420")

        tk.Label(dialog, text="Функция f(t):").pack(anchor='w', padx=10, pady=5)
        entry_func = tk.Entry(dialog, width=50)
        entry_func.insert(0, "sin(t) + 0.5*cos(3*t)")
        entry_func.pack(padx=10)

        tk.Label(dialog, text="Метод интегрирования:").pack(anchor='w', padx=10, pady=5)
        combo_method = ttk.Combobox(dialog, values=["Гаусс", "Ньютон-Котес"], state="readonly")
        combo_method.set("Гаусс")
        combo_method.pack(padx=10)

        tk.Label(dialog, text="Порядок метода (1-5):").pack(anchor='w', padx=10, pady=5)
        spin_order = tk.Spinbox(dialog, from_=1, to=5)
        spin_order.delete(0, tk.END)
        spin_order.insert(0, 5)
        spin_order.pack(padx=10)

        tk.Label(dialog, text="Интервал [a, b]:").pack(anchor='w', padx=10, pady=5)
        frame_ab = tk.Frame(dialog)
        frame_ab.pack(padx=10)
        entry_a = tk.Entry(frame_ab, width=10); entry_a.insert(0, "-10.0")
        entry_a.pack(side=tk.LEFT, padx=5)
        entry_b = tk.Entry(frame_ab, width=10); entry_b.insert(0, "10.0")
        entry_b.pack(side=tk.LEFT, padx=5)

        tk.Label(dialog, text="Диапазон частот [w_start, w_end]:").pack(anchor='w', padx=10, pady=5)
        frame_w = tk.Frame(dialog)
        frame_w.pack(padx=10)
        entry_ws = tk.Entry(frame_w, width=10); entry_ws.insert(0, "0.0")
        entry_ws.pack(side=tk.LEFT, padx=5)
        entry_we = tk.Entry(frame_w, width=10); entry_we.insert(0, "10.0")
        entry_we.pack(side=tk.LEFT, padx=5)

        tk.Label(dialog, text="Точек по частоте / разбиений:").pack(anchor='w', padx=10, pady=5)
        frame_n = tk.Frame(dialog)
        frame_n.pack(padx=10)
        entry_wp = tk.Entry(frame_n, width=10); entry_wp.insert(0, "500")
        entry_wp.pack(side=tk.LEFT, padx=5)
        entry_sp = tk.Entry(frame_n, width=10); entry_sp.insert(0, "500")
        entry_sp.pack(side=tk.LEFT, padx=5)

        def on_submit():
            try:
                params = {
                    'expr': entry_func.get(), 'method': combo_method.get(),
                    'order': int(spin_order.get()),
                    'a': float(entry_a.get()), 'b': float(entry_b.get()),
                    'w_start': float(entry_ws.get()), 'w_end': float(entry_we.get()),
                    'w_points': int(entry_wp.get()), 'splitting': int(entry_sp.get())
                }
                dialog.destroy()
                callback(params)
            except ValueError:
                messagebox.showerror("Ошибка", "Проверьте числовые значения!")

        tk.Button(dialog, text="Применить", command=on_submit).pack(pady=20)

    def show_drawing_window(self, callback):
        dialog = tk.Toplevel(self.root)
        dialog.title("Рисование функции")
        dialog.geometry("700x500")

        canvas_width = 650
        canvas_height = 400
        canvas = tk.Canvas(dialog, bg='white', width=canvas_width, height=canvas_height)
        canvas.pack(pady=10)

        # === ПАРАМЕТРЫ СИСТЕМЫ КООРДИНАТ ===
        axis_x = 50  # Начало координат по X (ось Y проходит здесь)
        axis_y = canvas_height // 2  # Начало координат по Y (ось X проходит здесь, середина)
        unit_y = 80  # Расстояние от 0 до +1 или -1 по Y (в пикселях)
        unit_x = canvas_width - axis_x  # Вся длина по X = T (в пикселях)

        # === СЕТКА ===
        # По Y: каждые 0.5 единицы (unit_y/2 = 40 пикселей)
        for i in range(0, canvas_height, unit_y // 2):
            color = 'lightgray' if i != axis_y else 'red'
            width = 1 if i != axis_y else 2
            canvas.create_line(0, i, canvas_width, i, fill=color, width=width, dash=(2, 2) if i != axis_y else None)
        
        # По X: каждые 0.1T (unit_x/10 пикселей)
        for i in range(axis_x, canvas_width, unit_x // 10):
            color = 'lightgray' if i != axis_x else 'blue'
            width = 1 if i != axis_x else 2
            canvas.create_line(i, 0, i, canvas_height, fill=color, width=width, dash=(2, 2) if i != axis_x else None)

        # === ОСИ ===
        # Ось X (горизонтальная, красная) — проходит через y=0
        canvas.create_line(axis_x, axis_y, canvas_width, axis_y, fill='red', width=2)
        canvas.create_text(canvas_width - 40, axis_y - 15, text="t (время)", fill='red', font=('Arial', 10, 'bold'))
        
        # Ось Y (вертикальная, синяя) — проходит через x=0
        canvas.create_line(axis_x, 0, axis_x, canvas_height, fill='blue', width=2)
        canvas.create_text(axis_x + 40, 15, text="f(t)", fill='blue', font=('Arial', 10, 'bold'))

        # === МЕТКИ НА ОСИ Y ===
        # +1, +0.5, 0, -0.5, -1
        y_labels = [(1.0, "+1"), (0.5, "+0.5"), (0.0, "0"), (-0.5, "-0.5"), (-1.0, "-1")]
        for value, label in y_labels:
            y_pos = axis_y - int(value * unit_y)
            canvas.create_text(axis_x - 20, y_pos, text=label, fill='black', font=('Arial', 9))
            # Маленькая чёрточка на оси
            canvas.create_line(axis_x - 5, y_pos, axis_x + 5, y_pos, fill='black', width=1)

        # === МЕТКИ НА ОСИ X ===
        # 0, 0.2T, 0.4T, 0.6T, 0.8T, 1.0T
        x_labels = [(0.0, "0"), (0.2, "0.2T"), (0.4, "0.4T"), (0.6, "0.6T"), (0.8, "0.8T"), (1.0, "T")]
        for value, label in x_labels:
            x_pos = axis_x + int(value * unit_x)
            canvas.create_text(x_pos, axis_y + 20, text=label, fill='black', font=('Arial', 9))
            # Маленькая чёрточка на оси
            canvas.create_line(x_pos, axis_y - 5, x_pos, axis_y + 5, fill='black', width=1)

        points = []

        def draw(event):
            x, y = event.x, event.y
            x = max(axis_x, min(x, canvas_width))  # Ограничиваем рисование справа от оси Y
            y = max(0, min(y, canvas_height))
            points.append((x, y))
            if len(points) > 1:
                canvas.create_line(points[-2], points[-1], fill='black', width=2)

        canvas.bind("<B1-Motion>", draw)
        canvas.bind("<Button-1>", draw)

        def finish():
            dialog.destroy()
            if not points:
                callback(None, None)
                return

            pts = np.array(sorted(points, key=lambda p: p[0]))
            x_vals = np.linspace(axis_x, canvas_width, 2048)
            y_vals = np.interp(x_vals, pts[:, 0], pts[:, 1])
            
            # Нормализация: ось посередине = 0, верх = +1, низ = -1
            signal = (axis_y - y_vals) / unit_y
            
            # Вычитаем среднее (убираем DC-компоненту)
            signal = signal - np.mean(signal)
            
            callback(x_vals, signal)

        tk.Button(dialog, text="Завершить рисование", command=finish).pack(pady=10)
        tk.Label(dialog, text="Красная линия — ось времени (y=0). Синяя — ось значений (x=0).", fg='gray').pack()
    
    def show_mic_window(self, callback):
        dialog = tk.Toplevel(self.root)
        dialog.title("Анализ микрофона в реальном времени")
        dialog.geometry("800x700")

        # === Верхняя панель с настройками ===
        settings_frame = tk.Frame(dialog)
        settings_frame.pack(pady=10, fill=tk.X, padx=20)

        tk.Label(settings_frame, text="Интервал обновления (мс):",
                font=("Arial", 11)).pack(side=tk.LEFT, padx=5)
        interval_var = tk.StringVar(value="250")
        interval_spin = tk.Spinbox(
            settings_frame, from_=100, to=2000, increment=50,
            textvariable=interval_var, width=8, font=("Arial", 11)
        )
        interval_spin.pack(side=tk.LEFT, padx=5)

        # Label для доминантной частоты
        freq_label = tk.Label(
            dialog, text="Доминантная частота: -- Гц",
            font=("Arial", 16, "bold"), fg="darkblue"
        )
        freq_label.pack(pady=5)

        # === График ===
        fig = Figure(figsize=(9, 4.5), dpi=100)
        ax = fig.add_subplot(111)
        ax.set_title("Спектр в реальном времени")
        ax.set_xlabel("Частота (Гц)")
        ax.set_ylabel("Амплитуда")
        ax.grid(True, which='both', ls='--', alpha=0.5)
        
        # Логарифмическая шкала по X, фиксированный диапазон 1-20000 Гц
        ax.set_xscale('log')
        ax.set_xlim(1, 20000)
        # Красивые деления для логарифмической шкалы
        ax.set_xticks([10, 100, 1000, 10000])
        ax.set_xticklabels(['10', '100', '1k', '10k'])

        canvas = FigureCanvasTkAgg(fig, master=dialog)
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10)

        from matplotlib.backends.backend_tkagg import NavigationToolbar2Tk
        toolbar = NavigationToolbar2Tk(canvas, dialog)
        toolbar.update()
        toolbar.pack(side=tk.BOTTOM, fill=tk.X)

        # === Параметры ===
        fs = 44100
        buffer_seconds = 3
        buffer_size = fs * buffer_seconds
        buffer = np.zeros(buffer_size, dtype='float32')
        buffer_pos = 0
        running = [False]
        stream = [None]

        def audio_callback(indata, frames, time_info, status):
            nonlocal buffer_pos
            if status:
                print(status, file=__import__('sys').stderr)
            data = indata[:, 0]
            end_pos = buffer_pos + len(data)
            if end_pos <= buffer_size:
                buffer[buffer_pos:end_pos] = data
            else:
                overflow = end_pos - buffer_size
                buffer[buffer_pos:] = data[:buffer_size - buffer_pos]
                buffer[:overflow] = data[buffer_size - buffer_pos:]
            buffer_pos = end_pos % buffer_size

        def update_spectrum():
            if not running[0]:
                return
            
            # Считываем актуальный интервал из поля ввода
            try:
                update_interval_ms = int(interval_var.get())
                update_interval_ms = max(100, min(2000, update_interval_ms))
            except ValueError:
                update_interval_ms = 250
            
            chunk_size = int(fs * update_interval_ms / 1000)
            # Округляем до степени 2 для быстрого FFT
            chunk_size_padded = 1
            while chunk_size_padded < chunk_size:
                chunk_size_padded *= 2

            # Берём последние chunk_size_padded сэмплов из кольцевого буфера
            start = (buffer_pos - chunk_size_padded) % buffer_size
            if start + chunk_size_padded <= buffer_size:
                chunk = buffer[start:start + chunk_size_padded]
            else:
                overflow = start + chunk_size_padded - buffer_size
                chunk = np.concatenate([buffer[start:], buffer[:overflow]])

            # Вычитаем среднее (убираем DC)
            chunk = chunk - np.mean(chunk)

            # Применяем окно Ханна для уменьшения спектральных утечек
            window = np.hanning(len(chunk))
            chunk_windowed = chunk * window

            # FFT
            spectrum = np.abs(np.fft.rfft(chunk_windowed))
            freqs = np.fft.rfftfreq(len(chunk_windowed), d=1.0 / fs)

            # Фильтруем частоты для отображения (1-20000 Гц)
            mask = (freqs >= 1) & (freqs <= 20000)
            freqs_plot = freqs[mask]
            spectrum_plot = spectrum[mask]

            # Обновляем график
            ax.clear()
            ax.set_title("Спектр в реальном времени")
            ax.set_xlabel("Частота (Гц)")
            ax.set_ylabel("Амплитуда")
            ax.grid(True, which='both', ls='--', alpha=0.5)
            ax.set_xscale('log')
            ax.set_xlim(1, 20000)
            ax.set_xticks([10, 100, 1000, 10000])
            ax.set_xticklabels(['10', '100', '1k', '10k'])

            if len(freqs_plot) > 0:
                ax.plot(freqs_plot, spectrum_plot, color='blue', linewidth=0.8)

            # Доминантная частота (пропускаем 0 Гц и очень низкие)
            if len(spectrum) > 1:
                # Ищем максимум в диапазоне 20-20000 Гц
                search_mask = (freqs >= 20) & (freqs <= 20000)
                if np.any(search_mask):
                    search_spectrum = spectrum.copy()
                    search_spectrum[~search_mask] = 0
                    dominant_idx = np.argmax(search_spectrum)
                    dominant_freq = freqs[dominant_idx]
                    freq_label.config(
                        text=f"Доминантная частота: {dominant_freq:.1f} Гц"
                    )
                else:
                    freq_label.config(text="Доминантная частота: -- Гц")

            canvas.draw()
            # Планируем следующее обновление с актуальным интервалом
            dialog.after(update_interval_ms, update_spectrum)

        def start_stop():
            if not running[0]:
                try:
                    update_interval_ms = int(interval_var.get())
                    update_interval_ms = max(100, min(2000, update_interval_ms))
                    chunk_size = int(fs * update_interval_ms / 1000)
                    
                    stream[0] = sd.InputStream(
                        samplerate=fs, channels=1, dtype='float32',
                        blocksize=max(256, chunk_size // 8),
                        callback=audio_callback
                    )
                    stream[0].start()
                    running[0] = True
                    btn.config(text="⏹ Стоп")
                    interval_spin.config(state='disabled')  # Блокируем изменение во время работы
                    update_spectrum()
                except Exception as e:
                    messagebox.showerror("Ошибка микрофона", str(e))
            else:
                running[0] = False
                if stream[0]:
                    stream[0].stop()
                    stream[0].close()
                btn.config(text="▶ Старт")
                interval_spin.config(state='normal')  # Разблокируем изменение

        btn = tk.Button(
            dialog, text="▶ Старт", command=start_stop,
            width=20, font=("Arial", 12)
        )
        btn.pack(pady=10)

        def on_close():
            running[0] = False
            if stream[0]:
                try:
                    stream[0].stop()
                    stream[0].close()
                except Exception:
                    pass
            dialog.destroy()

        dialog.protocol("WM_DELETE_WINDOW", on_close)

    def show_file_dialog(self, callback):
        filepath = filedialog.askopenfilename(
            title="Выберите файл с сигналом",
            filetypes=[("Text files", "*.txt *.csv *.dat"), ("All files", "*.*")]
        )
        if filepath:
            try:
                # Пробуем разные разделители
                data = None
                for delimiter in [',', '\t', ' ', None]:
                    try:
                        data = np.loadtxt(filepath, delimiter=delimiter)
                        if data.ndim == 2 and data.shape[1] >= 2:
                            break
                    except:
                        continue
                
                if data is None:
                    raise ValueError("Не удалось прочитать файл")
                
                if data.ndim == 1:
                    # Один столбец - только f(x), генерируем x автоматически
                    xs = np.arange(len(data))
                    ys = data
                elif data.ndim == 2:
                    if data.shape[1] >= 2:
                        # Два столбца: x и f(x)
                        xs = data[:, 0]
                        ys = data[:, 1]
                    else:
                        xs = np.arange(len(data))
                        ys = data[:, 0]
                else:
                    raise ValueError("Неподдерживаемый формат файла")
                
                callback(xs, ys)
            except Exception as e:
                messagebox.showerror("Ошибка файла", f"Не удалось прочитать файл:\n{e}")
                callback(None, None)

    def show_plot(self, title, x_data, y_data,
                  x_label="Частота", y_label="|F(w)|^2", auto_xlim=True):
        plot_window = tk.Toplevel(self.root)
        plot_window.title(title)
        plot_window.geometry("700x500")

        fig = Figure(figsize=(7, 5), dpi=100)
        ax = fig.add_subplot(111)
        ax.plot(x_data, y_data, color='blue')
        ax.set_title(title)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.grid(True)

        if auto_xlim and len(y_data) > 0:
            max_val = np.max(y_data)
            if max_val > 0:
                threshold = max_val * 0.02
                above_threshold = np.where(y_data >= threshold)[0]
                if len(above_threshold) > 0:
                    last_idx = above_threshold[-1]
                    x_max = x_data[last_idx]
                    x_range = x_max - x_data[0]
                    x_max_padded = x_max + x_range * 0.1
                    ax.set_xlim(x_data[0], x_max_padded)

        canvas = FigureCanvasTkAgg(fig, master=plot_window)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        toolbar = NavigationToolbar2Tk(canvas, plot_window)
        toolbar.update()
        toolbar.pack(side=tk.BOTTOM, fill=tk.X)

        def on_scroll(event):
            if event.inaxes != ax:
                return
            if event.button == 'up':
                scale_factor = 0.9
            elif event.button == 'down':
                scale_factor = 1.1
            else:
                return

            xlim = ax.get_xlim()
            ylim = ax.get_ylim()
            x_center = event.xdata
            y_center = event.ydata

            x_range = (xlim[1] - xlim[0]) * scale_factor
            y_range = (ylim[1] - ylim[0]) * scale_factor

            new_xlim = [x_center - x_range / 2, x_center + x_range / 2]
            new_ylim = [y_center - y_range / 2, y_center + y_range / 2]

            ax.set_xlim(new_xlim)
            ax.set_ylim(new_ylim)
            canvas.draw()

        canvas.mpl_connect('scroll_event', on_scroll)

        tk.Button(plot_window, text="В главное меню",
                  command=plot_window.destroy).pack(pady=10)