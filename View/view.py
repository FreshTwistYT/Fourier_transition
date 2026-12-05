import matplotlib
matplotlib.use('TkAgg')   # <-- ОБЯЗАТЕЛЬНО, иначе на macOS окно не появится

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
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

        tk.Label(dialog, text="Функция f(t) (как в Wolfram Alpha):").pack(
            anchor='w', padx=10, pady=5)
        entry_func = tk.Entry(dialog, width=50)
        entry_func.insert(0, "sin(t) + 0.5*cos(3*t)")
        entry_func.pack(padx=10)

        tk.Label(dialog, text="Метод интегрирования:").pack(
            anchor='w', padx=10, pady=5)
        combo_method = ttk.Combobox(
            dialog, values=["Гаусс", "Ньютон-Котес"], state="readonly"
        )
        combo_method.set("Гаусс")
        combo_method.pack(padx=10)

        tk.Label(dialog, text="Порядок метода (1-5):").pack(
            anchor='w', padx=10, pady=5)
        spin_order = tk.Spinbox(dialog, from_=1, to=5)
        spin_order.delete(0, tk.END)
        spin_order.insert(0, 5)
        spin_order.pack(padx=10)

        tk.Label(dialog, text="Интервал интегрирования [a, b]:").pack(
            anchor='w', padx=10, pady=5)
        frame_ab = tk.Frame(dialog)
        frame_ab.pack(padx=10)
        entry_a = tk.Entry(frame_ab, width=10); entry_a.insert(0, "-10.0")
        entry_a.pack(side=tk.LEFT, padx=5)
        entry_b = tk.Entry(frame_ab, width=10); entry_b.insert(0, "10.0")
        entry_b.pack(side=tk.LEFT, padx=5)

        tk.Label(dialog, text="Диапазон частот [w_start, w_end]:").pack(
            anchor='w', padx=10, pady=5)
        frame_w = tk.Frame(dialog)
        frame_w.pack(padx=10)
        entry_ws = tk.Entry(frame_w, width=10); entry_ws.insert(0, "0.0")
        entry_ws.pack(side=tk.LEFT, padx=5)
        entry_we = tk.Entry(frame_w, width=10); entry_we.insert(0, "10.0")
        entry_we.pack(side=tk.LEFT, padx=5)

        tk.Label(dialog, text="Число точек по частоте / разбиений:").pack(
            anchor='w', padx=10, pady=5)
        frame_n = tk.Frame(dialog)
        frame_n.pack(padx=10)
        entry_wp = tk.Entry(frame_n, width=10); entry_wp.insert(0, "500")
        entry_wp.pack(side=tk.LEFT, padx=5)
        entry_sp = tk.Entry(frame_n, width=10); entry_sp.insert(0, "500")
        entry_sp.pack(side=tk.LEFT, padx=5)

        def on_submit():
            try:
                params = {
                    'expr': entry_func.get(),
                    'method': combo_method.get(),
                    'order': int(spin_order.get()),
                    'a': float(entry_a.get()),
                    'b': float(entry_b.get()),
                    'w_start': float(entry_ws.get()),
                    'w_end': float(entry_we.get()),
                    'w_points': int(entry_wp.get()),
                    'splitting': int(entry_sp.get())
                }
                dialog.destroy()
                callback(params)
            except ValueError:
                messagebox.showerror("Ошибка", "Проверьте числовые значения!")

        tk.Button(dialog, text="Применить", command=on_submit).pack(pady=20)

    def show_drawing_window(self, callback):
        dialog = tk.Toplevel(self.root)
        dialog.title("Рисование функции")
        dialog.geometry("600x400")

        canvas_width = 580
        canvas_height = 300
        canvas = tk.Canvas(dialog, bg='white', width=canvas_width, height=canvas_height)
        canvas.pack(pady=10)

        # Рисуем систему координат
        # Ось X (горизонтальная) — посередине холста
        axis_y = canvas_height // 2
        canvas.create_line(0, axis_y, canvas_width, axis_y, fill='gray', dash=(5, 5))
        canvas.create_text(canvas_width - 20, axis_y - 10, text="X", fill='gray')
    
        # Ось Y (вертикальная) — слева
        axis_x = 20
        canvas.create_line(axis_x, 0, axis_x, canvas_height, fill='gray', dash=(5, 5))
        canvas.create_text(axis_x + 10, 10, text="Y", fill='gray')
    
        # Отметка нуля
        canvas.create_text(axis_x + 15, axis_y + 15, text="0", fill='red', font=('Arial', 10, 'bold'))
    
        # Сетка для удобства
        for i in range(0, canvas_width, 50):
            canvas.create_line(i, 0, i, canvas_height, fill='lightgray', dash=(2, 2))
        for i in range(0, canvas_height, 50):
            canvas.create_line(0, i, canvas_width, i, fill='lightgray', dash=(2, 2))

        points = []

        def draw(event):
            x, y = event.x, event.y
            points.append((x, y))
            if len(points) > 1:
                canvas.create_line(points[-2], points[-1], fill='black', width=2)

        canvas.bind("<B1-Motion>", draw)

        def finish():
            dialog.destroy()
            if not points:
                callback(None, None)
                return

            pts = np.array(sorted(points, key=lambda p: p[0]))
            x_vals = np.linspace(0, canvas_width, 512)
            y_vals = np.interp(x_vals, pts[:, 0], pts[:, 1])
        
            # Инвертируем Y (в canvas Y идет сверху вниз) и нормализуем
            # axis_y — это ноль, поэтому вычитаем его
            signal = (axis_y - y_vals) / (canvas_height // 2)
            callback(x_vals, signal)

        tk.Button(dialog, text="Завершить рисование",
              command=finish).pack(pady=10)
    def show_mic_window(self, callback):
        dialog = tk.Toplevel(self.root)
        dialog.title("Запись с микрофона")
        dialog.geometry("300x150")

        tk.Label(dialog, text="Нажмите для записи (3 секунды)").pack(pady=10)

        def record():
            try:
                fs = 44100
                duration = 3
                recording = sd.rec(int(duration * fs), samplerate=fs,
                                   channels=1, dtype='float32')
                sd.wait()
                xs = np.arange(len(recording)) / fs
                dialog.destroy()
                callback(xs, recording.flatten())
            except Exception as e:
                messagebox.showerror("Ошибка микрофона", str(e))
                dialog.destroy()
                callback(None, None)

        tk.Button(dialog, text="Начать запись",
                  command=record, width=20).pack(pady=20)

    def show_file_dialog(self, callback):
        filepath = filedialog.askopenfilename(
            title="Выберите файл с сигналом",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if filepath:
            try:
                data = np.loadtxt(filepath, delimiter=',')
                xs = np.arange(len(data)) / 1000.0  # условно 1000 Гц
                callback(xs, data)
            except Exception as e:
                messagebox.showerror("Ошибка файла",
                                     f"Не удалось прочитать файл:\n{e}")
                callback(None, None)

    def show_plot(self, title, x_data, y_data,
                x_label="Частота", y_label="|F(w)|^2"):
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

        canvas = FigureCanvasTkAgg(fig, master=plot_window)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Добавляем панель инструментов (zoom, pan, home)
        from matplotlib.backends.backend_tkagg import NavigationToolbar2Tk
        toolbar = NavigationToolbar2Tk(canvas, plot_window)
        toolbar.update()
        toolbar.pack(side=tk.BOTTOM, fill=tk.X)

        # Добавляем zoom колесиком мыши
        def on_scroll(event):
            if event.inaxes != ax:
                return
        
        # Определяем направление зума
            if event.button == 'up':
                scale_factor = 0.9  # приближение
            elif event.button == 'down':
                scale_factor = 1.1  # отдаление
            else:
                return

            # Получаем текущие пределы осей
            xlim = ax.get_xlim()
            ylim = ax.get_ylim()

            # Вычисляем центр зума (позиция мыши в координатах графика)
            x_center = event.xdata
            y_center = event.ydata

            # Вычисляем новые пределы
            x_range = (xlim[1] - xlim[0]) * scale_factor
            y_range = (ylim[1] - ylim[0]) * scale_factor

            new_xlim = [x_center - x_range / 2, x_center + x_range / 2]
            new_ylim = [y_center - y_range / 2, y_center + y_range / 2]

            # Применяем новые пределы
            ax.set_xlim(new_xlim)
            ax.set_ylim(new_ylim)
            canvas.draw()

        # Привязываем обработчик к колесику мыши
        canvas.mpl_connect('scroll_event', on_scroll)

        # Кнопка возврата в главное меню
        tk.Button(plot_window, text="В главное меню",
                  command=plot_window.destroy).pack(pady=10)