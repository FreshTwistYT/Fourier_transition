import sys
import os

# ВАЖНО: добавляем текущую папку в пути поиска модулей
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("1. Импортирую Controller...", flush=True)
from Controller.Controls import Controller

print("2. Создаю приложение...", flush=True)
app = Controller()

print("3. Запускаю окно...", flush=True)
app.run()

print("4. Готово.", flush=True)