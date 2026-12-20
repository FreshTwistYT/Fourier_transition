import sys
import os

# Добавляем текущую папку в пути поиска модулей
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from Controller.Controls import Controller

if __name__ == "__main__":
    app = Controller()
    app.run()