from fourier import Fourier
import numpy as np
import matplotlib.pyplot as plt

f = Fourier()
func = lambda x: np.exp(-x)
plt.show()
ws, sp = f.analytical(func, 0, 1000, 0, 100, )
plt.plot(ws, sp)
plt.show()