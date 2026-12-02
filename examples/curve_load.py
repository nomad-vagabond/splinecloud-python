from splinecloud import load_model
import numpy as np
import matplotlib.pyplot as plt

curve_id = 'spl_t948CUlEQBqy'
spline = load_model(curve_id)
labels, data = spline.load_data()

X = np.linspace(0, 20, 100)
Y = spline(X)
x_data, y_data = data.T

plt.plot(X,Y)
plt.plot(x_data, y_data, 'o', color="grey")
plt.grid()
plt.xlabel(labels[0])
plt.ylabel(labels[1])
plt.show()
