#!/usr/bin/env python3
import numpy as np
import matplotlib.pyplot as plt

x_values = np.linspace(1, 1000, 1000)
y_values = 1 / np.log1p(x_values)

plt.figure(figsize=(8, 6))
plt.plot(x_values, y_values, color='b')
plt.axhline(0.3, label='Admission Threshold', color='r', linestyle=':')

plt.xlabel('Time Until Next Access')
plt.ylabel('Reuse Score')
plt.grid(True)
plt.legend()
plt.savefig('reuse_score.png')
