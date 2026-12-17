import numpy as np
from matplotlib import pyplot as plt
import anesthetic as ac
import fgivenx
import flexknot as fk

ns = ac.read_chains("chains/line_adaptive_x_errors_9_area")
print(ns)
theta = ns[['N', 'y0', 'x1', 'y1', 'x2', 'y2', 'x3', 'y3', 'x4',
            'y4', 'x5', 'y5', 'x6', 'y6', 'x7', 'y7', 'y8']]
print(theta)
x = np.linspace(0, 1, 100)
fig, ax = plt.subplots()
fgivenx.plot_contours(fk.AdaptiveKnot(0, 1), x, theta, weights=ns.get_weights(), ax=ax)
fig.savefig("plot_fresh/line_adaptive_x_errors_9_area.png", dpi=1200)
plt.show()

ns = ac.read_chains("chains/line_adaptive_9_area")
print(ns)
theta = ns[['N', 'y0', 'x1', 'y1', 'x2', 'y2', 'x3', 'y3', 'x4',
            'y4', 'x5', 'y5', 'x6', 'y6', 'x7', 'y7', 'y8']]
print(theta)
x = np.linspace(0, 1, 100)
fig, ax = plt.subplots()
fgivenx.plot_contours(fk.AdaptiveKnot(0, 1), x, theta, weights=ns.get_weights(), ax=ax)
fig.savefig("plot_fresh/line_adaptive_9_area.png", dpi=1200)
plt.show()

ns = ac.read_chains("chains/line_4_area")
print(ns)
theta = ns[['y0', 'x1', 'y1', 'x2', 'y2', 'y3']]
print(theta)
x = np.linspace(0, 1, 100)
fig, ax = plt.subplots()
fgivenx.plot_contours(fk.FlexKnot(0, 1), x, theta, weights=ns.get_weights(), ax=ax)
fig.savefig("plot_fresh/line_4_area.png", dpi=1200)
plt.show()

ns = ac.read_chains("chains/line_x_errors_4_area")
print(ns)
theta = ns[['y0', 'x1', 'y1', 'x2', 'y2', 'y3']]
print(theta)
x = np.linspace(0, 1, 100)
fig, ax = plt.subplots()
fgivenx.plot_contours(fk.FlexKnot(0, 1), x, theta, weights=ns.get_weights(), ax=ax)
fig.savefig("plot_fresh/line_x_errors_4_area.png", dpi=1200)
plt.show()

ns = ac.read_chains("chains/line_9_area")
print(ns)
theta = ns[['y0', 'x1', 'y1', 'x2', 'y2', 'x3', 'y3', 'x4',
            'y4', 'x5', 'y5', 'x6', 'y6', 'x7', 'y7', 'y8']]
print(theta)
x = np.linspace(0, 1, 100)
fig, ax = plt.subplots()
fgivenx.plot_contours(fk.FlexKnot(0, 1), x, theta, weights=ns.get_weights(), ax=ax)
fig.savefig("plot_fresh/line_9_area.png", dpi=1200)
plt.show()

ns = ac.read_chains("chains/line_x_errors_9_area")
print(ns)
theta = ns[['y0', 'x1', 'y1', 'x2', 'y2', 'x3', 'y3', 'x4',
            'y4', 'x5', 'y5', 'x6', 'y6', 'x7', 'y7', 'y8']]
print(theta)
x = np.linspace(0, 1, 100)
fig, ax = plt.subplots()
fgivenx.plot_contours(fk.FlexKnot(0, 1), x, theta, weights=ns.get_weights(), ax=ax)
fig.savefig("plot_fresh/line_x_errors_9_area.png", dpi=1200)
plt.show()
