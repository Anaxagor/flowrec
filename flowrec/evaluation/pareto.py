"""Maximization in two dimensions, relative to (0, 0)."""
import numpy as np


def pareto(points):
    """Maximal points, sorted by increasing NDCG."""
    front, max_y = [], -np.inf
    for x, y in sorted(set(map(tuple, points)), reverse=True):
        if not (np.isfinite(x) and np.isfinite(y) and x >= 0 and y >= 0):
            raise ValueError("Invalid objective")
        if y > max_y:
            front.append((x, y))
            max_y = y
    return front[::-1]


def hypervolume(points):
    prev, area = 0.0, 0.0
    for x, y in pareto(points):
        area += (x - prev) * y
        prev = x
    return float(area)
