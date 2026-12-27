import math
import torch

DISTRIBUTIONS = ("uniform", "dir_05_05", "dir_2_2", "dir_5_1", "endpoints")

def preference(u, distribution):
    """Inverse CDF applied to the same uniform draw as in the paired control."""
    if distribution == "uniform":
        return u
    x = u.double()
    if distribution == "dir_05_05":
        w = torch.sin(x * (math.pi / 2)).square()
    elif distribution == "dir_2_2":
        w = .5 - torch.sin(torch.asin(1 - 2*x) / 3)
    elif distribution == "dir_5_1":
        w = x.pow(.2)
    elif distribution == "endpoints":
        w = ((x - .2) / .6).clamp(0, 1)
    else:
        raise ValueError(distribution)
    return w.clamp(0, 1).to(u.dtype)
