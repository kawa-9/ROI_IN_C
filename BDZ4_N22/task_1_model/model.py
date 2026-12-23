from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
n, capacity, *weights = map(int, (ROOT/'Waescher_TEST0014.txt').read_text().split())
assert len(weights) == n
relative = np.array(weights) / capacity

def pack(order):
    bins, space = [], []
    for item in order:
        item = int(item)
        for j, left in enumerate(space):
            if weights[item] <= left:
                break
        else:
            j = len(bins)
            bins.append([])
            space.append(capacity)
        bins[j].append(item + 1)
        space[j] -= weights[item]
    return bins
