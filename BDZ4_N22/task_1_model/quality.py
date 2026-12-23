"""Общий дополнительный критерий; номера предметов в контейнерах с 1."""
import numpy as np
from task_1_model.model import n, capacity, weights

def loads_of_packing(bins):
    return np.array([sum(weights[i-1] for i in b) for b in bins])

def fitness(bins):
    loads = loads_of_packing(bins)
    return len(bins) + .5 * (1 - np.mean((loads / capacity)**2))

def item_fill(bins):
    result = np.zeros(n)
    for b, load in zip(bins, loads_of_packing(bins)):
        result[np.asarray(b)-1] = load / capacity
    return result

def validate(bins):
    assert sorted(i for b in bins for i in b) == list(range(1, n+1))
    assert all(0 < load <= capacity for load in loads_of_packing(bins))
