import numpy as np

def rank_selection(population, selection_rate, profits, rng):
    """Generates a mating pool using rank-based selection."""
    if len(population) == 0:
        return np.array([])

    # Get pn
    accumulated = [0] * len(population)
    n_keep = int(len(population) * selection_rate)
    total = sum(range(1, n_keep))
    for  n in range(n_keep + 1):
        accumulated[n] = ((n_keep - n + 1) / total) + (accumulated[n - 1] if n > 0 else 0)

    # Create mating pool
    parents = []
    for n in range(len(population)):
        if rng.random() < accumulated[n]:
            parents.append(population[n])

    return np.array(parents)