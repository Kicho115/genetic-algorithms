import numpy as np

def random_selection(population, selection_rate, profits, rng):
    """Generates a mating pool using random selection."""
    if len(population) == 0:
        return np.array([])

    n_keep = int(len(population) * selection_rate)
    selected_indices = rng.choice(len(population), size=n_keep, replace=False)
    parents = [population[i].copy() for i in selected_indices]

    return np.array(parents)