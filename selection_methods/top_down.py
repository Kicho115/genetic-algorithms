import numpy as np
from helpers.fitness import get_fitness

def top_down_selection(population, selection_rate, profits, rng):
    """Generates a mating pool using top-down selection with pre-formed pairs."""
    if len(population) == 0:
        return np.array([])

    n_keep = int(len(population) * selection_rate)
    if n_keep < 2:
        n_keep = 2
    
    sorted_population = sorted(
        population, 
        key=lambda chromo: get_fitness(chromo, profits), 
        reverse=True
    )
    
    # Form pairs: best with second best, third with fourth, etc.
    parents = []
    for i in range(0, n_keep - 1, 2):
        parents.append([sorted_population[i].copy(), sorted_population[i + 1].copy()])
    
    return np.array(parents, dtype=object)