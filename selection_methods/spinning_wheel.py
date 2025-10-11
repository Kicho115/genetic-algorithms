import numpy as np

from helpers.fitness import get_fitness


def spinning_wheel_selection(population, selection_rate, profits, rng):
    """Generates a mating pool using the spinning wheel (roulette) selection method."""
    if len(population) == 0:
        return np.array([])

    # Number of parents to select
    selection_count = max(2, int(len(population) * selection_rate) + 1)
    selection_count = min(selection_count, len(population))

    population_fitnesses = np.array([get_fitness(chromosome, profits) for chromosome in population])
    sorted_indices = np.argsort(population_fitnesses)
    survivors = sorted_indices[-selection_count:]
    survivors_fitnesses = population_fitnesses[survivors]

    discarded_indices = sorted_indices[:-selection_count]
    if len(discarded_indices) > 0:
        avg_discarded_fitness = np.mean(population_fitnesses[discarded_indices])
    else:
        avg_discarded_fitness = 0.0

    weights = survivors_fitnesses - avg_discarded_fitness
    weights = np.clip(weights, a_min=0.0, a_max=None)

    if np.all(weights == 0):
        probabilities = np.full(len(survivors), 1 / len(survivors))
    else:
        probabilities = weights / weights.sum()

    cumulative_probabilities = np.cumsum(probabilities)

    parents = []
    for _ in range(len(survivors)):
        rand_value = rng.random()
        selected_index = np.searchsorted(cumulative_probabilities, rand_value, side="left")
        parents.append(population[survivors[selected_index]].copy())

    return np.array(parents)