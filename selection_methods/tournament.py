import numpy as np

from helpers.fitness import get_highest_fitness


def tournament_selection(population, selection_rate, profits, rng, tournament_size=3):
    """Generates a mating pool using tournament selection."""
    # Number of parents to select
    selection_count = max(2, int(len(population) * selection_rate))
    selection_count = min(selection_count, len(population))

    # Ensure tournament size is not larger than population
    tournament_size = min(tournament_size, len(population))

    parents = []
    for _ in range(selection_count):
        competitors_idx = rng.choice(len(population), tournament_size, replace=False)
        competitors = population[competitors_idx]
        winner, _ = get_highest_fitness(competitors, profits)
        parents.append(winner.copy())

    return np.array(parents)