import numpy as np

def repair_chromosome(chromosome, weights, knapsack_size):
    repaired_chromosome = list(chromosome)
    current_weight = np.sum(weights * repaired_chromosome)

    while current_weight > knapsack_size:
        index_with_one = [i for i, gen in enumerate(repaired_chromosome) if gen == 1]
        if not index_with_one:
            break
        index_to_remove = np.random.choice(index_with_one)
        repaired_chromosome[index_to_remove] = 0
        current_weight = np.sum(weights * repaired_chromosome)
    return repaired_chromosome

