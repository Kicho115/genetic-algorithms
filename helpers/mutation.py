import numpy as np
from config import MUTATION_RATE

def mutate(chromosome):
    for i in range(len(chromosome)):
        if np.random.rand() < MUTATION_RATE:
            chromosome[i] = 1 - chromosome[i]  # Flip the bit
    return chromosome