import numpy as np
from config import CROSSOVER_RATE

def one_point_crossover(parent1, parent2):
    if np.random.rand() > CROSSOVER_RATE:
        return parent1.copy(), parent2.copy()
    
    point = np.random.randint(1, len(parent1) - 1)
    offspring1 = np.concatenate((parent1[:point], parent2[point:]))
    offspring2 = np.concatenate((parent2[:point], parent1[point:]))
    
    return offspring1, offspring2