import numpy as np
from helpers.repair import repair_chromosome
from config import POPULATION_SIZE, SELECTION_RATE, PROFITS, WEIGHTS, CHROMOSOME_LENGTH, KNAPSACK_SIZE

# Import selection methods
from selection_methods.tournament import tournament_selection
from selection_methods.spinning_wheel import spinning_wheel_selection

# Generate population
rng = np.random.default_rng()
population = rng.integers(0, 2, size=(POPULATION_SIZE, CHROMOSOME_LENGTH))

# Repair initial population
population = np.array([repair_chromosome(chromosome, WEIGHTS, KNAPSACK_SIZE) for chromosome in population])

# Tournament selection
tournament_selection(population, SELECTION_RATE, PROFITS)

# Spinning wheel selection (to be implemented)
spinning_wheel_selection(population, SELECTION_RATE, PROFITS)