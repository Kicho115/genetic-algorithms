import numpy as np

def get_fitness(chromosome, profits):
  return np.sum(chromosome * profits)

def get_highest_fitness(population, profits):
    population_fitness = np.array([get_fitness(chromosome, profits) for chromosome in population])
    return (population[np.argmax(population_fitness)], population_fitness)