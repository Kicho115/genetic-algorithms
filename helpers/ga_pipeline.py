import numpy as np

from config import NUM_EXECUTIONS, NUM_GENERATIONS, WEIGHTS, KNAPSACK_SIZE
from helpers.crossover import one_point_crossover
from helpers.fitness import get_fitness
from helpers.mutation import mutate
from helpers.repair import repair_chromosome


def run_genetic_algorithm(
    population,
    profits,
    selection_fn,
    selection_rate,
    rng,
    reporter,
    strategy_name="GA",
    selection_kwargs=None,
    elite_fraction=0.1,
):
    """Run the genetic algorithm for a specific selection strategy."""
    rng = rng or np.random.default_rng()
    reporter = reporter
    selection_kwargs = selection_kwargs or {}

    best_offsprings_overall = []
    best_fitness_overall = -np.inf
    best_solution_overall = None

    for execution_index in range(NUM_EXECUTIONS):
        reporter.on_execution_start(execution_index, NUM_EXECUTIONS, strategy_name)
        current_population = population.copy()
        best_fitness_execution = -np.inf
        best_solution_execution = None
        best_generation_execution = 0

        for generation_index in range(NUM_GENERATIONS):
            mating_pool = selection_fn(
                current_population,
                selection_rate,
                profits,
                rng,
                **selection_kwargs,
            )

            offspring = _produce_offspring(mating_pool, rng)
            offspring = _mutate_population(offspring)
            offspring = _repair_population(offspring)

            current_population, generation_best_solution, generation_best_fitness = _build_new_population(
                current_population,
                offspring,
                profits,
                elite_fraction,
            )

            if generation_best_fitness > best_fitness_execution:
                best_fitness_execution = generation_best_fitness
                best_solution_execution = generation_best_solution.copy()
                best_generation_execution = generation_index

            if best_fitness_execution > best_fitness_overall:
                best_fitness_overall = best_fitness_execution
                best_solution_overall = best_solution_execution.copy()

        best_offsprings_overall.append(best_solution_execution)
        reporter.on_execution_end(
            execution_index,
            best_solution_execution,
            best_fitness_execution,
            best_generation_execution,
            strategy_name,
        )

    reporter.on_finish(best_solution_overall, best_fitness_overall, strategy_name)
    return best_solution_overall, best_fitness_overall, best_offsprings_overall


def _produce_offspring(mating_pool, rng):
    if len(mating_pool) == 0:
        return np.array([])

    # Check if mating_pool contains pre-formed pairs (3D array: [n_pairs, 2, chromosome_length])
    if mating_pool.ndim == 3 or (len(mating_pool) > 0 and isinstance(mating_pool[0], (list, np.ndarray)) and len(mating_pool[0]) == 2):
        offspring_list = []
        for pair in mating_pool:
            parent1, parent2 = pair[0], pair[1]
            child1, child2 = one_point_crossover(parent1, parent2)
            offspring_list.append(child1)
            offspring_list.append(child2)
        return np.array(offspring_list)
    
    # Original approach for other selection strategies (flat array of individuals)
    shuffled_pool = mating_pool.copy()
    rng.shuffle(shuffled_pool)

    offspring_list = []
    for idx in range(0, len(shuffled_pool) - 1, 2):
        parent1 = shuffled_pool[idx]
        parent2 = shuffled_pool[idx + 1]
        child1, child2 = one_point_crossover(parent1, parent2)
        offspring_list.append(child1)
        offspring_list.append(child2)

    if len(shuffled_pool) % 2 == 1:
        offspring_list.append(shuffled_pool[-1].copy())

    return np.array(offspring_list)


def _mutate_population(population):
    if len(population) == 0:
        return population

    mutated = []
    for chromosome in population:
        mutated.append(mutate(chromosome.copy()))
    return np.array(mutated)


def _repair_population(population):
    if len(population) == 0:
        return population

    repaired = []
    for chromosome in population:
        repaired.append(repair_chromosome(chromosome, WEIGHTS, KNAPSACK_SIZE))
    return np.array(repaired)


def _build_new_population(current_population, offspring, profits, elite_fraction):
    current_fitnesses = np.array([get_fitness(individual, profits) for individual in current_population])
    elite_count = max(1, int(len(current_population) * elite_fraction))
    elite_indices = np.argsort(current_fitnesses)[-elite_count:]
    elite = current_population[elite_indices]

    best_idx = np.argmax(current_fitnesses)
    best_solution = current_population[best_idx]
    best_fitness = current_fitnesses[best_idx]

    if len(offspring) > 0:
        new_population = np.vstack([elite, offspring])
    else:
        new_population = elite.copy()

    target_size = len(current_population)
    if len(new_population) > target_size:
        new_population = new_population[:target_size]
    elif len(new_population) < target_size:
        needed = target_size - len(new_population)
        offspring_fitnesses = (
            np.array([get_fitness(individual, profits) for individual in offspring])
            if len(offspring) > 0
            else np.array([])
        )
        if len(offspring_fitnesses) > 0:
            best_offspring_indices = np.argsort(offspring_fitnesses)[-needed:]
            filler = offspring[best_offspring_indices]
        else:
            filler = elite[:needed]
        new_population = np.vstack([new_population, filler])

    return new_population, best_solution, best_fitness
