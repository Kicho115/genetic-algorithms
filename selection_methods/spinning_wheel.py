import numpy as np
from config import NUM_EXECUTIONS, NUM_GENERATIONS, WEIGHTS, KNAPSACK_SIZE, SELECTION_RATE
from helpers.repair import repair_chromosome

def spinning_wheel_selection(population, selection_rate, profits):
    from helpers.fitness import get_highest_fitness, get_fitness

    best_offsprings_overall = []
    n_keep = int(len(population) * selection_rate) + 1

    for execution in range(NUM_EXECUTIONS):
        print(f"\nEjecución {execution + 1}/{NUM_EXECUTIONS}")
        
        # Copy the population for this execution
        current_population = population.copy()
        best_fitness_ever = -1
        best_solution_ever = None

        for generation in range(NUM_GENERATIONS):
            population_fitnesses = np.array([get_fitness(chromosome, profits) for chromosome in current_population])
            sorted_population_fitnesses_indices = np.argsort(population_fitnesses)

            survivors = sorted_population_fitnesses_indices[-n_keep:]
            survivors_fitnesses = population_fitnesses[survivors]
            discarded = sorted_population_fitnesses_indices[:-n_keep]
            discarded_fitnesses = population_fitnesses[discarded]

            # Calculate PN according to the formula: sum of (survivor_fitness - avg_discarded_fitness)
            avg_discarded_fitness = np.mean(discarded_fitnesses) if len(discarded_fitnesses) > 0 else 0
            accumulated_cost = np.sum(survivors_fitnesses - avg_discarded_fitness)

            pn = []
            prob_sums = []

            for i in range(len(survivors)):
                pn.append(survivors_fitnesses[i] / accumulated_cost)
                prob_sums.append(sum(pn[:i+1]))

            pn = np.array(pn)
            prob_sums = np.array(prob_sums)

            # Generate mating pool
            mating_pool = []
            for _ in range(len(survivors)):
                rand = np.random.rand()
                for i, cum_prob in enumerate(prob_sums):
                    if rand <= cum_prob:
                        mating_pool.append(current_population[survivors[i]])
                        break

            mating_pool = np.array(mating_pool)

            # Crossover
            from helpers.crossover import one_point_crossover
            offspring_list = []
            np.random.shuffle(mating_pool)

            for i in range(0, len(mating_pool) - 1, 2):
                parent1 = mating_pool[i]
                parent2 = mating_pool[i + 1]
                offspring1, offspring2 = one_point_crossover(parent1, parent2)
                offspring_list.append(offspring1)
                offspring_list.append(offspring2)
            
            # If odd number, carry the last one directly
            if len(mating_pool) % 2 == 1:
                offspring_list.append(mating_pool[-1])

            # Mutation
            from helpers.mutation import mutate
            offspring = np.array([mutate(child) for child in offspring_list])

            # Repair
            offspring = np.array([repair_chromosome(child, WEIGHTS, KNAPSACK_SIZE) for child in offspring])

            # Keep the best from current population 
            current_fitnesses = [get_fitness(ind, profits) for ind in current_population]
            elite_size = max(1, int(len(current_population) * 0.1))  # 10% best
            elite_indices = np.argsort(current_fitnesses)[-elite_size:]
            elite = current_population[elite_indices]

            # Update best solution found so far
            generation_best_fitness = max(current_fitnesses)
            if generation_best_fitness > best_fitness_ever:
                best_fitness_ever = generation_best_fitness
                best_idx = np.argmax(current_fitnesses)
                best_solution_ever = current_population[best_idx].copy()

            # Create new population (ALWAYS, not just when fitness improves)
            # Ensure we don't exceed the original population size
            new_population = np.vstack([elite, offspring])
            if len(new_population) > len(population):
                new_population = new_population[:len(population)]
            elif len(new_population) < len(population):
                # If missing, fill with the best from offspring
                needed = len(population) - len(new_population)
                offspring_fitnesses = [get_fitness(ind, profits) for ind in offspring]
                best_offspring_indices = np.argsort(offspring_fitnesses)[-needed:]
                new_population = np.vstack([new_population, offspring[best_offspring_indices]])
            
            current_population = new_population
            
            # Print progress every 10 generations
            if (generation + 1) % 10 == 0:
                print(f"  Generación {generation + 1}/{NUM_GENERATIONS} - Mejor fitness: {best_fitness_ever}")

        # Save best solution from this execution
        best_offsprings_overall.append(best_solution_ever)
        print(f"Mejor solución encontrada en la ejecución {execution + 1}: {best_solution_ever} con fitness {best_fitness_ever}")
    
    return best_offsprings_overall