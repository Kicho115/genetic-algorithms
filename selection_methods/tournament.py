import numpy as np
from config import NUM_EXECUTIONS, NUM_GENERATIONS, WEIGHTS, KNAPSACK_SIZE
from helpers.repair import repair_chromosome

def tournament_selection(population, selection_rate, profits, tournament_size=3):
    from helpers.fitness import get_highest_fitness, get_fitness

    best_offsprings_overall = []

    for execution in range(NUM_EXECUTIONS):
        print(f"\nEjecución {execution + 1}/{NUM_EXECUTIONS}")
        
        # Copy the population for this execution
        current_population = population.copy()
        best_fitness_ever = -1
        best_solution_ever = None
        
        for generation in range(NUM_GENERATIONS):
            mating_pool_list = []
            for _ in range(int(len(current_population) * selection_rate)):
                tournament_chromosomes = current_population[np.random.choice(len(current_population), tournament_size, replace=False)]
                tournament_winner, _ = get_highest_fitness(tournament_chromosomes, profits)
                mating_pool_list.append(tournament_winner)

            mating_pool = np.array(mating_pool_list)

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

            # Create new population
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
            
            if (generation + 1) % 10 == 0:
                print(f"Gen {generation + 1}: Mejor fitness = {best_fitness_ever}")

        best_offsprings_overall.append(best_solution_ever)

    print(f"\nMejores soluciones de cada ejecución:\n{np.array(best_offsprings_overall)}")

    overall_fitnesses = [get_fitness(child, profits) for child in best_offsprings_overall]
    best_overall_index = np.argmax(overall_fitnesses)
    best_overall = best_offsprings_overall[best_overall_index]
    best_overall_fitness = overall_fitnesses[best_overall_index]

    print(f"\nMejor solución encontrada en todas las ejecuciones:\n{best_overall}\nValor: {best_overall_fitness}")
    
    return best_overall, best_overall_fitness  