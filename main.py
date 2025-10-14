import numpy as np

from config import CHROMOSOME_LENGTH, KNAPSACK_SIZE, POPULATION_SIZE, PROFITS, SELECTION_RATE, WEIGHTS
from helpers.ga_pipeline import run_genetic_algorithm
from helpers.reporting import ConsoleReporter
from helpers.repair import repair_chromosome
from selection_methods.spinning_wheel import spinning_wheel_selection
from selection_methods.tournament import tournament_selection
from selection_methods.rank import rank_selection
from selection_methods.random import random_selection
from selection_methods.top_down import top_down_selection


def initialize_population(rng):
	"""Creates an initial population of valid chromosomes."""
	raw_population = rng.integers(0, 2, size=(POPULATION_SIZE, CHROMOSOME_LENGTH))
	return np.array(
		[repair_chromosome(chromosome, WEIGHTS, KNAPSACK_SIZE) for chromosome in raw_population]
	)


def get_user_selection(strategies):
	"""Ask user which algorithms to run."""
	print("\n=== SELECCION DE ALGORITMOS ===")
	print("\nAlgoritmos disponibles:")
	for idx, (name, _, _) in enumerate(strategies, 1):
		print(f"{idx}. {name}")
	print(f"{len(strategies) + 1}. Ejecutar TODOS los algoritmos")
	
	print("\n¿Que desea ejecutar?")
	print("- Para un algoritmo especifico, ingrese el numero (ej: 1)")
	print("- Para varios algoritmos, ingrese los numeros separados por comas (ej: 1,3,5)")
	print(f"- Para todos los algoritmos, ingrese {len(strategies) + 1}")
	
	while True:
		try:
			user_input = input("\nSu seleccion: ").strip()
			
			# Check if user wants all algorithms
			if user_input == str(len(strategies) + 1):
				return list(range(len(strategies)))
			
			# Parse comma-separated numbers
			selected_indices = [int(x.strip()) - 1 for x in user_input.split(',')]
			
			# Validate indices
			if all(0 <= idx < len(strategies) for idx in selected_indices):
				return selected_indices
			else:
				print(f"Error: Ingrese numeros entre 1 y {len(strategies) + 1}")
		except (ValueError, IndexError):
			print(f"Error: Entrada invalida. Ingrese numeros entre 1 y {len(strategies) + 1}")


if __name__ == "__main__":
	rng = np.random.default_rng()
	base_population = initialize_population(rng)

	strategies = [
		("Arriba-Abajo", top_down_selection, {}),
		("Torneo", tournament_selection, {"tournament_size": 3}),
		("Costos", spinning_wheel_selection, {}),
		("Aleatoria", random_selection, {}),
		("Ranking", rank_selection, {}),
	]

	# Get user selection
	selected_indices = get_user_selection(strategies)
	selected_strategies = [strategies[idx] for idx in selected_indices]
	
	print(f"\n=== Ejecutando {len(selected_strategies)} algoritmo(s) ===\n")

	for name, selection_fn, selection_kwargs in selected_strategies:
		reporter = ConsoleReporter(strategy_name=name, log_interval=10)
		run_genetic_algorithm(
			population=base_population,
			profits=PROFITS,
			selection_fn=selection_fn,
			selection_rate=SELECTION_RATE,
			rng=np.random.default_rng(),
			reporter=reporter,
			strategy_name=name,
			selection_kwargs=selection_kwargs,
		)