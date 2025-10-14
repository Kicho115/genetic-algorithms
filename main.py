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


if __name__ == "__main__":
	rng = np.random.default_rng()
	base_population = initialize_population(rng)

	strategies = [
		("Arriba-Abajo", top_down_selection, {}),
	]

	for name, selection_fn, selection_kwargs in strategies:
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