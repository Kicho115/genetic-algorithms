class ConsoleReporter:
    """Reporter that logs genetic algorithm progress to the console."""

    def __init__(self, strategy_name="GA", log_interval=10):
        self.strategy_name = strategy_name
        self.log_interval = log_interval

    def on_execution_start(self, execution_index, total_executions, strategy_name=None):
        name = strategy_name or self.strategy_name
        print(f"\n[{name}] Ejecución {execution_index + 1}/{total_executions}")

    def on_generation_end(self, execution_index, generation_index, total_generations, best_fitness, strategy_name=None):
        name = strategy_name or self.strategy_name
        if (generation_index + 1) % self.log_interval == 0:
            print(
                f"[{name}] Generación {generation_index + 1}/{total_generations} | Mejor fitness acumulado: {best_fitness}"
            )

    def on_execution_end(self, execution_index, best_solution, best_fitness, strategy_name=None):
        name = strategy_name or self.strategy_name
        print(
            f"[{name}] Mejor solución ejecución {execution_index + 1}: {best_solution} | Fitness: {best_fitness}"
        )

    def on_finish(self, best_solution, best_fitness, strategy_name=None):
        name = strategy_name or self.strategy_name
        print(
            f"\n[{name}] Mejor solución global: {best_solution}\n[{name}] Fitness global: {best_fitness}"
        )
