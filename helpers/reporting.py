class ConsoleReporter:
    """Reporter that logs genetic algorithm progress to the console."""

    def __init__(self, strategy_name="GA", log_interval=10):
        self.strategy_name = strategy_name
        self.log_interval = log_interval
        self.execution_data = []  # Store data for each execution

    # def on_execution_start(self, execution_index, total_executions, strategy_name=None):
    #     name = strategy_name or self.strategy_name
    #     print(f"\n[{name}] Ejecución {execution_index + 1}/{total_executions}")

    # def on_generation_end(self, execution_index, generation_index, total_generations, best_fitness, strategy_name=None):
    #     name = strategy_name or self.strategy_name
    #     if (generation_index + 1) % self.log_interval == 0:
    #         print(
    #             f"[{name}] Generación {generation_index + 1}/{total_generations} | Mejor fitness acumulado: {best_fitness}"
    #         )

    # def on_execution_end(self, execution_index, best_solution, best_fitness, best_generation, strategy_name=None):
    #     """Record execution results including the generation where best solution was found."""
    #     name = strategy_name or self.strategy_name
    #     self.execution_data.append({
    #         'execution': execution_index + 1,
    #         'best_generation': best_generation + 1,
    #         'best_fitness': best_fitness,
    #         'best_solution': best_solution
    #     })
    #     print(
    #         f"[{name}] Mejor solución ejecución {execution_index + 1}: {best_solution} | Fitness: {best_fitness} | Generación: {best_generation + 1}"
    #     )

    def on_finish(self, best_solution, best_fitness, strategy_name=None):
        name = strategy_name or self.strategy_name
        print(
            f"\n[{name}] Mejor solución global: {best_solution}\n[{name}] Fitness global: {best_fitness}"
        )
        self._print_summary_table(name)
    
    def _print_summary_table(self, strategy_name):
        """Print a summary table with execution results."""
        if not self.execution_data:
            return
        
        print(f"\n{'='*80}")
        print(f"Metodo de seleccion - {strategy_name}")
        print(f"{'='*80}")
        print(f"{'Ejecucion':<8} {'Mejor Generacion':<20} {'Mejor Fitness':<15} {'Mejor Solucion'}")
        print(f"{'-'*80}")
        
        for data in self.execution_data:
            solution_str = str(data['best_solution'])
            if len(solution_str) > 40:
                solution_str = solution_str[:37] + "..."
            print(f"{data['execution']:<8} {data['best_generation']:<20} {data['best_fitness']:<15.2f} {solution_str}")
        
        print(f"{'='*80}\n")
