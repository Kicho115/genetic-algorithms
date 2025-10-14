import pandas as pd


class ConsoleReporter:
    """Reporter that logs genetic algorithm progress to the console."""

    def __init__(self, strategy_name="GA", log_interval=10):
        self.strategy_name = strategy_name
        self.log_interval = log_interval
        self.execution_data = []  # Store data for each execution
        self.table_header_printed = False

    def on_execution_start(self, execution_index, total_executions, strategy_name=None):
        name = strategy_name or self.strategy_name
        # Print table header only once at the beginning
        if execution_index == 0:
            self._print_table_header(name)

    def on_generation_end(self, execution_index, generation_index, total_generations, best_fitness, strategy_name=None):
        name = strategy_name or self.strategy_name
        if (generation_index + 1) % self.log_interval == 0:
            print(
                f"[{name}] Generación {generation_index + 1}/{total_generations} | Mejor fitness acumulado: {best_fitness}"
            )

    def on_execution_end(self, execution_index, best_solution, best_fitness, best_generation, strategy_name=None):
        """Record execution results including the generation where best solution was found."""
        solution_str = str(best_solution)
        if len(solution_str) > 40:
            solution_str = solution_str[:37] + "..."
        
        data = {
            'Ejecucion': execution_index + 1,
            'Mejor Generacion': best_generation + 1,
            'Mejor Fitness': best_fitness,
            'Mejor Solucion': solution_str
        }
        self.execution_data.append(data)
        # Print updated table after each execution
        self._print_updated_table()

    def on_finish(self, best_solution, best_fitness, strategy_name=None):
        name = strategy_name or self.strategy_name
        print(f"\n{'='*100}")
        print(
            f"[{name}] Mejor solución global: {best_solution}\n[{name}] Fitness global: {best_fitness}\n"
        )
    
    def _print_table_header(self, strategy_name):
        """Print the table header at the beginning."""
        print(f"\n{'='*100}")
        print(f"Metodo de seleccion - {strategy_name}")
        print(f"{'='*100}")
        self.table_header_printed = True
    
    def _print_updated_table(self):
        """Print the updated table with all executions so far using pandas."""
        if not self.execution_data:
            return
        
        df = pd.DataFrame(self.execution_data)
        print("\n" + df.to_string(index=False))
        print()
