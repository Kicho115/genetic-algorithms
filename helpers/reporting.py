import pandas as pd
import numpy as np

from config import NUM_EXECUTIONS

class ConsoleReporter:
    """Reporter that logs genetic algorithm progress to the console."""

    def __init__(self, strategy_name="GA", log_interval=10):
        self.strategy_name = strategy_name
        self.log_interval = log_interval
        self.execution_data = []  # Store data for each execution
        self.table_header_printed = False
        self.best_fitness_so_far = -np.inf
        self.worst_fitness_so_far = np.inf
        self.best_solution_so_far = None
        self.worst_solution_so_far = None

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
        # Update best and worst so far
        if best_fitness > self.best_fitness_so_far:
            self.best_fitness_so_far = best_fitness
            self.best_solution_so_far = best_solution.copy()
        
        if best_fitness < self.worst_fitness_so_far:
            self.worst_fitness_so_far = best_fitness
            self.worst_solution_so_far = best_solution.copy()
        
        solution_str = str(best_solution)
        if len(solution_str) > 40:
            solution_str = solution_str[:37] + "..."
        
        best_sol_str = str(self.best_solution_so_far)
        if len(best_sol_str) > 40:
            best_sol_str = best_sol_str[:37] + "..."
        
        worst_sol_str = str(self.worst_solution_so_far)
        if len(worst_sol_str) > 40:
            worst_sol_str = worst_sol_str[:37] + "..."
        
        # Calculate statistics
        all_fitnesses = [item['Mejor Fitness'] for item in self.execution_data] + [best_fitness]
        avg_fitness = np.mean(all_fitnesses)
        std_fitness = np.std(all_fitnesses, ddof=1) if len(all_fitnesses) > 1 else 0.0
        
        data = {
            'Ejecucion': execution_index + 1,
            'Mejor Generacion': best_generation + 1,
            'Mejor Fitness': best_fitness,
            'Mejor Solucion': solution_str,
            'Mejor Fitness Global': self.best_fitness_so_far,
            'Mejor Sol. Global': best_sol_str,
            'Peor Fitness Global': self.worst_fitness_so_far,
            'Peor Sol. Global': worst_sol_str,
            'Promedio': f"{avg_fitness:.2f}",
            'Desv. Est.': f"{std_fitness:.2f}"
        }
        self.execution_data.append(data)
        # Show progress
        print(f"Ejecucion {execution_index + 1}/{NUM_EXECUTIONS}")

    def on_finish(self, best_solution, best_fitness, strategy_name=None):
        name = strategy_name or self.strategy_name

        # Print table
        self._print_updated_table()
        
        # Calculate final statistics
        all_fitnesses = [item['Mejor Fitness'] for item in self.execution_data]
        avg_fitness = np.mean(all_fitnesses)
        std_fitness = np.std(all_fitnesses, ddof=1) if len(all_fitnesses) > 1 else 0.0
        
        print(f"\n{'='*100}")
        print(f"[{name}] Mejor solución global: {best_solution}")
        print(f"[{name}] Fitness global: {best_fitness}")
        print(f"[{name}] Mejor fitness global: {self.best_fitness_so_far}")
        print(f"[{name}] Mejor solucion global: {self.best_solution_so_far}")
        print(f"[{name}] Peor solucion global: {self.worst_solution_so_far}")
        print(f"[{name}] Peor fitness global: {self.worst_fitness_so_far}")
        print(f"[{name}] Promedio de fitness: {avg_fitness:.2f}")
        print(f"[{name}] Desviacion estandar: {std_fitness:.2f}")
        print()
    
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
