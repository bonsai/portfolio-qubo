import numpy as np
import pygad


def solve_portfolio_ga(
    expected_returns: np.ndarray,
    cov_matrix: np.ndarray,
    lambda_risk: float = 0.5,
    num_generations: int = 100,
    sol_per_pop: int = 20,
) -> dict:
    n = len(expected_returns)

    def fitness_func(ga_instance, solution, solution_idx):
        weights = solution / solution.sum() if solution.sum() > 0 else solution
        ret = weights @ expected_returns
        risk = np.sqrt(weights @ cov_matrix @ weights)
        return lambda_risk * ret - (1 - lambda_risk) * risk

    ga = pygad.GA(
        num_genes=n,
        num_parents_mating=5,
        sol_per_pop=sol_per_pop,
        num_generations=num_generations,
        fitness_func=fitness_func,
        gene_space={"low": 0.0, "high": 1.0},
        mutation_percent_genes=20,
        stop_criteria=["saturate_10"],
    )

    ga.run()
    best_solution, best_fitness, _ = ga.best_solution()

    weights = best_solution / best_solution.sum() if best_solution.sum() > 0 else best_solution
    portfolio_return = float(weights @ expected_returns)
    portfolio_risk = float(np.sqrt(weights @ cov_matrix @ weights))
    sharpe = portfolio_return / portfolio_risk if portfolio_risk > 0 else 0.0

    return {
        "weights": weights,
        "expected_return": portfolio_return,
        "risk": portfolio_risk,
        "sharpe_ratio": sharpe,
        "fitness": best_fitness,
        "generations": ga.generations_completed,
    }
