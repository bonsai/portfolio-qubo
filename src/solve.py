import numpy as np
import openjij as oj
from model import QUBOProblem


def solve_portfolio(
    expected_returns: np.ndarray,
    cov_matrix: np.ndarray,
    lambda_risk: float = 0.5,
    num_reads: int = 100,
) -> dict:
    n = len(expected_returns)
    problem = QUBOProblem(
        n_assets=n,
        mu=expected_returns,
        sigma=cov_matrix,
        lambda_risk=lambda_risk,
    )

    Q = problem.build_qubo_dict()
    sampler = oj.SASampler(num_reads=num_reads)
    response = sampler.sample_qubo(Q)

    sample = response.first.sample
    energy = response.first.energy
    weights = problem.decode_solution(portfolio_returns=sample)

    # リスク指標の計算
    portfolio_return = float(weights @ expected_returns)
    portfolio_risk = float(np.sqrt(weights @ cov_matrix @ weights))
    sharpe = portfolio_return / portfolio_risk if portfolio_risk > 0 else 0.0

    return {
        "weights": weights,
        "expected_return": portfolio_return,
        "risk": portfolio_risk,
        "sharpe_ratio": sharpe,
        "energy": energy,
    }


def solve_multiple_scenarios(
    expected_returns: np.ndarray,
    cov_matrix: np.ndarray,
    lambdas: list[float] | None = None,
) -> list[dict]:
    """複数のλで解き、効率的フロンティアを構築"""
    if lambdas is None:
        lambdas = [0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]

    results = []
    for lam in lambdas:
        result = solve_portfolio(
            expected_returns=expected_returns,
            cov_matrix=cov_matrix,
            lambda_risk=lam,
            num_reads=50,
        )
        result["lambda"] = lam
        results.append(result)

    return results


def get_sample_data() -> tuple[np.ndarray, np.ndarray, list[str]]:
    """デモ用の仮想データ"""
    names = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]
    np.random.seed(42)
    n = len(names)
    expected_returns = np.random.uniform(0.05, 0.20, n)
    cov = np.random.uniform(0.01, 0.05, (n, n))
    cov = (cov + cov.T) / 2
    np.fill_diagonal(cov, np.random.uniform(0.02, 0.08, n))
    return expected_returns, cov, names
