import numpy as np
from dataclasses import dataclass


@dataclass
class QUBOProblem:
    n_assets: int
    mu: np.ndarray          # 期待報酬ベクトル (n,)
    sigma: np.ndarray       # 共分散行列 (n, n)
    lambda_risk: float = 0.5
    penalty_sum: float = 100.0
    penalty_upper: float = 50.0
    upper_limit: float = 0.3
    num_bits: int = 4       # 1変数あたりの量子化ビット数

    @property
    def total_bits(self) -> int:
        return self.n_assets * self.num_bits

    def _quantize(self, value: float, index: int) -> float:
        """連続値を離散化"""
        step = self.upper_limit / (2**self.num_bits - 1)
        return index * step

    def build_qubo_dict(self) -> dict[tuple[int, int], float]:
        Q: dict[tuple[int, int], float] = {}
        n = self.n_assets
        b = self.num_bits
        upper = self.upper_limit

        def idx(asset: int, bit: int) -> int:
            return asset * b + bit

        # 重み付け係数
        step = upper / (2**b - 1)

        # 目的関数: minimize  λΣᵢ wᵢ²  -  Σᵢ μᵢ wᵢ
        for i in range(n):
            for bi in range(b):
                wi = step * (2**bi)
                # 二次項: λ * wᵢ²
                key = (idx(i, bi), idx(i, bi))
                Q[key] = Q.get(key, 0.0) + self.lambda_risk * wi * wi

                # 一次項: -μᵢ * wᵢ
                Q[key] = Q.get(key, 0.0) - self.mu[i] * wi

                # 交差項: 2λ * wᵢ * wⱼ
                for bj in range(bi + 1, b):
                    wj = step * (2**bj)
                    key2 = (idx(i, bi), idx(i, bj))
                    Q[key2] = Q.get(key2, 0.0) + 2 * self.lambda_risk * wi * wj

        # 制約1: (Σᵢ wᵢ - 1)² × A
        for i in range(n):
            for bi in range(b):
                wi = step * (2**bi)
                for j in range(n):
                    for bj in range(b):
                        wj = step * (2**bj)
                        val = self.penalty_sum * wi * wj
                        key = (idx(i, bi), idx(j, bj))
                        Q[key] = Q.get(key, 0.0) + val

                # 一次項: -2 * 1 * wᵢ
                key = (idx(i, bi), idx(i, bi))
                Q[key] = Q.get(key, 0.0) - 2 * self.penalty_sum * wi

        # 定数項は無視（最小化に影響しない）

        return Q

    def decode_solution(self, sample: dict[int, int]) -> np.ndarray:
        """ビット列→配分ベクトルに変換"""
        n = self.n_assets
        b = self.num_bits
        upper = self.upper_limit
        step = upper / (2**b - 1)

        weights = np.zeros(n)
        for i in range(n):
            for bit in range(b):
                bit_idx = i * b + bit
                if sample.get(bit_idx, 0) == 1:
                    weights[i] += step * (2**bit)

        # 正規化（合計100%）
        total = weights.sum()
        if total > 0:
            weights = weights / total * upper
        return weights
