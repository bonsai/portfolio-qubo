# Portfolio QUBO Optimizer

量子コンピューティングの組合せ最適化技術を用いたポートフォリオ最適化の POC。

## 使い方

```bash
pip install openjij numpy pandas streamlit plotly
streamlit run app.py
```

## アーキテクチャ

```
model.py  → QUBO行列の構築（目的関数 + 制約項）
solve.py  → OpenJij で量子アニーリングシミュレーション
app.py    → Streamlit UI（可視化）
```

## QUBO モデリング

**目的関数:**
minimize: λΣᵢ wᵢ² - Σᵢ μᵢ wᵢ

**制約:**
- Σᵢ wᵢ = 1（配合100%）
- 0 ≤ wᵢ ≤ u（銘柄別上限）

## 参考
- [OpenJij](https://openjij.readthedocs.io/)
- [QUBO ポートフォリオ最適化](https://arxiv.org/abs/2106.05029)
