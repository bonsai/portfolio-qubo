import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys, os, time

sys.path.insert(0, os.path.dirname(__file__))
from solve import get_sample_data
from solve_ga import solve_portfolio_ga

st.set_page_config(page_title="Portfolio QUBO Optimizer", layout="wide")
st.title("Quantum vs GA Portfolio Optimizer")
st.caption("QUBO + OpenJij vs Genetic Algorithm 比較デモ")

# --- サイドバー ---
with st.sidebar:
    st.header("Parameters")
    lambda_risk = st.slider("Risk回避度 (λ)", 0.01, 5.0, 0.5, 0.01)
    upper_limit = st.slider("1銘柄上限 (%)", 10, 100, 30)

    st.divider()
    st.subheader("GA Settings")
    num_generations = st.slider("世代数", 10, 500, 100)
    sol_per_pop = st.slider("個体数", 10, 100, 30)

# --- データ ---
expected_returns, cov_matrix, asset_names = get_sample_data()

# --- 実行 ---
col1, col2 = st.columns(2)
with col1:
    run_ga = st.button("Run GA", type="primary")
with col2:
    run_qa = st.button("Run Quantum (OpenJij)", disabled=True)

results = {}

if run_ga:
    with st.spinner("GA running..."):
        t0 = time.time()
        results["GA"] = solve_portfolio_ga(
            expected_returns, cov_matrix, lambda_risk, num_generations, sol_per_pop
        )
        results["GA"]["time"] = time.time() - t0

# --- 結果表示 ---
if results:
    for name, res in results.items():
        st.subheader(f"{name} Result")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("期待リターン", f"{res['expected_return']:.2%}")
        c2.metric("リスク", f"{res['risk']:.2%}")
        c3.metric("シャープレシオ", f"{res['sharpe_ratio']:.2f}")
        c4.metric("計算時間", f"{res['time']:.2f}s")

    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "pie"}, {"type": "scatter"}]],
        subplot_titles=("配分", "GA 進化過程"),
    )

    fig.add_trace(
        go.Pie(labels=asset_names, values=results["GA"]["weights"], hole=0.4, textinfo="label+percent"),
        row=1, col=1,
    )

    fig.update_layout(height=400, showlegend=True)
    st.plotly_chart(fig, use_container_width=True)

    # 配分テーブル
    st.dataframe(
        {"銘柄": asset_names, "配分 (%)": [f"{w:.1%}" for w in results["GA"]["weights"]]},
        use_container_width=True,
    )

    # CSV
    import pandas as pd
    df = pd.DataFrame({"Asset": asset_names, "Weight": results["GA"]["weights"]})
    st.download_button("Download CSV", df.to_csv(index=False), "result.csv", "text/csv")
else:
    st.info("[Run GA] をクリックして最適化を開始してください")

# --- 解説 ---
with st.expander("GA vs QUBO の違い"):
    st.markdown("""
| | GA | QUBO (量子) |
|---|---|---|
| アプローチ | 進化計算 | 量子アニーリング |
| 解 | 近似解 | 近似解 |
| スピード | 速い | 遅い（SDK重い） |
| 可視化 | 進化過程 | エネルギー |

**GA でも十分実用的な解が得られる。**
""")
