import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from solve import solve_portfolio, solve_multiple_scenarios, get_sample_data


st.set_page_config(page_title="Portfolio QUBO Optimizer", layout="wide")
st.title("Quantum Portfolio Optimizer")
st.caption("QUBO + OpenJij によるポートフォリオ最適化デモ")

# --- サイドバー: パラメータ ---
with st.sidebar:
    st.header("Parameters")
    lambda_risk = st.slider(
        "Risk回避度 (λ)",
        min_value=0.01,
        max_value=5.0,
        value=0.5,
        step=0.01,
        help="λが高い→リスク重視、低い→リターン重視"
    )
    num_reads = st.slider("SA読み取り回数", min_value=10, max_value=500, value=100)
    upper_limit = st.slider("1銘柄あたり上限 (%)", min_value=10, max_value=100, value=30)

# --- データ生成 ---
expected_returns, cov_matrix, asset_names = get_sample_data()

# --- 最適化実行 ---
if st.button("Run Optimization", type="primary"):
    result = solve_portfolio(
        expected_returns=expected_returns,
        cov_matrix=cov_matrix,
        lambda_risk=lambda_risk,
        num_reads=num_reads,
    )
    st.session_state["result"] = result

# --- 結果表示 ---
if "result" in st.session_state:
    result = st.session_state["result"]
    weights = result["weights"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("期待リターン", f"{result['expected_return']:.2%}")
    col2.metric("リスク (σ)", f"{result['risk']:.2%}")
    col3.metric("シャープレシオ", f"{result['sharpe_ratio']:.2f}")
    col4.metric("エネルギー", f"{result['energy']:.4f}")

    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "pie"}, {"type": "scatter"}]],
        subplot_titles=("配分", "効率的フロンティア"),
    )

    # 円グラフ
    fig.add_trace(
        go.Pie(
            labels=asset_names,
            values=weights,
            hole=0.4,
            textinfo="label+percent",
        ),
        row=1, col=1,
    )

    # 効率的フロンティア
    frontier = solve_multiple_scenarios(expected_returns, cov_matrix)
    fig.add_trace(
        go.Scatter(
            x=[r["risk"] for r in frontier],
            y=[r["expected_return"] for r in frontier],
            mode="lines+markers",
            name="Frontier",
            line=dict(color="rgba(255,127,14,0.7)", width=2),
        ),
        row=1, col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=[result["risk"]],
            y=[result["expected_return"]],
            mode="markers",
            name="Current",
            marker=dict(color="red", size=12, symbol="x"),
        ),
        row=1, col=2,
    )
    fig.update_xaxes(title_text="Risk (σ)", row=1, col=2)
    fig.update_yaxes(title_text="Return", row=1, col=2)
    fig.update_layout(height=400, showlegend=True)

    st.plotly_chart(fig, use_container_width=True)

    # 配分テーブル
    st.subheader("詳細配分")
    st.dataframe(
        {
            "銘柄": asset_names,
            "配分 (%)": [f"{w:.1%}" for w in weights],
            "期待リターン": [f"{r:.2%}" for r in expected_returns],
        },
        use_container_width=True,
    )

    # CSV ダウンロード
    import pandas as pd
    df = pd.DataFrame({
        "Asset": asset_names,
        "Weight": weights,
        "ExpectedReturn": expected_returns,
    })
    st.download_button("Download CSV", df.to_csv(index=False), "result.csv", "text/csv")

else:
    st.info("パラメータを設定して [Run Optimization] をクリックしてください")

# --- 解説 ---
with st.expander("QUBO モデリングの説明"):
    st.markdown(r"""
**目的関数:**
$$\min \lambda \sum_i w_i^2 - \sum_i \mu_i w_i$$

**制約:**
$$\sum_i w_i = 1, \quad 0 \leq w_i \leq u$$

- $w_i$: 銘柄 $i$ の配分比率
- $\mu_i$: 銘柄 $i$ の期待報酬
- $\lambda$: リスク回避度パラメータ
- $u$: 1銘柄あたりの上限

この問題は QUBO (Quadratic Unconstrained Binary Optimization) 形式に変換し、
OpenJij の Simulated Annealing で解きます。
""")
