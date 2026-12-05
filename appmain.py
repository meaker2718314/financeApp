import streamlit as st
import base64
import numpy as np
import yfinance as yf
from scipy.optimize import minimize
import plotly.express as px
import pandas as pd
import random
from scipy.stats import skew
import plotly.graph_objects as go


def set_background(image_file):
    with open(image_file, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/png;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )


def cdf(array, value):
    array = np.sort(array)
    i = 0
    while i < array.size:
        if array[i] > value:
            break
        else:
            i += 1
    return i / array.size


pie_chart_colours = ['#eb4034', '#3cb7fa', '#f2eb68', '#fa952f', '#bd2ffa',
                     '#f716b8', '#4dffc9', '#b1fa4b']
random.shuffle(pie_chart_colours)  # Avoids exact same color paletes for aesthetic purposes...

st.set_page_config(page_title='Portfolio Optimization and Statistical Analysis')
set_background('images/background.png')
st.title("Numerical Portfolio Optimization")

historical_window = "2021-Present"
historical_window = st.selectbox("What historical window should be used to model future prices and volatility?",
                                 ("2025-Present", "2024-Present", "2023-Present", "2022-Present", "2021-Present"),
                                 index=4)
window_to_day = {
    "2025-Present": '2025-01-02',
    "2024-Present": '2024-01-02',
    "2023-Present": '2023-01-02',
    "2022-Present": '2022-01-03',
    "2021-Present": '2021-01-04'
}
st.divider()
st.write("Please enter the tickers that should be included during portfolio optimization.")
tickers = st.data_editor(
    ["AAPL"],
    num_rows="dynamic",
    column_config={
        "value": st.column_config.TextColumn(
            "Ticker name",
            help="Click + at the bottom to add more",
            required=True,
        )
    },
    use_container_width=True
)

tickers = [tick.upper().strip() for tick in tickers]
tickers = list(set(tickers))  # remove duplicates...


@st.cache_data
def get_data(stock_tickers, historical_window):
    empirical_gains_distributions = {}
    yf_data = yf.download(stock_tickers, interval='1d', start=window_to_day[historical_window],
                          end='2026-11-23', group_by='ticker')
    historical_window = len(list(yf_data[stock_tickers[0]]["Close"].dropna()))
    for ticker in stock_tickers:
        price_data = yf_data[ticker]["Close"].dropna()
        # Get sorted daily gains, will use as empirical daily gains distribution
        log_returns_daily = np.log(list(price_data / price_data.shift(1)))[1:]
        if log_returns_daily.size == historical_window - 2:  # Simple fix for .TO stocks having 1 less observation
            log_returns_daily = np.append(log_returns_daily, 0)
        elif log_returns_daily.size < historical_window - 2:
            continue
        empirical_gains_distributions[ticker] = list(log_returns_daily)
    return empirical_gains_distributions


@st.cache_data
def block_bootstrap_returns(ticks, simulation_period, gain_distributions,
                            N=10000, mean_block_size=2.0):
    trading_days = len(gain_distributions[ticks[0]])
    num_ticks = len(ticks)
    result = []
    for n in range(N):
        if n % 500 == 0:
            print(f"ITERATION {n} IN PROGRESS...")
        gain = [1 for _ in ticks]
        period_so_far = 0
        while period_so_far < simulation_period:
            returns_start = int(np.random.uniform(0, trading_days - 1))
            blk_size = int(np.random.geometric(p=1 / mean_block_size))
            period_so_far += blk_size

            for t in range(num_ticks):
                tick = ticks[t]
                for i in range(returns_start, returns_start + blk_size):
                    i_valid = i % trading_days  # Go back to day zero is block exceeds present trading day

                    gain[t] *= np.exp(gain_distributions[tick][i_valid])

        result.append(gain)
    return result

def get_expected_gain(daily_gains, period=21, N=10000):
    simulated_gains = []
    trading_days = len(daily_gains)
    for n in range(N):
        period_gain = 1
        for day in range(period):
            random_day = int(np.random.uniform(0, trading_days-1))
            period_gain *= np.exp(daily_gains[random_day])
        simulated_gains.append(period_gain)
    return np.mean(simulated_gains)

@st.cache_data
def maximum_drawdown(ticks, simulation_period, gain_distributions, weights, N=10000, mean_block_size=2.0):

    trading_days = len(gain_distributions[ticks[0]])
    num_ticks = len(ticks)
    drawdowns = []  # Should be N by  M
    times = [] # Should be N by M

    for n in range(N):
        if n % 500 == 0:
            print(f"ITERATION {n} IN PROGRESS...")

        tick_gain = [1 for _ in ticks]
        period_so_far = 0

        drawdown = 1.0
        time_of_drawdown = 0
        while period_so_far < simulation_period:

            returns_start = int(np.random.uniform(0, trading_days - 1))
            blk_size = int(np.random.geometric(p=1 / mean_block_size))
            period_so_far += blk_size
            for i in range(returns_start, returns_start + blk_size):
                i_valid = i % trading_days  # Go back to day zero is block exceeds present trading day
                for t in range(num_ticks):
                    tick = ticks[t]
                    tick_gain[t] *= np.exp(gain_distributions[tick][i_valid])

                portfolio_profit = np.dot(weights, tick_gain) - 1
                if portfolio_profit < drawdown:
                    drawdown = portfolio_profit
                    time_of_drawdown = i
        drawdowns.append(drawdown)
        times.append(time_of_drawdown)

    return times, drawdowns

G = np.array([[0, 0], [0, 0]])

simulation_size = st.radio(
    "Select # of Simulations (More simulations reduces variance in results but takes longer) ",
    ["10000", "15000", "20000", "25000", "30000", "35000"]
)
simulation_size = int(simulation_size)
period = st.number_input(
    "How many trading days into the future would you like to simulate? (longer periods will take more time)",
    min_value=30, max_value=1000, value=252, step=1, key='period')
period = int(period)
blk_size = st.number_input(
    "What should be the expected/mean block size (in days) used for simulation? Smaller sizes may fail to capture"
    " serial correlation in daily returns, but high sizes may underestimate independence and inadvertently "
    "reproduce unlikely historical market events. The default is 2.0 days.",
    min_value=1.0, max_value=5.0, value=2.0, step=0.2, key='blk_size')
blk_size = float(blk_size)
st.write("Please enter your cVaR risk thresholds and corresponding tail sizes below.")
cVars = st.data_editor(
    ["0.10"],
    num_rows="dynamic",
    column_config={
        "value": st.column_config.TextColumn(
            "Risk tolerance? (Decimal)",
            help="Click + at the bottom to add more",
            required=True,
        )
    },
    use_container_width=True, key='cVars'
)
alphas = st.data_editor(
    ['0.80'],
    num_rows="dynamic",
    column_config={
        "value": st.column_config.TextColumn(
            "Alpha value (1 - tail size)",
            help="Click + at the bottom to add more",
            required=True,
        )
    },
    use_container_width=True, key='alphas'
)
st.write("The lambda parameter can help to penalize portfolios that exhibit poor diversification."
         " If you do not want to penalize allocations for poor diversification, use lambda=0.0"
         " For moderate penalization, use lambda from 0.2 to 0.5. \n "
         " For higher penalization, use lambda=0.5 to 1.0")

lambdas = st.data_editor(
    ['0'],
    num_rows="dynamic",
    column_config={
        "value": st.column_config.TextColumn(
            "Lambda",
            help="Click + at the bottom to add more",
            required=True,
        )
    },
    use_container_width=True, key='lambdas'
)

pie_colour_dict = {}

for i in range(len(tickers)):
    color = pie_chart_colours[i % len(pie_chart_colours)]
    pie_colour_dict[tickers[i]] = color

correlation_matrix = pd.DataFrame(get_data(tickers, historical_window)).corr().to_numpy()

if st.button("Start Bootstrapping and Portfolio Optimization?", key='optimization'):

    def correlation_score(weights):
        score = 0
        k = len(weights)
        for v in range(k):
            for w in range(k):
                score += weights[v] * weights[w] * correlation_matrix[v][w]
        return score


    empirical_gains_distributions = get_data(tickers, historical_window)
    G = np.array(block_bootstrap_returns(tickers, period, empirical_gains_distributions,
                                         N=simulation_size, mean_block_size=blk_size))
    N, k = G.shape

    st.divider()

    cVars = [float(cv) for cv in cVars]
    alphas = [float(a) for a in alphas]
    lambdas = [float(l) for l in lambdas]

    n_tests = len(alphas)

    for _ in range(n_tests):
        if not len(alphas) == len(cVars) == len(lambdas):
            st.write(
                "Lengths of inputs differ, please ensure one-to-one correspondence between your chosen cVars, alphas, and lambdas...")
            break

        risk_limit = cVars[_]
        alpha = alphas[_]


        def objective(x):
            weights = x[:k]

            portfolio_returns = G @ weights - 1

            concentration = correlation_score(weights)
            # Negative because minimize() minimizes...
            return -np.mean(portfolio_returns) + lambdas[_] * concentration


        def risk_constraint(x):
            weights = x[:k]
            z = x[k]

            losses = 1 - G @ weights

            cvar = (
                    z + np.mean(np.maximum(losses - z, 0))
                    / (1 - alpha)
            )

            return risk_limit - cvar  # Negative if cvar exceeds risk tolerance...


        # No short selling; no individual stock above 100%
        bounds = [(0, 1)] * k + [(None, None)]

        # Initial allocations
        initial = np.append(
            np.ones(k) / k,
            0
        )

        results = []
        num_tests = len(alphas)

        constraints = [
            {
                'type': 'eq',
                'fun': lambda x: np.sum(x[:k]) - 1
            },
            {
                'type': 'ineq',
                'fun': risk_constraint
            }
        ]

        result = minimize(
            objective,
            initial,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,  # ignore warning...
            options={
                'maxiter': 250,
                'ftol': 1e-7,
            }
        )

        st.write(f"\nResults for ALPHA={alphas[_]}, RISK={cVars[_] * 100:.1f}%, LAMBDA={lambdas[_]} ... \n")
        if result.success:
            optimal_weights = result.x[:k]
            maximum_return = np.mean(G @ optimal_weights) - 1
            rounded_weights = [round(w, 3) for w in optimal_weights]
            df = pd.DataFrame({"TICKERS": tickers, "WEIGHTS": rounded_weights})
            fig = px.pie(df, values='WEIGHTS', names='TICKERS', title=f'Optimal Weight Allocations',
                         color='TICKERS', color_discrete_map=pie_colour_dict)
            st.plotly_chart(fig, use_container_width=True, key=f'pie{_}')
            st.write(f"Optimal expected return is {maximum_return * 100:.1f} %")
            st.write("Estimated CVaR is ", round(risk_limit - risk_constraint(result.x), 5))
            st.divider()
        else:
            st.write("**No convergence!** Maybe your risk tolerance is too low given your choice of possible assets?")

st.divider()
st.write("If you wish to analyze an **existing portfolio**, please see below.\n")
st.write("Please select the stocks in your existing portfolio")
tickers_existing = st.data_editor(
    ["AAPL"],
    num_rows="dynamic",
    column_config={
        "value": st.column_config.TextColumn(
            "Ticker name",
            help="Click + at the bottom to add more",
            required=True,
        )
    },
    use_container_width=True, key='tickers2'
)
st.write("Please enter the corresponding price-adjusted weights of each asset in your portfolio...")
weights_existing = st.data_editor(
    ["1.0"],
    num_rows="dynamic",
    column_config={
        "value": st.column_config.TextColumn(
            "Weight Allocation",
            help="Click + at the bottom to add more",
            required=True,
        )
    },
    use_container_width=True, key='portfolio_weights'
)

weights_existing = [float(w) for w in weights_existing]
if abs(sum(weights_existing) - 1.0) > 0.001:
    st.write("Invalid allocations, please make sure weights sum to one...")

option = st.selectbox("What would you like to calculate?",
                      ("Associated CDF for a VaR", "Associated cVaR with a quantile",
                       "Full Quantile Chart for Estimated Returns", "Estimated Maximum Drawdown over Specified Period",
                       "Individual Stock Contributions to Volatility and Estimated Returns"))

q = []
c = []
drawdown_period = 0

if option == "Associated cVaR with a quantile":
    q = st.data_editor(
        ['0.8'],
        num_rows="dynamic",
        column_config={
            "value": st.column_config.TextColumn(
                "Quantile",
                help="Click + at the bottom to add more",
                required=True,
            )
        },
        use_container_width=True, key='quantile'
    )
    q = [float(_) for _ in q]
elif option == "Associated CDF for a VaR":
    c = st.data_editor(
        ['0'],
        num_rows="dynamic",
        column_config={
            "value": st.column_config.TextColumn(
                "VaR",
                help="Click + at the bottom to add more",
                required=True,
            )
        },
        use_container_width=True, key='Var2'
    )
    c = [float(_) for _ in c]
elif option ==  "Estimated Maximum Drawdown over Specified Period":
    drawdown_period = st.number_input("Over what period would you like to test the maximum drawdown?",
                                      min_value=0, max_value = 1000, step=1, value=252)
    drawdown_period = int(drawdown_period)

returns = pd.DataFrame(get_data(tickers_existing, historical_window))

correlation_matrix = returns.corr()
correlation_matrix_numeric = correlation_matrix.to_numpy()

if st.button("Start Portfolio Analysis?", key="existing"):
    empirical_gains_distributions = get_data(tickers_existing, historical_window)
    G = np.array(block_bootstrap_returns(tickers_existing, period, empirical_gains_distributions,
                                         N=simulation_size, mean_block_size=blk_size))
    portfolio_returns = G @ weights_existing - 1
    if option == "Associated cVaR with a quantile":
        sorted_returns = np.sort(portfolio_returns)
        cVars = []
        for _ in q:
            slice = sorted_returns[0:round((1 - _) * sorted_returns.size)]
            cVars.append(-1 * np.mean(slice))
        df = pd.DataFrame({"Quantiles": q, "cVaR": cVars})
        fig_cVaR = px.line(df, x='Quantiles', y='cVaR', markers=True)
        st.plotly_chart(fig_cVaR, use_container_width=True, key='cVaR')
    elif option == "Associated CDF for a VaR":
        cdfs = []
        for _ in c:
            CDF = np.round(cdf(portfolio_returns, -_), 3)
            cdfs.append(1 - CDF)
        df = pd.DataFrame({"VaR": c, "CDF": cdfs})
        fig_Q = px.line(df, x='VaR', y='CDF', markers=True)
        st.plotly_chart(fig_Q, use_container_width=True, key='CDF')
    elif option == "Full Quantile Chart for Estimated Returns":
        betas = [x / 100 for x in range(2, 99)]
        quants = []
        for b in betas:
            quants.append(np.quantile(portfolio_returns, b))
        df = pd.DataFrame({"p": betas, "Maximum Estimated Returns": quants})
        fig_full = px.line(df, x='p', y='Maximum Estimated Returns', markers=False)
        fig_full.add_hline(y=0.0, line_width=1.0, line_color="grey")
        fig_full.add_vline(x=0.10, line_width=2.0, line_color="magenta", line_dash="dash")
        fig_full.add_vline(x=0.50, line_width=2.0, line_color="orange", line_dash="dash")
        fig_full.add_vline(x=0.90, line_width=2.0, line_color="magenta", line_dash="dash")
        st.plotly_chart(fig_full, use_container_width=True, key='Full')

    elif option == "Estimated Maximum Drawdown over Specified Period":
        times, drawdowns = maximum_drawdown(tickers_existing, drawdown_period, empirical_gains_distributions,
                                            weights_existing, N=simulation_size, mean_block_size=blk_size)
        times = np.array(times)
        drawdowns = np.array(drawdowns)
        betas = [x / 100 for x in range(2, 99)]
        quants = []
        for b in betas:
            quants.append(np.quantile(drawdowns, b))

        df_drawdown = pd.DataFrame({"p": betas, "Drawdown": quants})
        drawdown_fig = px.line(df_drawdown, x="p", y="Drawdown")
        drawdown_fig.add_hline(y=0.0, line_width=1.0, line_color="grey")
        drawdown_fig.add_vline(x=0.10, line_width=2.0, line_color="yellow", line_dash="dash")
        drawdown_fig.add_vline(x=0.50, line_width=2.0, line_color="orange", line_dash="dash")
        drawdown_fig.add_vline(x=0.90, line_width=2.0, line_color="yellow", line_dash="dash")
        st.plotly_chart(drawdown_fig, width="stretch", key='drawdown')
        st.write("**Please note** that the maximum drawdown is only relative to the price at time zero...")

    else:
        returns_contribution = []
        volatilities = []
        for _ in range(len(tickers_existing)):
            tick = tickers_existing[_]
            daily_gains = empirical_gains_distributions[tick]
            expected_monthly_gain = get_expected_gain(daily_gains, period=21)
            contribution = weights_existing[_] * (expected_monthly_gain-1)
            returns_contribution.append(contribution)
            volatilities.append(np.sqrt(np.var(np.exp(daily_gains))))
        total_gain = sum(returns_contribution)
        returns_contribution = [round(100 * C/total_gain, 2) for C in returns_contribution]


        # Construct covariance matrix
        covariance_matrix = (
                np.outer(volatilities, volatilities)
                * correlation_matrix_numeric
        )

        # Portfolio volatility
        portfolio_volatility = np.sqrt(
            weights_existing @ covariance_matrix @ weights_existing
        )

        # Individual contributions
        risk_contributions = (
                weights_existing * (covariance_matrix @ weights_existing)
                / portfolio_volatility
        )

        # Percentage contributions
        percentage_contributions = (
                np.round(100 * risk_contributions / portfolio_volatility, 2)
        )

        # 1. Prepare sample data in wide format
        df = pd.DataFrame({
            "Ticker": tickers_existing,
            "Returns Contribution": returns_contribution,
            "Volatility Contribution": percentage_contributions,
        })

        fig_bar = go.Figure(
            data=[
                go.Bar(name="Returns", x=df["Ticker"], y=df["Returns Contribution"]),
                go.Bar(name="Volatility", x=df["Ticker"], y=df["Volatility Contribution"]),
            ]
        )
        fig_bar.update_layout(
            barmode="group",
            bargap=0.4,
            title="Ticker Contributions to Expected Returns and Portfolio Volatility",
            xaxis_title="Ticker",
            yaxis_title="% Contribution",
        )
        st.plotly_chart(fig_bar, use_container_width=True, key='contribution_bar')

    st.write(f"Mean estimated returns of portfolio in {period} days is **{100 * np.mean(portfolio_returns):.1f}%**")
    st.write(f"Median estimated returns of portfolio in {period} days is **{100 * np.median(portfolio_returns):.1f}%**")
    skewness = skew(portfolio_returns)
    st.write(f"Skewness of estimated returns distribution is **{skewness:.2f}**")

option_corr = st.selectbox("Would you like to examine the correlation in performance between stocks in your portfolio?",
                      ("No", "Yes"))
if option_corr == "Yes":

    if len(tickers_existing) > 0:

        def correlation_score(weights):
            print(weights)
            score = 0
            k = len(weights)
            for v in range(k):
                for w in range(k):
                    score += weights[v] * weights[w] * correlation_matrix_numeric[v][w]
            return score


        fig_heatmap = px.imshow(
            correlation_matrix,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
            title="Stock Return Correlation Matrix"
        )

        fig_heatmap.update_layout(
            coloraxis_colorbar=dict(title="Correlation"),
            height=600
        )

        st.plotly_chart(fig_heatmap, use_container_width=True)
        score = correlation_score(weights_existing)
        st.write(f"The diversification score for your portfolio is **{score:.3f}** (0 is perfect diversification, "
                 f"1 is no diversification). **Please note** this metric could be misleading if index funds are "
                 f"included in the portfolio.")
        if score >= 0.5:
            st.write(f"Your specified portfolio appears to exhibit little diversification. This could be due to a "
                     f"combination of investing in too few companies, or investing in "
                     f"companies in similar sectors with highly correlated performances.")


st.divider()