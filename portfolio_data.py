import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import datetime as dt
import matplotlib.pyplot as plt

# The code to unlock the display limit
pd.set_option('display.max_rows', None)

# 1. PAGE SETUP
st.set_page_config(page_title="Portfolio Optimizer", layout="wide")
st.title("📈 Quantitative Portfolio Optimizer")
st.markdown("Build the Efficient Frontier and mathematically optimize your asset allocation.")

# 2. SIDEBAR (User Inputs)
st.sidebar.header("Model Parameters")
ticker_input = st.sidebar.text_input("Enter Tickers (comma-separated)", "RELIANCE.NS, HDFCBANK.NS, SBIN.NS, ITC.NS")
tickers = [t.strip() for t in ticker_input.split(',')]

num_portfolios = st.sidebar.slider("Number of Simulations", min_value=1000, max_value=10000, value=5000, step=1000)
risk_free_rate = st.sidebar.number_input("Risk-Free Rate (e.g., 0.07 for 7%)", value=0.07, format="%.2f")

@st.cache_data
def fetch_data(tickers):
    end_date = dt.datetime.today()
    start_date = end_date - dt.timedelta(days=5*365)
    data = yf.download(tickers, start=start_date, end=end_date)['Close']
    data.dropna(inplace=True)
    return data

# --- MAIN EXECUTION ---
if tickers:
    with st.spinner("Fetching market data..."):
        portfolio_data = fetch_data(tickers)
        
    st.subheader("Historical Market Prices (Last 5 Years)")
    
    # FIX: We removed .tail() so it shows all 5 years on your dashboard!
    st.dataframe(portfolio_data) 

    # --- MATH & SIMULATION ---
    log_returns = np.log(portfolio_data / portfolio_data.shift(1))
    log_returns.dropna(inplace=True)
    
    annual_returns = log_returns.mean() * 252
    cov_matrix = log_returns.cov() * 252

    results = np.zeros((3, num_portfolios))
    all_weights = []

    for i in range(num_portfolios):
        weights = np.random.random(len(tickers))
        weights /= np.sum(weights)
        all_weights.append(weights)
        
        portfolio_return = np.sum(annual_returns * weights)
        portfolio_std_dev = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
        sharpe_ratio = (portfolio_return - risk_free_rate) / portfolio_std_dev
        
        results[0,i] = portfolio_return
        results[1,i] = portfolio_std_dev
        results[2,i] = sharpe_ratio

    # Find the Optimal Portfolio
    max_sharpe_idx = np.argmax(results[2])
    optimal_return = results[0, max_sharpe_idx]
    optimal_volatility = results[1, max_sharpe_idx]
    optimal_weights = all_weights[max_sharpe_idx]
    optimal_sharpe = results[2, max_sharpe_idx]

    # --- DASHBOARD VISUALS ---
    st.divider()
    st.subheader("🏆 Optimal Portfolio Allocation (Maximum Sharpe Ratio)")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Expected Annual Return", f"{optimal_return*100:.2f}%")
    col2.metric("Expected Volatility (Risk)", f"{optimal_volatility*100:.2f}%")
    col3.metric("Sharpe Ratio", f"{optimal_sharpe:.2f}")

    weight_df = pd.DataFrame({"Asset": tickers, "Optimal Weight (%)": np.round(optimal_weights * 100, 2)})
    st.table(weight_df.set_index("Asset"))

    # --- PLOT THE EFFICIENT FRONTIER ---
    st.subheader("The Efficient Frontier")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    scatter = ax.scatter(results[1,:], results[0,:], c=results[2,:], cmap='viridis', marker='o', s=10, alpha=0.5)
    plt.colorbar(scatter, label='Sharpe Ratio')
    ax.scatter(optimal_volatility, optimal_return, marker='*', color='red', s=400, label='Optimal Portfolio')
    
    ax.set_title('Risk vs. Return')
    ax.set_xlabel('Volatility (Risk)')
    ax.set_ylabel('Expected Return')
    ax.legend()
    
    st.pyplot(fig)