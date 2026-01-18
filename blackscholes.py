import streamlit as st
import numpy as np
import math
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt

from numpy.polynomial import polynomial
from scipy.stats import norm

st.set_page_config(
    page_title="Black-Scholes pricing options",
    page_icon=":chart_with_upwards_trend:",
    layout="wide",
)
st.title("Black-Scholes pricing options")

st.write("""
An interactive tool for pricing European and American options.
""")

st.markdown("---")
st.markdown("## The analytical Black-Scholes fair price for European Options")

st.write("""
The Black-Scholes stochastic differential equation allows us to find the fair price $V$ of certain finanical derivatives [1]. 
Given the input parameters of the *sidebar*, the CALL and PUT options are fairly priced at the date of expiry at:
""")

col1, col2, col3, col4 = st.columns([1,1,1,1])  

st.sidebar.markdown("## Created by: " + "dr. J.J. Postema")
st.sidebar.markdown(
    "[![LinkedIn](https://img.shields.io/badge/LinkedIn-blue?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/jasper-postema-1637ab175/)"
    " [![GitHub](https://img.shields.io/badge/GitHub-black?logo=github&logoColor=white)](https://github.com/JJPostema)"
)

st.sidebar.markdown("---")  # ← This creates a horizontal line
st.sidebar.markdown('# Global parameters')
options = ["US Dollar ($)", "Euro (€)", "Pound Sterling (£)"]

# Create a selectbox with the first option selected by default
selected_option = st.sidebar.selectbox("Currency", options, index = 0)
if selected_option == "US Dollar ($)":
    curr_symbol = "$" 
elif selected_option == "Euro (€)":
    curr_symbol = "€" 
else:
    curr_symbol = "£"

st.sidebar.markdown("---")  # ← This creates a horizontal line
st.sidebar.markdown('# European option parameters')

stock       = st.sidebar.slider("Current Stock Price", 1, 100)
strike      = st.sidebar.slider("Strike Price", 1, 100)
time        = st.sidebar.slider("Years Until Expiry", 0.0, 5.0, step = 0.5)
volatility  = st.sidebar.slider("Volatility", min_value = 0.00, max_value = 1.00, step = 0.01)
r           = st.sidebar.slider("Risk-free Interest Rate",
                                min_value = 0.0,
                                max_value = 0.1,
                                step = 0.01,
                                format = "%.2f",
                                help = "For a reflection of the real market, the 10 year US Treasury Bonds may provide great estimates.")

st.sidebar.markdown("---")  # ← This creates a horizontal line
st.sidebar.markdown('# American option parameters')

dividend    = st.sidebar.slider("Dividend Return", 0.00, 0.10, step = 0.01)


card_style = """ <div style=" background-color: {bg_color}; 
padding: 20px; border-radius: 10px; text-align: center; ">
<div style="font-size: 18px; font-weight: bold;">{label}</div> 
<div style="font-size: 28px; font-weight: bold;">{curr_symbol}{value}</div> </div> """

def calcCallPutValue(S, K, T, sigma, r, div) -> float:
    d1 = (np.log(S / K) + (r - div + sigma * sigma / 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    callValue = S * np.exp(-div * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    putValue = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    return callValue, putValue

call_value, put_value = calcCallPutValue(stock, strike, time, volatility, r, dividend)

st.write("""""")

st.write("""""")

st.write("""
As we assume that assets pay no dividends, it is well-known that the American CALL and PUT options are priced identically to the European options, since it is sub-optimal to exercise an option before maturity.
Intuitively, this is because
""")
st.write("""1) We lose out on the increasing value of money by having paid a strike price $K$ before maturity, and""")
st.write("""2) We lose the right of exercising the option in the future.""")

st.write("""
Given only these 5 parameters, American and European options have equal fair pricing under the Black-Scholes model.
The two deviate when dividends are introcuded.
In the sidebar, we therefore introduce the dividend returns $d$ as a fraction of the total asset value under American Option parameters.""")


# American options

def american_option_mc(S0, K, T, r, sigma, q, M = 50, N = 100000, option_type = 'put', seed = 42):
    """
    Longstaff-Schwartz Monte Carlo pricer for American options.
    Returns: price, optimal exercise times per path, and simulated stock paths.
    """

    np.random.seed(seed)
    dt = T / M
    discount = np.exp(-r * dt)

    # step 1) simulate individual stocks
    S = np.zeros((N, M + 1))
    S[:, 0] = S0

    for t in range(1, M + 1):
        Z = np.random.randn(N)
        S[:, t] = S[:, t-1] * np.exp(
            (r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
        )

    # --- Step 2: intrinsic payoff ---
    if option_type == 'put':
        payoff = np.maximum(K - S, 0)
    else:
        payoff = np.maximum(S - K, 0)

    # --- Step 3: backward induction ---
    V = payoff[:, -1].copy()
    exercise_times = np.full(N, T)

    for t in range(M - 1, 0, -1):
        itm = payoff[:, t] > 0

        if np.any(itm):
            X = S[itm, t]
            Y = V[itm] * discount

            # Quadratic regression for continuation value
            coeffs = np.polyfit(X, Y, 2)
            cont_value = np.polyval(coeffs, X)

            # Exercise decision
            exercise = payoff[itm, t] > cont_value

            # Update value function
            V[itm] = np.where(exercise,
                              payoff[itm, t],
                              V[itm] * discount)

            # Store first exercise time
            exercise_times[itm] = np.where(
                exercise & (exercise_times[itm] == T),
                t * dt,
                exercise_times[itm]
            )

        V[~itm] *= discount

    # --- Step 4: price ---
    price = np.mean(V) * discount

    return price, exercise_times, S

price_call, call_time, _ = american_option_mc(stock, strike, time, r, volatility, dividend, M = 50, N = 100000, option_type = 'call')
price_put, put_time, _   = american_option_mc(stock, strike, time, r, volatility, dividend, M = 50, N = 100000, option_type = 'put')

with col2:
    st.markdown(card_style.format(
        bg_color = "#2B581D", 
        label = "CALL Value", 
        value = round(call_value, 2), 
        curr_symbol = curr_symbol
    ), unsafe_allow_html = True)
with col3:
    st.markdown(card_style.format(
        bg_color = "#822B78", 
        label = "PUT Value", 
        value = round(put_value, 2), 
        curr_symbol = curr_symbol
    ), unsafe_allow_html = True)

st.markdown("---")  # separator

st.markdown("## American Options priced under Monte Carlo")

st.markdown("""In the Black-Scholes model, there exists no analytical solution for American options. 
However, we can estimate fair prices reasonably well using Monte Carlo, in particular the Longstaff-Schwartz algorithm.""")

col1, col2, col3, col4 = st.columns([1,1,1,1])  # middle column narrower
with col2:
    st.markdown(card_style.format(
        bg_color = "#2B581D", 
        label = "CALL Value", 
        value = round(price_call, 2), 
        curr_symbol = curr_symbol
    ), unsafe_allow_html = True)
with col3:
    st.markdown(card_style.format(
        bg_color = "#822B78", 
        label = "PUT Value", 
        value = round(price_put, 2), 
        curr_symbol = curr_symbol
    ), unsafe_allow_html = True)

# run Monte Carlo
M = 50          # MC time steps
N = 100000      # parallel instances

price_call, call_time, S_call = american_option_mc(
    stock, strike, time, r, volatility, dividend,
    M = M, N = N, option_type = 'call')

price_put, put_time, S_put = american_option_mc(
    stock, strike, time, r, volatility, dividend,
    M = M, N = N, option_type = 'put')

dt = time / M
call_ex_idx = np.clip((call_time / dt).round().astype(int), 0, M)
put_ex_idx  = np.clip((put_time  / dt).round().astype(int), 0, M)

call_payoff_at_ex = np.maximum(S_call[np.arange(N), call_ex_idx] - strike, 0)
put_payoff_at_ex = np.maximum(strike - S_put[np.arange(N), put_ex_idx], 0)

st.markdown("""""")

st.markdown("""
Below, we show the results of an $N = 10^5$ Monte Carlo simulation, where the optimal time to exercise an option is plotted against time.
Note that for zero dividend, we approximately obtain European option pricing, while for large dividends, exercising options before the expiry date becomes more viable.
""")

st.markdown("""""")

col1, col2 = st.columns([1,1])

with col1:
    fig1 = plt.figure(figsize = (6,4))
    plt.scatter(call_time, call_payoff_at_ex, s = 2, alpha = 0.3)
    plt.axvline(call_time.mean(), color = 'red', linestyle = '--', linewidth = 1, alpha = 0.4)
    plt.xlabel("Optimal exercise time (years)")
    plt.ylabel("CALL payoff at exercise")
    plt.title("American CALL Optimal Exercise Map")
    plt.grid(alpha = 0.3)
    st.pyplot(fig1)

with col2:
    fig2 = plt.figure(figsize = (6,4))
    plt.scatter(put_time, put_payoff_at_ex, s = 2, alpha = 0.3)
    plt.axvline(put_time.mean(), color = 'red', linestyle = '--', linewidth = 1, alpha = 0.4)
    plt.xlabel("Optimal exercise time (years)")
    plt.ylabel("PUT payoff at exercise")
    plt.title("American PUT Optimal Exercise Map")
    plt.grid(alpha = 0.3)
    st.pyplot(fig2)

st.markdown("""---""")

st.markdown("""## Sources""")

st.markdown("""[1] M.J. Kozdron. Lectures on Stochastic Calculus with Applications to Finance.""")