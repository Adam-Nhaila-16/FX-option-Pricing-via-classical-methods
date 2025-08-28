#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Pricing d'une option européenne EUR/USD (call ou put)
• Formule fermée de Garman–Kohlhagen
• Monte-Carlo simple (Brownien géométrique continu)
• Affichage de chemins simulés + convergence MC
"""

import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from scipy.stats import norm
import pandas as pd
import matplotlib.dates as mdates
from datetime import datetime


# 1.  Garman–Kohlhagen (call et put)
def gk_price(opt_type: str, S0: float, K: float, T: float,
             r_d: float, r_f: float, sigma: float) -> float:
    d1 = (np.log(S0 / K) + (r_d - r_f + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    df_d, df_f = np.exp(-r_d * T), np.exp(-r_f * T)
    if opt_type == 'call':
        return S0 * df_f * norm.cdf(d1) - K * df_d * norm.cdf(d2)
    elif opt_type == 'put':
        return K * df_d * norm.cdf(-d2) - S0 * df_f * norm.cdf(-d1)
    else:
        raise ValueError("opt_type doit être 'call' ou 'put'.")


# 2.  Monte-Carlo simple
def mc_price(opt_type: str, S0: float, K: float, T: float,
             r_d: float, r_f: float, sigma: float,
             n_sim: int, seed: int = 42, return_paths: bool = False):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal(n_sim)
    ST = S0 * np.exp((r_d - r_f - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)

    if opt_type == 'call':
        payoffs = np.maximum(ST - K, 0.0)
    elif opt_type == 'put':
        payoffs = np.maximum(K - ST, 0.0)
    else:
        raise ValueError("opt_type doit être 'call' ou 'put'.")

    disc = np.exp(-r_d * T)
    discounted = disc * payoffs
    price = discounted.mean()
    stderr = discounted.std(ddof=1) / np.sqrt(n_sim)

    return (price, stderr, discounted) if return_paths else (price, stderr, None)


# 3.  Simulation de chemins
def simulate_paths(S0, mu, sigma, T, n_steps, m_paths, seed=1):
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    ln_S = np.log(S0) + np.cumsum(
        (mu - 0.5 * sigma**2) * dt +
        sigma * np.sqrt(dt) * rng.standard_normal((m_paths, n_steps)),
        axis=1
    )
    ln_S = np.insert(ln_S, 0, np.log(S0), axis=1)
    return np.exp(ln_S)


# 4.  Programme principal
def main():
    ticker = "EURUSD=X"
    r_d, r_f = 0.04119, 0.01848

    # Inputs utilisateur
    opt_type = input("Type ('call' ou 'put') : ").strip().lower()
    K        = float(input("Strike (ex. 1.10)  : "))
    T        = float(input("Maturité (années)  : "))
    n_sim    = int(input("Nb de simulations MC (ex. 200000) : "))
    vol_in   = input("Vol annualisée (decimal) ou vide → histo 50j : ").strip()
    volume   = float(input("Notional en euro : "))

    # Récupération spot et vol
    df = yf.download(ticker, period="60d", progress=False)
    px = df["Adj Close"] if "Adj Close" in df else df["Close"]
    S0 = float(px.iloc[-1])

    if vol_in:
        sigma = float(vol_in)
    else:
        rets = np.log(px[-50:] / px[-50:].shift(1)).dropna()
        sigma = float(rets.std(ddof=1).squeeze() * np.sqrt(252))

    # Affichage paramètres
    print(f"\n--- Paramètres ---")
    print(f"Option type       : {opt_type}")
    print(f"Strike            : {K:.4f}")
    print(f"Maturité (T)      : {T:.4f} ans")
    print(f"Volatilité σ      : {sigma:.4f}")
    print(f"Spot EUR/USD      : {S0:.4f}")
    print(f"Volume nominal    : {volume:.1f} €")
    print(f"Nb de simulations : {n_sim}")

    # Pricing
    price_mc, stderr, discounted = mc_price(opt_type, S0, K, T, r_d, r_f, sigma, n_sim, return_paths=True)
    ci_low, ci_high = price_mc - 1.96 * stderr, price_mc + 1.96 * stderr
    price_gk = gk_price(opt_type, S0, K, T, r_d, r_f, sigma)

    total_mc = price_mc * volume
    total_gk = price_gk * volume
    total_ci_low = ci_low * volume
    total_ci_high = ci_high * volume

    # Convergence MC
    running_mean = np.cumsum(discounted) / np.arange(1, n_sim + 1)
    plt.style.use('dark_background')
    fig2, ax2 = plt.subplots(figsize=(12, 6))
    ax2.plot(np.arange(1, n_sim + 1), running_mean, label='Moyenne MC')
    ax2.axhline(price_gk, color='magenta', linestyle='--', label='GK')
    ax2.set_title("Convergence de l'estimation MC")
    ax2.set_xlabel("Nombre de simulations")
    ax2.set_ylabel("Prix unitaire")
    ax2.grid(True, linestyle='--', alpha=0.3)
    ax2.legend()
    plt.show()

    # Résultats
    print(f"\n--- Résultats unitaires ---")
    print(f"Monte-Carlo       : {price_mc:.6f}")
    print(f"IC 95%            : [{ci_low:.6f}, {ci_high:.6f}]")
    print(f"Garman-Kohlhagen  : {price_gk:.6f}")
    print(f"\n--- Résultats notionnels ---")
    print(f"MC total          : {total_mc:.2f} EUR")
    print(f"IC 95% total      : [{total_ci_low:.2f}, {total_ci_high:.2f}]")
    print(f"GK total          : {total_gk:.2f} EUR")
    print(f"\nErreur théorique vs MC en %: {abs(price_gk - price_mc) / price_gk * 100:.6f}")

    # Graphique chemins simulés
    paths = simulate_paths(S0, r_d - r_f, sigma, T, n_steps=100, m_paths=50)
    dates = pd.date_range(datetime.today(), periods=101, freq=f"{int(T*365/100)}D")
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for i, path in enumerate(paths):
        ax.plot(dates, path, alpha=0.9, linewidth=0.7, color=colors[i % len(colors)])
    ax.set_title("Chemins simulés EUR/USD")
    ax.set_xlabel("Date")
    ax.set_ylabel("Spot (USD/EUR)")
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d/%m/%Y'))
    fig.autofmt_xdate(rotation=30, ha='right')
    plt.show()


if __name__ == "__main__":
    main()
