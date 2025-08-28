#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pricing d'une option asiatique arithmétique EUR/USD (call ou put)
• Monte-Carlo simple (Brownien géométrique continu)
• Nombre de pas MC fixé pour précision élevée
• Affichage de chemins simulés + convergence MC
"""

import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
from datetime import datetime

# Constante de précision pour le MC asiatique
N_STEPS = 500  # Nombre de pas pour MC asiatique (précision élevée, on se fiche du temps)

def mc_price_asian(opt_type: str,
                   S0: float,
                   K: float,
                   T: float,
                   r_d: float,
                   r_f: float,
                   sigma: float,
                   n_sim: int,
                   n_steps: int,
                   seed: int = 42,
                   return_paths: bool = False) -> tuple[float, float, np.ndarray | None]:
    """
    Monte Carlo pour une option asiatique arithmétique:
    - simulate S(t) aux n_steps+1 dates uniformes
    - calcul de la moyenne arithmétique sur chaque chemin
    - payoff = max(A - K, 0) ou max(K - A, 0)
    """
    dt = T / n_steps
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n_sim, n_steps))
    drift = (r_d - r_f - 0.5 * sigma**2) * dt
    diffusion = sigma * np.sqrt(dt) * Z
    ln_S = np.cumsum(drift + diffusion, axis=1)
    ln_S = np.hstack((np.zeros((n_sim, 1)), ln_S))
    S_paths = S0 * np.exp(ln_S)

    A = S_paths.mean(axis=1)
    if opt_type == 'call':
        payoffs = np.maximum(A - K, 0.0)
    elif opt_type == 'put':
        payoffs = np.maximum(K - A, 0.0)
    else:
        raise ValueError("opt_type doit être 'call' ou 'put'.")

    df = np.exp(-r_d * T)
    discounted = df * payoffs
    price = discounted.mean()
    stderr = discounted.std(ddof=1) / np.sqrt(n_sim)
    return (price, stderr, discounted if return_paths else None)


def simulate_paths(S0, mu, sigma, T, n_steps, m_paths, seed=1):
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    ln_S = np.log(S0) + np.cumsum(
        (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * rng.standard_normal((m_paths, n_steps)),
        axis=1
    )
    ln_S = np.insert(ln_S, 0, np.log(S0), axis=1)
    return np.exp(ln_S)

def main():
    ticker = "EURUSD=X"
    r_d, r_f = 0.04124, 0.01847

    # Inputs utilisateur (terminal)
    opt_type = input("Type ('call' ou 'put') : ").strip().lower()
    K        = float(input("Strike (ex. 1.10)  : "))
    T        = float(input("Maturité (années)  : "))
    n_sim    = int(input("Nb de simulations MC (ex. 200000) : "))
    vol_in   = input("Vol annualisée (decimal) ou vide → histo 50j : ").strip()
    volume   = float(input("Notional en euro : "))

    # Nombre de pas fixé
    n_steps = N_STEPS

    # Récupération spot et vol
    df = yf.download(ticker, period="60d", progress=False)
    px = df.get("Adj Close", df["Close"])
    S0 = float(px.iloc[-1])

    if vol_in:
        sigma = float(vol_in)
    else:
        rets = np.log(px[-50:] / px[-50:].shift(1)).dropna()
        sigma = float(rets.std(ddof=1) * np.sqrt(252))

    # Affichage des paramètres
    print(f"\n--- Paramètres ---")
    print(f"Option type       : {opt_type}")
    print(f"Strike            : {K:.4f}")
    print(f"Maturité (T)      : {T:.4f} ans")
    print(f"Nb de pas MC      : {n_steps} (fixé pour précision)")
    print(f"Volatilité σ      : {sigma:.4f}")
    print(f"Spot EUR/USD      : {S0:.4f}")
    print(f"Volume nominal    : {volume:.1f} €")
    print(f"Nb de simulations : {n_sim}")

    # Pricing MC asiatique
    price_mc, stderr, discounted = mc_price_asian(
        opt_type, S0, K, T, r_d, r_f, sigma, n_sim, n_steps, return_paths=True
    )
    ci_low, ci_high = price_mc - 1.96 * stderr, price_mc + 1.96 * stderr

    # --- Graphique chemins simulés ---
    paths = simulate_paths(S0, r_d - r_f, sigma, T, n_steps, m_paths=50)
    start = datetime.today()
    end = start + pd.Timedelta(days=T * 365)
    dates = pd.date_range(start, end, periods=n_steps + 1)

    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for i, path in enumerate(paths):
        ax.plot(dates, path, alpha=0.9, linewidth=0.7, color=colors[i % len(colors)])
    ax.set_title("Chemins simulés EUR/USD (Asiatique)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Spot (USD/EUR)")
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d/%m/%Y'))
    fig.autofmt_xdate(rotation=30, ha='right')
    plt.tight_layout()
    plt.show()

    # --- Graphique convergence MC ---
    running_mean = np.cumsum(discounted) / np.arange(1, n_sim + 1)
    fig2, ax2 = plt.subplots(figsize=(12, 6))
    ax2.plot(np.arange(1, n_sim + 1), running_mean, label='Moyenne MC')



    ax2.set_title("Convergence de l'estimation MC (Asiatique)")
    ax2.set_xlabel("Nombre de simulations")
    ax2.set_ylabel("Prix unitaire")
    ax2.grid(True, linestyle='--', alpha=0.3)
    ax2.legend()
    plt.tight_layout()
    plt.show()

    # Résultats
    total_mc = price_mc * volume
    print(f"\n--- Résultats unitaires ---")
    print(f"Monte-Carlo asiatique : {price_mc:.6f}")
    print(f"IC 95%                : [{ci_low:.6f}, {ci_high:.6f}]")
    print(f"\n--- Résultats notionnels ---")
    print(f"MC total              : {total_mc:.2f} EUR")


if __name__ == "__main__":
    main()
