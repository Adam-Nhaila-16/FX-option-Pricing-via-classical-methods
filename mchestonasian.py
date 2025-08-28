#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pricing d'une option asiatique arithmétique EUR/USD sous modèle de Heston
• Monte-Carlo (Full-truncation Euler)
• Calcul de la moyenne arithmétique sur chaque trajectoire
• Affichage de quelques trajectoires et convergence MC
"""

import math
import sys
from datetime import datetime
from typing import Tuple, Optional

import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

# Paramètres de simulation
N_STEPS = 1000        # Nombre de pas temporels (fixé pour précision)


def simulate_heston_paths(
    S0: float,
    v0: float,
    kappa: float,
    theta: float,
    sigma: float,
    rho: float,
    r_d: float,
    r_f: float,
    T: float,
    n_paths: int = 200_000,
    n_steps: int = N_STEPS,
    seed: int = 42,
) -> np.ndarray:
    """
    Simule des trajectoires (n_paths x (n_steps+1)) sous Heston (full-truncation Euler).
    """
    dt = T / n_steps
    sqrt_dt = math.sqrt(dt)
    rng = np.random.default_rng(seed)

    S = np.full(n_paths, S0, dtype=np.float64)
    v = np.full(n_paths, v0, dtype=np.float64)
    S_paths = np.empty((n_paths, n_steps + 1), dtype=np.float64)
    S_paths[:, 0] = S0

    for t in range(1, n_steps + 1):
        z1 = rng.standard_normal(n_paths)
        z2 = rng.standard_normal(n_paths)
        dW_S = z1 * sqrt_dt
        dW_v = (rho * z1 + math.sqrt(1 - rho**2) * z2) * sqrt_dt

        v_pos = np.maximum(v, 0.0)
        v = v + kappa * (theta - v_pos) * dt + sigma * np.sqrt(v_pos) * dW_v
        v = np.maximum(v, 0.0)

        S = S * np.exp((r_d - r_f - 0.5 * v_pos) * dt + np.sqrt(v_pos) * dW_S)
        S_paths[:, t] = S

    return S_paths


def mc_price_asian_heston(
    S0: float,
    K: float,
    T: float,
    r_d: float,
    r_f: float,
    v0: float,
    kappa: float,
    theta: float,
    sigma: float,
    rho: float,
    n_paths: int = 200_000,
    n_steps: int = N_STEPS,
    is_call: bool = True,
    return_paths: bool = False,
) -> Tuple[float, float, Optional[np.ndarray]]:
    """
    Prix et erreur standard pour option asiatique arithmétique via MC sous Heston.
    Si return_paths=True, renvoie aussi le vecteur des payoffs actualisés.
    """
    S_paths = simulate_heston_paths(
        S0, v0, kappa, theta, sigma, rho, r_d, r_f, T,
        n_paths=n_paths, n_steps=n_steps
    )
    A = S_paths.mean(axis=1)
    if is_call:
        payoffs = np.maximum(A - K, 0.0)
    else:
        payoffs = np.maximum(K - A, 0.0)
    disc = math.exp(-r_d * T)
    discounted = disc * payoffs
    price = discounted.mean()
    stderr = discounted.std(ddof=1) / math.sqrt(n_paths)
    return (price, stderr, discounted if return_paths else None)


def _get_spot() -> float:
    df = yf.download("EURUSD=X", period="60d", progress=False)
    px = df.get("Adj Close", df["Close"])
    return float(px.iloc[-1])


def main() -> None:
    print("Heston FX Pricer — Option asiatique arithmétique EUR/USD")

    # Paramètres (fixés pour l'exemple)
    opt_type = "call"
    K = 1.20
    T = 1
    n_paths = 200_000
    volume = 1_000_000

    # Market data & paramètres calibrés Heston
    S0 = _get_spot()
    r_d, r_f = 0.04119, 0.01848
    params = dict(
        kappa=5.0,
        theta=0.007906,
        sigma=0.281170,
        rho=-0.325057,
        v0=0.010390,
    )

    # Pricing MC asiatique Heston
    price_mc, se_mc, discounted = mc_price_asian_heston(
        S0, K, T, r_d, r_f,
        **params,
        n_paths=n_paths,
        is_call=(opt_type == "call"),
        return_paths=True
    )
    ci_low, ci_high = price_mc - 1.96 * se_mc, price_mc + 1.96 * se_mc

    # Graphiques
    # 1) Trajectoires échantillons
    sample_paths = simulate_heston_paths(
        S0, params['v0'], params['kappa'], params['theta'],
        params['sigma'], params['rho'], r_d, r_f, T,
        n_paths=50, n_steps=N_STEPS
    )
    dates = pd.date_range(
        datetime.today(),
        datetime.today() + pd.Timedelta(days=T * 365),
        periods=N_STEPS + 1
    )
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for i, path in enumerate(sample_paths):
        ax.plot(dates, path, alpha=0.9, linewidth=0.7, color=colors[i % len(colors)])
    ax.set_title("Trajectoires sous Heston — Option Asiatique")
    ax.set_xlabel("Date")
    ax.set_ylabel("Spot (USD/EUR)")
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d/%m/%Y'))
    fig.autofmt_xdate(rotation=30, ha='right')
    plt.show()

    # 2) Convergence MC
    running_mean = np.cumsum(discounted) / np.arange(1, len(discounted) + 1)
    fig2, ax2 = plt.subplots(figsize=(12, 6))
    ax2.plot(np.arange(1, len(discounted) + 1), running_mean, label='Moyenne MC')
    ax2.set_title("Convergence de l'estimation MC (Heston Asiatique)")
    ax2.set_xlabel("Nombre de simulations")
    ax2.set_ylabel("Prix unitaire")
    ax2.grid(True, linestyle='--', alpha=0.3)
    ax2.legend()
    plt.show()

    # Résultats
    print("\nRésultats MC asiatique Heston — EUR/USD")
    print(f"Prix unitaire : {price_mc:.6f}")
    print(f"IC 95%        : [{ci_low:.6f}, {ci_high:.6f}]")
    print(f"Valeur notionnelle : {price_mc * volume:,.2f} €")


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
