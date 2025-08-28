"""Heston FX Pricer — EUR/USD (MC vs CF)"""

from __future__ import annotations

import datetime as _dt
import math
import sys
from typing import Tuple
import yfinance as yf
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime 


# Characteristic function



def _heston_cf(
    u,
    S0,
    v0,
    kappa,
    theta,
    sigma,
    rho,
    r_d,
    r_f,
    T,
):
    """
    ϕ(u) = E[e^{iu ln S_T}] under Heston dynamics.
    """
    u = np.asarray(u, dtype=np.complex128)
    x, a, b = math.log(S0), kappa * theta, kappa
    iu = 1j * u
    d = np.sqrt((rho * sigma * iu - b) ** 2 + sigma**2 * (iu + u**2))
    g = (b - rho * sigma * iu - d) / (b - rho * sigma * iu + d)

    C = (r_d - r_f) * iu * T + (a / sigma**2) * (
        (b - rho * sigma * iu - d) * T - 2.0 * np.log((1 - g * np.exp(-d * T)) / (1 - g))
    )
    D = (b - rho * sigma * iu - d) / sigma**2 * (
        (1 - np.exp(-d * T)) / (1 - g * np.exp(-d * T))
    )

    return np.exp(C + D * v0 + iu * x)



# Closed-form (semi-analytical) price



def european_option_price_cf(
    S0,
    K,
    T,
    r_d,
    r_f,
    v0,
    kappa,
    theta,
    sigma,
    rho,
    *,
    is_call: bool = True,
    integ_lim: float = 100.0,
    n: int = 20_000,
) -> float:
    """Heston 1993 semi-analytical valuation (numerical integration)."""
    lnK = math.log(K)
    u = np.linspace(1e-5, integ_lim, n)

    phi = _heston_cf(u, S0, v0, kappa, theta, sigma, rho, r_d, r_f, T)
    phi_shift = _heston_cf(u - 1j, S0, v0, kappa, theta, sigma, rho, r_d, r_f, T)
    phi_mi = _heston_cf(-1j, S0, v0, kappa, theta, sigma, rho, r_d, r_f, T)

    P1 = 0.5 + (1 / math.pi) * np.trapz(
        np.real(np.exp(-1j * u * lnK) * phi_shift / (1j * u * phi_mi)), u
    )
    P2 = 0.5 + (1 / math.pi) * np.trapz(
        np.real(np.exp(-1j * u * lnK) * phi / (1j * u)), u
    )

    call = S0 * math.exp(-r_f * T) * P1 - K * math.exp(-r_d * T) * P2
    if is_call:
        return float(call.real)
    # put via parity
    return float((call - S0 * math.exp(-r_f * T) + K * math.exp(-r_d * T)).real)



# Monte-Carlo engine



def simulate_heston_paths(
    S0,
    v0,
    kappa,
    theta,
    sigma,
    rho,
    r_d,
    r_f,
    T,
    *,
    n_paths: int = 200_000,
    n_steps: int = 252,
):
    """Full-truncation Euler discretisation."""
    dt, sqrt_dt = T / n_steps, math.sqrt(T / n_steps)
    S = np.full(n_paths, S0)
    v = np.full(n_paths, v0)

    for _ in range(n_steps):
        z1, z2 = np.random.normal(size=n_paths), np.random.normal(size=n_paths)
        dW_S = z1 * sqrt_dt
        dW_v = (rho * z1 + math.sqrt(1 - rho**2) * z2) * sqrt_dt
        

        v_pos = np.maximum(v, 0.0)
        v += kappa * (theta - v_pos) * dt + sigma * np.sqrt(v_pos) * dW_v
        v = np.maximum(v, 0.0)

        S *= np.exp((r_d - r_f - 0.5 * v_pos) * dt + np.sqrt(v_pos) * dW_S)

    return S


def european_option_price_mc(
    S0,
    K,
    T,
    r_d,
    r_f,
    v0,
    kappa,
    theta,
    sigma,
    rho,
    *,
    n_paths: int = 200_000,
    is_call: bool = True,
):
    """Monte-Carlo value and standard error."""
    S_T = simulate_heston_paths(
        S0, v0, kappa, theta, sigma, rho, r_d, r_f, T, n_paths=n_paths
    )
    payoff = np.maximum(S_T - K, 0.0) if is_call else np.maximum(K - S_T, 0.0)
    df = math.exp(-r_d * T)
    price = df * payoff.mean()
    se = df * payoff.std(ddof=1) / math.sqrt(n_paths)
    return price, se



# Helper utilities



def _get_spot() -> float:
    """Try Yahoo Finance; prompt if offline."""
    df = yf.download("EURUSD=X", period="60d", progress=False)
    px = df["Adj Close"] if "Adj Close" in df else df["Close"]
    S0 = float(px.iloc[-1])
    return S0



def _historical_vol() -> float:
    """50-day realised vol; default 10 % if fetch fails."""
    try:

        df = yf.download("EURUSD=X", period="80d", progress=False)
        return float(df["Adj Close"].pct_change().dropna()[-50:].std() * math.sqrt(252))
    except Exception:
        return 0.10


def _f(msg, cast=float):
    while True:
        try:
            return cast(input(msg))
        except ValueError:
            print("Entrée invalide — recommencez.")



# Command-line interface


def main() -> None:
    print("Heston FX Pricer — EUR/USD")

    # --- Inputs utilisateur ---
    opt_type = input("Type ('call' ou 'put') : ").strip().lower()
    K        = float(input("Strike (ex. 1.10)  : "))
    T        = float(input("Maturité (années)  : "))
    n_sim    = int(input("Nb de simulations MC (ex. 200000) : "))
    volume   = float(input("Notional en euro : "))

    # Market data & calibrated parameters
    S0 = _get_spot()
    r_d, r_f = 0.04119, 0.01848
    params = dict(
        kappa=5.000000,
        theta=0.007906,
        sigma=0.281170,
        rho=-0.325057,
        v0=0.010390
    )

    sigma = params["sigma"]  # Pour affichage clair

    # --- Affichage des paramètres ---
    print(f"\n--- Paramètres ---")
    print(f"Type d'option      : {opt_type}")
    print(f"Strike             : {K:.4f}")
    print(f"Maturité (T)       : {T:.4f} ans")
    print(f"Volatilité σ       : {sigma:.4f}")
    print(f"Spot EUR/USD       : {S0:.4f}")
    print(f"Volume nominal     : {volume:,.1f} €")
    print(f"Nb de simulations  : {n_sim}")

    # --- Simulation MC avec stockage des payoffs pour convergence ---
    dt = T / 252
    S = np.full(n_sim, S0)
    v = np.full(n_sim, params["v0"])
    discounted_payoffs = []

    for _ in range(252):
        z1, z2 = np.random.normal(size=n_sim), np.random.normal(size=n_sim)
        dW_S = z1 * np.sqrt(dt)
        dW_v = (params["rho"] * z1 + np.sqrt(1 - params["rho"]**2) * z2) * np.sqrt(dt)

        v_pos = np.maximum(v, 0.0)
        v += params["kappa"] * (params["theta"] - v_pos) * dt + params["sigma"] * np.sqrt(v_pos) * dW_v
        v = np.maximum(v, 0.0)

        S *= np.exp((r_d - r_f - 0.5 * v_pos) * dt + np.sqrt(v_pos) * dW_S)

    payoff = np.maximum(S - K, 0.0) if opt_type == "call" else np.maximum(K - S, 0.0)
    discounted = np.exp(-r_d * T) * payoff
    mc_price = discounted.mean()
    mc_se = discounted.std(ddof=1) / np.sqrt(n_sim)
    ci_low, ci_high = mc_price - 1.96 * mc_se, mc_price + 1.96 * mc_se

    # --- Prix fermé CF ---
    cf_price = european_option_price_cf(S0, K, T, r_d, r_f, **params, is_call=(opt_type == "call"))

    # --- Convergence MC ---
    plt.style.use('dark_background')
    running_mean = np.cumsum(discounted) / np.arange(1, n_sim + 1)
    fig2, ax2 = plt.subplots(figsize=(12, 6))
    ax2.plot(np.arange(1, n_sim + 1), running_mean, label='Moyenne MC', color='cyan')
    ax2.axhline(cf_price, color='magenta', linestyle='--', label='CF Heston')
    ax2.set_title("Convergence de l'estimation Monte-Carlo")
    ax2.set_xlabel("Nombre de simulations")
    ax2.set_ylabel("Prix unitaire")
    ax2.grid(True, linestyle='--', alpha=0.3)
    ax2.legend()
    plt.show()

    # --- Chemins simulés Spot ---
    m_paths = 50
    S_paths = np.full(m_paths, S0)
    v_paths = np.full(m_paths, params["v0"])
    spot_paths = [S_paths.copy()]
    vol_paths  = [np.sqrt(v_paths.copy())]

    for _ in range(100):
        z1, z2 = np.random.normal(size=m_paths), np.random.normal(size=m_paths)
        dW_S = z1 * np.sqrt(T / 100)
        dW_v = (params["rho"] * z1 + np.sqrt(1 - params["rho"]**2) * z2) * np.sqrt(T / 100)

        v_pos = np.maximum(v_paths, 0.0)
        v_paths += params["kappa"] * (params["theta"] - v_pos) * (T / 100) + params["sigma"] * np.sqrt(v_pos) * dW_v
        v_paths = np.maximum(v_paths, 0.0)

        S_paths *= np.exp((r_d - r_f - 0.5 * v_pos) * (T / 100) + np.sqrt(v_pos) * dW_S)

        spot_paths.append(S_paths.copy())
        vol_paths.append(np.sqrt(v_paths.copy()))

    spot_paths = np.array(spot_paths).T
    vol_paths  = np.array(vol_paths).T
    dates = pd.date_range(datetime.today(), periods=101, freq=f"{int(T*365/100)}D")
    couleurs = plt.cm.tab10(np.linspace(0, 1, 10))

    fig1, ax1 = plt.subplots(figsize=(12, 6))
    for i, chemin in enumerate(spot_paths):
        ax1.plot(dates, chemin, alpha=0.9, linewidth=0.7, color=couleurs[i % len(couleurs)])
    ax1.set_title("Chemins simulés EUR/USD (50 trajectoires)", fontsize=14)
    ax1.set_xlabel("Date", fontsize=12)
    ax1.set_ylabel("Taux de change (USD pour 1 EUR)", fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.3)
    plt.show()

    fig3, ax3 = plt.subplots(figsize=(12, 6))
    for i, chemin_vol in enumerate(vol_paths):
        ax3.plot(dates, chemin_vol, alpha=0.9, linewidth=0.7, color=couleurs[i % len(couleurs)])
    ax3.set_title("Chemins simulés de la volatilité instantanée", fontsize=14)
    ax3.set_xlabel("Date", fontsize=12)
    ax3.set_ylabel("Volatilité instantanée", fontsize=12)
    ax3.grid(True, linestyle='--', alpha=0.3)
    plt.show()

    # --- Résultats ---
    print(f"\n--- Résultats unitaires ---")
    print(f"Monte-Carlo       : {mc_price:.6f}")
    print(f"IC 95%            : [{ci_low:.6f}, {ci_high:.6f}]")
    print(f"Heston CF         : {cf_price:.6f}")

    print(f"\n--- Résultats notionnels ---")
    total_mc = mc_price * volume
    total_ci_low = ci_low * volume
    total_ci_high = ci_high * volume
    total_cf = cf_price * volume
    print(f"MC total          : {total_mc:,.2f} EUR")
    print(f"IC 95% total      : [{total_ci_low:,.2f}, {total_ci_high:,.2f}]")
    print(f"CF total          : {total_cf:,.2f} EUR")

    print(f"\nErreur relative MC vs CF : {abs(cf_price - mc_price) / cf_price * 100:.6f} %")



if __name__ == "__main__":
    main()
