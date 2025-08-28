import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.stats import norm
from datetime import datetime, timedelta
import pandas as pd
import matplotlib.dates as mdates

def mc_paths_fx(S0, mu, sigma, T, N, M, seed=None):
    if seed is not None:
        np.random.seed(seed)
    dt = T / N # pas de temps
    drift = 1.0 + mu * dt
    volfac = sigma * np.sqrt(dt)
    dz = np.random.standard_normal((M, N)) # matrice de choc aléatoire
    S = np.empty((M, N+1), float)
    S[:, 0] = S0
    # simulation des chemins
    for i in range(N):
        S[:, i+1] = S[:, i] * (drift + volfac * dz[:, i])
    return S

def price_eurusd_call_mc(S0, K, T, r_d, r_f, sigma, N, M, seed=None):
    mu = r_d - r_f # drift
    # Simulation des chemins
    S = mc_paths_fx(S0, mu, sigma, T, N, M, seed)
    payoff = np.maximum(S[:, -1] - K, 0.0)
    # Calcul du prix et de l'erreur standard
    disc = np.exp(-r_d * T)
    price = disc * payoff.mean()
    stderr = disc * payoff.std(ddof=1) / np.sqrt(M)
    return float(price), float(stderr)

def garman_kohlhagen_call(S0, K, T, r_d, r_f, sigma):
    d1 = (np.log(S0/K) + (r_d - r_f + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    return float(S0*np.exp(-r_f*T)*norm.cdf(d1) - K*np.exp(-r_d*T)*norm.cdf(d2))


def main():
    ticker = "EURUSD=X"
    r_d, r_f = 0.0215, 0.0450

    # Inputs utilisateur
    opt     = input("Type ('call' ou 'put'): ").strip().lower()
    K       = float(input("Strike (ex. 1.10): "))
    T       = float(input("Maturité (années, ex. 0.25): "))
    N_sims  = int(input("Nb de simulations MC pour le prix (ex. 20000): "))
    vol_in  = input("Vol annualisée (decimal) ou vide → hist.50j: ").strip()
    volume  = float(input("Volume en euro: "))

    # Récup S0 + vol historique
    df = yf.download(ticker, period="60d", progress=False)
    series = df["Adj Close"] if "Adj Close" in df else df["Close"]
    rets = np.log(series[-50:] / series[-50:].shift(1)).dropna()
    hist_vol = rets.std() * np.sqrt(252)
    sigma = float(vol_in) if vol_in else float(hist_vol)

    S0 = float(series.iloc[-1])

    # 1) Simulation MC globale
    Z = np.random.default_rng(42).standard_normal(N_sims)
    ST = S0 * np.exp((r_d - r_f - 0.5*sigma**2)*T + sigma*np.sqrt(T)*Z)

    if opt == 'call':
        payoffs = np.maximum(ST - K, 0.0)
    else:
        payoffs = np.maximum(K - ST, 0.0)
    disc = np.exp(-r_d * T)
    discounted = disc * payoffs

    price_mc = discounted.mean()
    stderr   = discounted.std(ddof=1) / np.sqrt(N_sims)
    ci_low, ci_high = price_mc - 1.96*stderr, price_mc + 1.96*stderr

    # Total en volume
    total_mc     = price_mc * volume
    total_ci_low = ci_low   * volume
    total_ci_high= ci_high  * volume

    # Convergence réelle
    running_mean = np.cumsum(discounted) / np.arange(1, N_sims+1)

    # Simulation 50 chemins pour affichage
    M_paths = 50
    N_steps = 100
    paths = mc_paths_fx(S0, r_d-r_f, sigma, T, N=N_steps, M=M_paths, seed=1)

    # Prix théorique unitaire et total
    price_th = garman_kohlhagen_call(S0, K, T, r_d, r_f, sigma)
    if opt=='put':
        price_th = price_th - S0*np.exp(-r_f*T) + K*np.exp(-r_d*T)
    total_th = price_th * volume



def main():
    ticker = "EURUSD=X"
    r_d, r_f = 0.0215, 0.0450

    # Inputs utilisateur
    opt     = input("Type ('call' ou 'put'): ").strip().lower()
    K       = float(input("Strike (ex. 1.10): "))
    T       = float(input("Maturité (années, ex. 0.25): "))
    N_sims  = int(input("Nb de simulations MC pour le prix (ex. 20000): "))
    vol_in  = input("Vol annualisée (decimal) ou vide → hist.50j: ").strip()
    volume  = float(input("Volume en euro: "))

    # Récup S0 + vol historique
    df = yf.download(ticker, period="60d", progress=False)
    series = df["Adj Close"] if "Adj Close" in df else df["Close"]
    rets = np.log(series[-50:] / series[-50:].shift(1)).dropna()
    hist_vol = rets.std() * np.sqrt(252)
    sigma = float(vol_in) if vol_in else float(hist_vol)

    S0 = float(series.iloc[-1])

    # 1) Simulation MC globale
    Z = np.random.default_rng(42).standard_normal(N_sims)
    ST = S0 * np.exp((r_d - r_f - 0.5*sigma**2)*T + sigma*np.sqrt(T)*Z)

    if opt == 'call':
        payoffs = np.maximum(ST - K, 0.0)
    else:
        payoffs = np.maximum(K - ST, 0.0)
    disc = np.exp(-r_d * T)
    discounted = disc * payoffs

    price_mc = discounted.mean()
    stderr   = discounted.std(ddof=1) / np.sqrt(N_sims)
    ci_low, ci_high = price_mc - 1.96*stderr, price_mc + 1.96*stderr

    # Total en volume
    total_mc     = price_mc * volume
    total_ci_low = ci_low   * volume
    total_ci_high= ci_high  * volume

    # Convergence réelle
    running_mean = np.cumsum(discounted) / np.arange(1, N_sims+1)

    # 2) Simuler 50 chemins pour affichage
    M_paths = 50
    N_steps = 100
    paths = mc_paths_fx(S0, r_d-r_f, sigma, T, N=N_steps, M=M_paths, seed=1)

    # Prix théorique unitaire et total
    price_th = garman_kohlhagen_call(S0, K, T, r_d, r_f, sigma)
    if opt=='put':
        price_th = price_th - S0*np.exp(-r_f*T) + K*np.exp(-r_d*T)
    total_th = price_th * volume

    # Axe date 
    start = datetime(2025, 7, 8)
    end   = start + timedelta(days=365)
    dates = pd.date_range(start, end, periods=N_steps+1)

    plt.style.use('dark_background')
    fig1, ax1 = plt.subplots(figsize=(12,6))

    
    colors = plt.cm.tab20(np.linspace(0,1,M_paths))
    for i in range(M_paths):
        ax1.plot(dates, paths[i], color=colors[i], alpha=0.8)

    ax1.set_title(f"{M_paths} chemins simulés du spot EUR/USD", fontsize=14, pad=12)
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Prix spot")
    ax1.grid(True, linestyle='--', alpha=0.3)

    # Formatter en jj/mm/aaaa
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=2))  # tick tous les 2 mois
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%d/%m/%Y'))
    fig1.autofmt_xdate(rotation=30, ha='right')

    # Marges élargies
    ax1.set_xlim(start, end)
    ymin, ymax = paths.min(), paths.max()
    dy = (ymax - ymin) * 0.05
    ax1.set_ylim(ymin - dy, ymax + dy)

    plt.show()
    # --- Figure 2 : convergence MC ---
    fig2, ax2 = plt.subplots(figsize=(12,6))
    ax2.plot(np.arange(1, N_sims+1), running_mean,
             color='cyan', linewidth=1, label="Moyenne MC unitaire")
    ax2.axhline(price_th, color='magenta', linestyle='--', linewidth=2,
                label="Prix GK unitaire")
    ax2.set_title("Convergence de l'estimation MC", fontsize=14)
    ax2.set_xlabel("Nombre de simulations")
    ax2.set_ylabel("Prix option unitaire")
    ax2.grid(True, linestyle='--', alpha=0.3)
    ax2.set_xlim(0, N_sims*1.02)
    vmin = min(running_mean.min(), price_th)
    vmax = max(running_mean.max(), price_th)
    ax2.set_ylim(vmin*0.95, vmax*1.05)
    ax2.legend(loc='best')
    plt.show()

    # Résultats
    print(f"\n--- Résultats unitaires ---")
    print(f"Monte-Carlo       : {price_mc:.6f}")
    print(f"IC 95%            : [{ci_low:.6f}, {ci_high:.6f}]")
    print(f"GK théorique      : {price_th:.6f}")

    print(f"\n--- Résultats totaux (volume={volume:.0f}) euro ---")
    print(f"Monte-Carlo total : {total_mc:.6f}")
    print(f"IC 95% total      : [{total_ci_low:.6f}, {total_ci_high:.6f}]")
    print(f"GK théorique total: {total_th:.6f}")

if __name__=="__main__":
    main()
