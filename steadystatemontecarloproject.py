import yfinance as yf
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

# =============================
# MARKOV CHAIN
# =============================
def build_transition_matrix(returns):
    states = []
    for r in returns:
        if r > 0.01:
            states.append(0)  # Bull
        elif r < -0.01:
            states.append(2)  # Bear
        else:
            states.append(1)  # Neutral

    P = np.zeros((3, 3))
    for i in range(len(states) - 1):
        P[states[i], states[i + 1]] += 1

    P = P / P.sum(axis=1, keepdims=True)
    return np.nan_to_num(P)

def steady_state(P):
    eigvals, eigvecs = np.linalg.eig(P.T)
    idx = np.argmin(np.abs(eigvals - 1))
    pi = np.real(eigvecs[:, idx])
    return pi / pi.sum()

# =============================
# MONTE CARLO (PURE NUMPY)
# =============================
def monte_carlo_simulation(S0, mu, sigma, days, sims):
    S0 = float(S0)
    mu = float(mu)
    sigma = float(sigma)

    dt = 1 / 252
    prices = np.zeros((sims, days), dtype=float)
    prices[:, 0] = S0

    for t in range(1, days):
        Z = np.random.standard_normal(sims)
        prices[:, t] = prices[:, t - 1] * np.exp(
            (mu - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * Z
        )

    return prices

# =============================
# NEURAL NETWORK
# =============================
class DecisionNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(),
            nn.Linear(16, 3)
        )

    def forward(self, x):
        return self.net(x)

def train_nn():
    model = DecisionNN()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()

    X, y = [], []

    for _ in range(300):
        X.append([0.6, 0.2, 0.2, 0.10])
        y.append(0)  # BUY

    for _ in range(300):
        X.append([0.3, 0.4, 0.3, 0.00])
        y.append(1)  # HOLD

    for _ in range(300):
        X.append([0.2, 0.2, 0.6, -0.10])
        y.append(2)  # SELL

    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y)

    for _ in range(500):
        optimizer.zero_grad()
        loss = loss_fn(model(X), y)
        loss.backward()
        optimizer.step()

    return model

# =============================
# MAIN ANALYSIS
# =============================
def analyze_stock(ticker, sims):
    print(f"\n📊 ANALYZING {ticker}\n")

    data = yf.download(ticker, period="1y", progress=False)
    close = data["Close"].to_numpy().flatten()  # <-- FIXED
    returns = np.diff(close) / close[:-1]

    # -------- MARKOV --------
    P = build_transition_matrix(returns)
    pi = steady_state(P)

    print("🔹 Transition Matrix (Bull / Neutral / Bear):")
    print(P)

    print("\n🔹 Steady-State Probabilities:")
    print(f"Bullish: {pi[0]:.3f}")
    print(f"Neutral: {pi[1]:.3f}")
    print(f"Bearish: {pi[2]:.3f}")

    if pi[0] > pi[2]:
        markov_signal = "BUY"
        markov_reason = "Market spends more time in bullish regimes than bearish ones."
    elif pi[2] > pi[0]:
        markov_signal = "SELL"
        markov_reason = "Bearish regimes dominate in the long run."
    else:
        markov_signal = "HOLD"
        markov_reason = "No clear long-run regime dominance."

    # -------- MONTE CARLO --------
    mu = np.mean(returns) * 252
    sigma = np.std(returns) * np.sqrt(252)
    S0 = close[-1]

    prices = monte_carlo_simulation(S0, mu, sigma, 252, sims)
    final_prices = prices[:, -1]

    expected_return = float(np.mean(final_prices / S0 - 1))
    downside_risk = float(np.percentile(final_prices / S0 - 1, 5))

    plt.hist(final_prices, bins=30)
    plt.title(f"Monte Carlo Price Distribution for {ticker}")
    plt.xlabel("Price")
    plt.ylabel("Frequency")
    plt.show()

    if expected_return > 0.05:
        mc_signal = "BUY"
    elif expected_return < -0.05:
        mc_signal = "SELL"
    else:
        mc_signal = "HOLD"

    # -------- NEURAL NET --------
    model = train_nn()
    features = torch.tensor([[pi[0], pi[1], pi[2], expected_return]], dtype=torch.float32)
    decision = torch.argmax(model(features)).item()
    decision_map = {0: "BUY", 1: "HOLD", 2: "SELL"}

    # =============================
    # FINAL OUTPUT
    # =============================
    print("\n📈 INTERPRETATION")
    print(f"Markov Suggestion: {markov_signal}")
    print(f"Reason: {markov_reason}")

    print("\nMonte Carlo Statistics:")
    print(f"Expected Return (1Y): {expected_return:.2%}")
    print(f"5% Worst-Case Return: {downside_risk:.2%}")
    print(f"Monte Carlo Suggestion: {mc_signal}")

    print("\n🤖 FINAL COMBINED DECISION:")
    print(f"{decision_map[decision]}")

    print("\n🧠 FINAL EXPLANATION:")
    print(
        "The steady-state Markov model captures long-run regime behavior, "
        "while the Monte Carlo simulation quantifies uncertainty and risk. "
        "The neural network combines regime dominance with expected return "
        "to produce a risk-aware decision."
    )

# =============================
# RUN
# =============================
if __name__ == "__main__":
    ticker = input("Enter stock ticker: ").upper()
    sims = int(input("Enter number of Monte Carlo simulations: "))
    analyze_stock(ticker, sims)

