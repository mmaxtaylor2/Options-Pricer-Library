# Options Pricer Library

**Skills:** Python (NumPy, SciPy, pytest) · Black-Scholes · binomial trees · Monte Carlo simulation · model validation

**Keywords:** Derivatives pricing · Black-Scholes · Monte Carlo simulation · Model validation · Quantitative analysis

I built three option pricing methods side by side so I could check them against each other: the Black-Scholes formula, a Cox-Ross-Rubinstein binomial tree, and Monte Carlo simulation.

**What I found** (1-year at-the-money call, $100 strike, 5% rate, 20% volatility)

| Method | Price |
|---|---|
| Black-Scholes (closed form) | 10.4506 |
| Binomial tree (300 steps) | 10.4439 |
| Monte Carlo (10,000 paths) | about 10.43 |

- **The tree lands within 1 cent of the formula** at 300 steps
- **Monte Carlo is within a few cents,** using antithetic variates (each random path paired with its mirror image) to reduce noise
- **The tree also prices American options,** checking for early exercise at every node, which the closed form can't do

**What's included:** Black-Scholes prices, Greeks and an implied volatility solver; a binomial tree for European and American options; Monte Carlo with antithetic variates; and 6 pytest tests that check known prices, put-call parity, implied volatility recovery, and that the tree and Monte Carlo converge to the formula.

**Run it:**
```bash
pip install -r requirements.txt
python3 -m examples.compare_models
python3 -m pytest tests
```

## Pipeline

```mermaid
flowchart LR
    S0["Inputs<br/>S, K, r, σ, T"]
    S1["Black-Scholes<br/>closed form"]
    S2["Binomial tree<br/>CRR, American"]
    S3["Monte Carlo<br/>antithetic paths"]
    S4["Compare and test"]
    S0 --> S1 --> S2 --> S3 --> S4
```
