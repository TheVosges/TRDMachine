# AI Quantitative Stock Predictor & Live Trading Engine

An end-to-end quantitative deep learning system for multi-stock ranking, return forecasting, strategy backtesting, and **live paper trading** on Alpaca using a **Bidirectional GRU + LSTM** architecture.

---

## 🌟 Core Features

1. **Multi-Stock Screener (Cross-Sectional Alpha)**: Scans a universe of stocks (e.g. `AAPL`, `MSFT`, `NVDA`, `TSLA`, `AMZN`, `GOOGL`, `META`, `SPY`), runs deep learning inference, and ranks them by expected next-period return to highlight the **Best to BUY** and **Best to SELL**.
2. **Live Alpaca Paper Trading (Simulated Money)**: Connects to Alpaca's Paper Trading API (`paper-api.alpaca.markets`) to track live account equity, buying power, and execute automated rebalance orders (with a local fallback simulator).
3. **Start / Stop Live Trading Loop**: One-click background loop that continuously monitors the stock universe, exits declining positions, and rotates into top-ranked opportunities.
4. **Leak-Free Stationary Pipeline**: Models next-period **log returns** ($r_{t+1} = \ln(P_{t+1}/P_t)$) with `RobustScaler` fit strictly on chronological training sets.
5. **Realistic Backtesting Engine**: Evaluates execution at the next bar's **Open** with realistic transaction fees ($0.05\%$) and bid-ask slippage ($0.02\%$), tracking Sharpe ratio and max drawdown.
6. **Interactive Streamlit Web Dashboard**: Full UI with interactive Candlesticks, Multi-Stock Screener, Live Trading Controls, Strategy Backtest equity curves, and Out-of-Sample Predictions.

---

## 🚀 Quickstart

### 1. Run the Interactive Web Dashboard
From `stock_predictor/`:
```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

Inside the dashboard:
- Navigate to the **"🤖 Live Paper Trading & Multi-Stock Scanner"** tab.
- Click **"🚀 Scan Universe Now"** to view real-time stock rankings.
- Click **"▶️ START Live Trading"** to begin automated background paper trading, and **"⏹️ STOP Live Trading"** whenever you want to pause.

---

### 2. CLI Commands

- **Scan & Rank Multiple Stocks:**
  ```powershell
  .\venv\Scripts\python.exe main.py --mode scan --tickers AAPL,MSFT,NVDA,TSLA,AMZN,META,SPY
  ```

- **Start Live Paper Trading Loop (CLI):**
  ```powershell
  .\venv\Scripts\python.exe main.py --mode live --tickers AAPL,MSFT,NVDA,TSLA,SPY --interval 60
  ```

- **Train the Model:**
  ```powershell
  .\venv\Scripts\python.exe main.py --mode train --ticker AAPL --epochs 30 --batch-size 64
  ```

- **Backtest the Model:**
  ```powershell
  .\venv\Scripts\python.exe main.py --mode evaluate --ticker AAPL --fee 0.0005 --slippage 0.0002
  ```

- **Single Stock Next-Period Prediction:**
  ```powershell
  .\venv\Scripts\python.exe main.py --mode predict --ticker AAPL
  ```

---

## 🔑 Alpaca Paper Trading Credentials (Optional)
To link your official free Alpaca Paper Account:
1. Create a `.env` file in `stock_predictor/`:
   ```env
   ALPACA_API_KEY=PK...
   ALPACA_SECRET_KEY=...
   ALPACA_BASE_URL=https://paper-api.alpaca.markets
   ```
2. If keys are omitted, the system runs with the built-in **Local Paper Simulator** ($100,000 virtual cash).
