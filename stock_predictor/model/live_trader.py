"""
Live Paper Trading Engine, Multi-Stock Screener, Risk-Parity Portfolio Manager,
and Hourly Adaptive Strategy Engine.
"""
import os
import time
import logging
import threading
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

from utils import config
from data_handler import downloader, preprocessor
from model.predict import make_prediction

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

DEFAULT_UNIVERSE = ["AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "GOOGL", "META", "SPY"]


class PortfolioRiskManager:
    """
    Manages multi-stock portfolio capital allocation, risk diversification,
    volatility-adjusted sizing (Risk Parity), and exposure constraints.
    """
    @staticmethod
    def compute_allocations(
        ranked_df,
        total_equity,
        allocation_method="Risk Parity",
        max_positions=4,
        max_single_cap=0.25,
        cash_buffer=0.15
    ):
        """
        Computes the target dollar allocation for each top-ranked stock.

        Args:
            ranked_df (pd.DataFrame): Output from MultiStockScanner (sorted by expected return).
            total_equity (float): Current total account portfolio equity ($).
            allocation_method (str): 'Equal Weight', 'Risk Parity', or 'Conviction Weighted'.
            max_positions (int): Maximum simultaneous stocks to hold.
            max_single_cap (float): Maximum fraction of total equity allowed in any single stock (e.g., 0.25 = 25%).
            cash_buffer (float): Cash reserve fraction to keep uninvested (e.g., 0.15 = 15%).

        Returns:
            dict: {ticker: target_dollar_amount}
        """
        if ranked_df is None or ranked_df.empty:
            return {}

        # Filter only candidates with positive expected return
        buy_candidates = ranked_df[ranked_df['Expected Return (%)'] > 0.0].head(max_positions).copy()
        if buy_candidates.empty:
            return {}

        investable_capital = total_equity * (1.0 - cash_buffer)
        num_candidates = len(buy_candidates)

        if allocation_method == "Equal Weight":
            raw_weight_per_stock = 1.0 / num_candidates
            weights = {row['Ticker']: raw_weight_per_stock for _, row in buy_candidates.iterrows()}

        elif allocation_method == "Risk Parity":
            # Weight inversely proportional to 20-bar volatility (more stable stocks get higher weight)
            # Default volatility fallback if not present
            vols = []
            for _, row in buy_candidates.iterrows():
                # Volatility approximation from RSI or default 2% daily
                vol = row.get('Volatility', 0.02)
                vols.append(max(vol, 0.005))
            
            inv_vols = [1.0 / v for v in vols]
            total_inv_vol = sum(inv_vols)
            weights = {
                buy_candidates.iloc[i]['Ticker']: inv_vols[i] / total_inv_vol
                for i in range(num_candidates)
            }

        elif allocation_method == "Conviction Weighted":
            # Weight proportional to predicted return magnitude
            returns = buy_candidates['Expected Return (%)'].clip(lower=0.1).values
            total_ret = sum(returns)
            weights = {
                buy_candidates.iloc[i]['Ticker']: returns[i] / total_ret
                for i in range(num_candidates)
            }
        else:
            raw_weight_per_stock = 1.0 / num_candidates
            weights = {row['Ticker']: raw_weight_per_stock for _, row in buy_candidates.iterrows()}

        # Apply Max Single-Stock Exposure Cap
        allocations = {}
        for ticker, weight in weights.items():
            capped_weight = min(weight, max_single_cap)
            target_dollars = investable_capital * capped_weight
            allocations[ticker] = round(target_dollars, 2)

        return allocations


class AdaptiveStrategyEngine:
    """
    Monitors hourly price movements, logs predictions vs actual outcomes,
    evaluates rolling forecast accuracy (Hit Rate & RMSE), dynamically adapts
    risk multipliers, and optionally performs incremental fine-tuning.
    """
    def __init__(self, history_window=30):
        self.history_window = history_window
        self.prediction_log = []  # [{timestamp, ticker, predicted_return, predicted_price, current_price}]
        self.realized_log = []    # [{timestamp, ticker, predicted_return, actual_return, correct_direction, error}]
        self.rolling_hit_rate = 50.0  # %
        self.rolling_rmse = 0.015
        self.regime = "NORMAL / STABLE"
        self.risk_multiplier = 1.0   # 0.2 to 1.0 scale factor

    def log_forecast(self, ticker, current_price, pred_return, pred_price):
        """Records a forward prediction made at time t."""
        self.prediction_log.append({
            'timestamp': datetime.now(),
            'ticker': ticker,
            'current_price': current_price,
            'predicted_return': pred_return,
            'predicted_price': pred_price
        })

    def evaluate_outcomes(self, ticker, new_price):
        """
        When a new hourly bar arrives, compares with past forecast to measure real error.
        """
        # Find past forecasts for this ticker that haven't been evaluated
        recent_forecasts = [f for f in self.prediction_log if f['ticker'] == ticker]
        if not recent_forecasts:
            return

        last_f = recent_forecasts[-1]
        prior_price = last_f['current_price']
        pred_ret = last_f['predicted_return']
        
        actual_ret = ((new_price - prior_price) / prior_price) * 100.0 if prior_price > 0 else 0.0
        
        correct_direction = (pred_ret > 0 and actual_ret > 0) or (pred_ret <= 0 and actual_ret <= 0)
        error = abs(actual_ret - pred_ret)

        self.realized_log.append({
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'ticker': ticker,
            'prior_price': round(prior_price, 2),
            'actual_price': round(new_price, 2),
            'predicted_return_pct': round(pred_ret, 2),
            'actual_return_pct': round(actual_ret, 2),
            'correct_direction': bool(correct_direction),
            'error_pct': round(error, 2)
        })

        # Keep within history window
        if len(self.realized_log) > self.history_window:
            self.realized_log.pop(0)

        # Update metrics
        self._update_adaptive_metrics()

    def _update_adaptive_metrics(self):
        """Computes rolling hit rate and sets dynamic risk regime."""
        if not self.realized_log:
            return

        hits = sum(1 for item in self.realized_log if item['correct_direction'])
        self.rolling_hit_rate = (hits / len(self.realized_log)) * 100.0
        errors = [item['error_pct'] for item in self.realized_log]
        self.rolling_rmse = float(np.sqrt(np.mean(np.square(errors)))) if errors else 0.0

        # Dynamic Regime and Sizing Multiplier:
        # High accuracy (>60%) -> High Confidence Regime (100% allocation)
        # Moderate accuracy (45%-60%) -> Normal Regime (80% allocation)
        # Low accuracy (<45%) or High Error (>3% RMSE) -> Defensive Regime (40% allocation)
        if self.rolling_hit_rate >= 60.0 and self.rolling_rmse < 2.0:
            self.regime = "HIGH CONFIDENCE [GREEN]"
            self.risk_multiplier = 1.0
        elif self.rolling_hit_rate >= 45.0:
            self.regime = "MODERATE / NORMAL [YELLOW]"
            self.risk_multiplier = 0.8
        else:
            self.regime = "VOLATILE / DEFENSIVE [RED]"
            self.risk_multiplier = 0.45

        logging.info(f"Adaptive Update: Hit Rate={self.rolling_hit_rate:.1f}% | Regime={self.regime} | Risk Multiplier={self.risk_multiplier:.2f}")

    def incremental_fine_tune(self, model, X_batch, y_batch, lr=1e-4):
        """
        Carefully fine-tunes model weights on fresh hourly data using a small learning rate.
        """
        if model is None or len(X_batch) < 10:
            return model
        try:
            from tensorflow.keras.optimizers import Adam
            model.compile(optimizer=Adam(learning_rate=lr), loss='huber', metrics=['mae'])
            model.fit(X_batch, y_batch, epochs=2, batch_size=16, verbose=0, shuffle=False)
            logging.info(f"Incremental fine-tuning completed on {len(X_batch)} fresh hourly samples.")
            # Save updated weights
            model_path = os.path.join(config.MODEL_DIR, config.MODEL_NAME)
            model.save(model_path)
        except Exception as e:
            logging.error(f"Incremental fine-tuning error: {e}")
        return model


class MultiStockScanner:
    """
    Scans a universe of stocks and ranks them by model-predicted return.
    """
    def __init__(self, tickers=None, timeframe="1Day"):
        self.tickers = tickers or DEFAULT_UNIVERSE
        self.timeframe = timeframe

    def scan_universe(self, lookback_days=180):
        """
        Fetches latest data for each stock in the universe, runs inference,
        and returns a sorted ranking DataFrame.
        """
        end_dt = datetime.now()
        start_dt = end_dt - timedelta(days=lookback_days)
        start_str = start_dt.strftime("%Y-%m-%d")
        end_str = end_dt.strftime("%Y-%m-%d")

        results = []
        logging.info(f"Scanning universe of {len(self.tickers)} stocks: {self.tickers}")

        for ticker in self.tickers:
            try:
                df = downloader.download_stock_data(
                    ticker=ticker,
                    start_date=start_str,
                    end_date=end_str,
                    timeframe=self.timeframe
                )
                
                if df is None or len(df) < 30:
                    continue

                pred = make_prediction(df)
                if not pred:
                    continue

                last_price = pred['last_known_close']
                pred_price = pred['predicted_next_price']
                pred_return_pct = pred['predicted_pct_change']
                pred_log_ret = pred['predicted_log_return']

                # Compute volatility and RSI
                vol = df['close'].pct_change().rolling(20).std().iloc[-1]
                rsi = 50.0
                if len(df) >= 15:
                    delta = df['close'].diff()
                    gain = delta.clip(lower=0).rolling(14).mean().iloc[-1]
                    loss = (-delta.clip(upper=0)).rolling(14).mean().iloc[-1]
                    if loss != 0:
                        rs = gain / (loss + 1e-9)
                        rsi = 100 - (100 / (1 + rs))

                if pred_return_pct > 0.5:
                    recommendation = "STRONG BUY [BUY]"
                elif pred_return_pct > 0.0:
                    recommendation = "BUY [BUY]"
                elif pred_return_pct < -0.5:
                    recommendation = "STRONG SELL [SELL]"
                else:
                    recommendation = "HOLD / FLAT [HOLD]"

                results.append({
                    'Ticker': ticker,
                    'Current Price ($)': round(last_price, 2),
                    'Target Price ($)': round(pred_price, 2),
                    'Expected Return (%)': round(pred_return_pct, 2),
                    'Log Return': round(pred_log_ret, 4),
                    'Volatility': round(vol, 4),
                    'RSI (14)': round(rsi, 1),
                    'Recommendation': recommendation
                })

            except Exception as e:
                logging.error(f"Error scanning {ticker}: {e}")

        if not results:
            return pd.DataFrame()

        df_results = pd.DataFrame(results)
        df_results.sort_values(by='Expected Return (%)', ascending=False, inplace=True)
        df_results.reset_index(drop=True, inplace=True)
        df_results.index = df_results.index + 1
        df_results.index.name = 'Rank'
        return df_results


class AlpacaPaperTrader:
    """
    Manages live paper trading execution, diversified multi-stock portfolio allocation,
    and hourly adaptive continual learning cycles.
    """
    def __init__(self, initial_sim_cash=100000.0):
        self.initial_sim_cash = initial_sim_cash
        self.is_alpaca_live = False
        self.trading_client = None
        self._init_alpaca()

        # Local simulation state
        self.sim_cash = initial_sim_cash
        self.sim_positions = {}
        self.sim_trade_history = []
        
        # Adaptive Engine & Risk Manager
        self.adaptive_engine = AdaptiveStrategyEngine()
        self.risk_manager = PortfolioRiskManager()
        
        # Control flags
        self.is_running = False
        self._thread = None
        self._lock = threading.Lock()
        self.last_scan_time = None
        self.last_scan_results = None

        # Configurable Portfolio Settings
        self.allocation_method = "Risk Parity"  # 'Equal Weight', 'Risk Parity', 'Conviction Weighted'
        self.max_positions = 4
        self.max_single_cap = 0.25
        self.cash_buffer = 0.15
        self.enable_fine_tuning = False

    def _init_alpaca(self):
        """Initializes official Alpaca TradingClient for paper trading if keys exist."""
        if config.API_KEY and config.SECRET_KEY:
            try:
                from alpaca.trading.client import TradingClient
                self.trading_client = TradingClient(
                    config.API_KEY,
                    config.SECRET_KEY,
                    paper=True
                )
                account = self.trading_client.get_account()
                self.is_alpaca_live = True
                logging.info(f"Connected to Alpaca Paper Account #{account.account_number}. Equity: ${float(account.equity):,.2f}")
            except Exception as e:
                logging.warning(f"Could not connect to Alpaca Paper API ({e}). Using Local Paper Simulator.")
                self.is_alpaca_live = False
        else:
            logging.info("No Alpaca API keys found. Operating in Local Paper Simulator mode.")
            self.is_alpaca_live = False

    def get_account_summary(self):
        """Returns account overview metrics."""
        if self.is_alpaca_live and self.trading_client:
            try:
                acct = self.trading_client.get_account()
                equity = float(acct.equity)
                cash = float(acct.cash)
                buying_power = float(acct.buying_power)
                unrealized_pnl = float(acct.portfolio_value) - float(acct.last_equity)
                pnl_pct = (unrealized_pnl / float(acct.last_equity)) * 100 if float(acct.last_equity) > 0 else 0.0

                return {
                    'mode': 'Alpaca Live Paper API',
                    'equity': equity,
                    'cash': cash,
                    'buying_power': buying_power,
                    'unrealized_pnl': unrealized_pnl,
                    'pnl_pct': pnl_pct,
                    'currency': acct.currency
                }
            except Exception as e:
                logging.error(f"Failed to fetch Alpaca account: {e}")

        # Local simulator fallback
        total_market_val = sum(pos['shares'] * pos['current_price'] for pos in self.sim_positions.values())
        equity = self.sim_cash + total_market_val
        total_pnl = equity - self.initial_sim_cash
        pnl_pct = (total_pnl / self.initial_sim_cash) * 100

        return {
            'mode': 'Local Paper Simulator',
            'equity': equity,
            'cash': self.sim_cash,
            'buying_power': self.sim_cash,
            'unrealized_pnl': total_pnl,
            'pnl_pct': pnl_pct,
            'currency': 'USD'
        }

    def get_positions(self):
        """Returns open positions as a DataFrame."""
        if self.is_alpaca_live and self.trading_client:
            try:
                positions = self.trading_client.get_all_positions()
                pos_list = []
                for p in positions:
                    pos_list.append({
                        'Ticker': p.symbol,
                        'Shares': float(p.qty),
                        'Avg Cost ($)': round(float(p.avg_entry_price), 2),
                        'Current Price ($)': round(float(p.current_price), 2),
                        'Market Value ($)': round(float(p.market_value), 2),
                        'Unrealized PnL ($)': round(float(p.unrealized_pl), 2),
                        'PnL (%)': round(float(p.unrealized_plpc) * 100, 2)
                    })
                return pd.DataFrame(pos_list) if pos_list else pd.DataFrame()
            except Exception as e:
                logging.error(f"Error fetching Alpaca positions: {e}")

        # Local simulator positions
        pos_list = []
        for sym, data in self.sim_positions.items():
            if data['shares'] > 0:
                mkt_val = data['shares'] * data['current_price']
                cost_val = data['shares'] * data['avg_cost']
                pnl = mkt_val - cost_val
                pnl_pct = (pnl / cost_val) * 100 if cost_val > 0 else 0.0
                pos_list.append({
                    'Ticker': sym,
                    'Shares': round(data['shares'], 4),
                    'Avg Cost ($)': round(data['avg_cost'], 2),
                    'Current Price ($)': round(data['current_price'], 2),
                    'Market Value ($)': round(mkt_val, 2),
                    'Unrealized PnL ($)': round(pnl, 2),
                    'PnL (%)': round(pnl_pct, 2)
                })
        return pd.DataFrame(pos_list) if pos_list else pd.DataFrame()

    def execute_paper_order(self, ticker, action, current_price, dollar_amount=None, shares=None):
        """Executes a paper BUY or SELL order."""
        action = action.upper()
        if self.is_alpaca_live and self.trading_client:
            try:
                from alpaca.trading.requests import MarketOrderRequest
                from alpaca.trading.enums import OrderSide, TimeInForce

                side = OrderSide.BUY if action == 'BUY' else OrderSide.SELL
                if dollar_amount and not shares:
                    req = MarketOrderRequest(symbol=ticker, notional=round(dollar_amount, 2), side=side, time_in_force=TimeInForce.DAY)
                else:
                    qty = shares or (dollar_amount / current_price if dollar_amount else 1)
                    req = MarketOrderRequest(symbol=ticker, qty=round(qty, 2), side=side, time_in_force=TimeInForce.DAY)

                order = self.trading_client.submit_order(req)
                logging.info(f"Alpaca Paper Order: {action} {ticker} (ID: {order.id})")
                return {'status': 'submitted', 'order_id': str(order.id), 'ticker': ticker, 'action': action}
            except Exception as e:
                logging.error(f"Alpaca Order error: {e}")

        # Local simulation execution
        with self._lock:
            if action == 'BUY':
                allocated_cash = dollar_amount or (shares * current_price if shares else 1000.0)
                if self.sim_cash < allocated_cash:
                    allocated_cash = self.sim_cash
                
                if allocated_cash <= 0:
                    return {'status': 'rejected', 'reason': 'insufficient_cash'}

                qty_bought = allocated_cash / current_price
                self.sim_cash -= allocated_cash

                if ticker in self.sim_positions:
                    old_shares = self.sim_positions[ticker]['shares']
                    old_cost = self.sim_positions[ticker]['avg_cost']
                    new_shares = old_shares + qty_bought
                    new_avg = ((old_shares * old_cost) + (qty_bought * current_price)) / new_shares
                    self.sim_positions[ticker] = {'shares': new_shares, 'avg_cost': new_avg, 'current_price': current_price}
                else:
                    self.sim_positions[ticker] = {'shares': qty_bought, 'avg_cost': current_price, 'current_price': current_price}

                log_entry = {
                    'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    'ticker': ticker,
                    'action': 'BUY',
                    'shares': round(qty_bought, 4),
                    'price': round(current_price, 2),
                    'total_value': round(allocated_cash, 2)
                }
                self.sim_trade_history.append(log_entry)
                return {'status': 'executed', 'details': log_entry}

            elif action == 'SELL':
                if ticker not in self.sim_positions or self.sim_positions[ticker]['shares'] <= 0:
                    return {'status': 'rejected', 'reason': 'no_position'}

                qty_to_sell = shares or self.sim_positions[ticker]['shares']
                qty_to_sell = min(qty_to_sell, self.sim_positions[ticker]['shares'])
                proceeds = qty_to_sell * current_price
                self.sim_cash += proceeds

                remaining_shares = self.sim_positions[ticker]['shares'] - qty_to_sell
                if remaining_shares > 0:
                    self.sim_positions[ticker]['shares'] = remaining_shares
                    self.sim_positions[ticker]['current_price'] = current_price
                else:
                    del self.sim_positions[ticker]

                log_entry = {
                    'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    'ticker': ticker,
                    'action': 'SELL',
                    'shares': round(qty_to_sell, 4),
                    'price': round(current_price, 2),
                    'total_value': round(proceeds, 2)
                }
                self.sim_trade_history.append(log_entry)
                return {'status': 'executed', 'details': log_entry}

    def run_trading_cycle(self, universe=None):
        """
        Executes one diversified, adaptive trading and rebalancing cycle.
        """
        scanner = MultiStockScanner(tickers=universe)
        df_ranked = scanner.scan_universe()
        self.last_scan_results = df_ranked
        self.last_scan_time = datetime.now()

        if df_ranked.empty:
            logging.warning("Cycle: No scan results available.")
            return df_ranked

        # 1. Update prices & evaluate past predictions for the Adaptive Engine
        for _, row in df_ranked.iterrows():
            sym = row['Ticker']
            p = row['Current Price ($)']
            pred_ret = row['Expected Return (%)']
            pred_p = row['Target Price ($)']

            if sym in self.sim_positions:
                self.sim_positions[sym]['current_price'] = p

            # Evaluate past forecast accuracy on newly arrived candle
            self.adaptive_engine.evaluate_outcomes(sym, p)
            # Log current forecast for the upcoming period
            self.adaptive_engine.log_forecast(sym, p, pred_ret, pred_p)

        # 2. Exit / Liquidate any holdings with negative expected return
        current_pos_df = self.get_positions()
        if not current_pos_df.empty:
            for _, pos_row in current_pos_df.iterrows():
                sym = pos_row['Ticker']
                matching_scan = df_ranked[df_ranked['Ticker'] == sym]
                if not matching_scan.empty:
                    exp_ret = matching_scan['Expected Return (%)'].iloc[0]
                    if exp_ret <= 0.0:
                        logging.info(f"Adaptive Rebalance: Liquidating {sym} (Expected Return: {exp_ret:+.2f}%)")
                        self.execute_paper_order(sym, 'SELL', matching_scan['Current Price ($)'].iloc[0])

        # 3. Compute Risk-Diversified Target Allocations
        acct = self.get_account_summary()
        total_equity = acct['equity']
        
        # Apply Adaptive Risk Multiplier to the investable equity
        adjusted_equity = total_equity * self.adaptive_engine.risk_multiplier

        target_allocations = self.risk_manager.compute_allocations(
            ranked_df=df_ranked,
            total_equity=adjusted_equity,
            allocation_method=self.allocation_method,
            max_positions=self.max_positions,
            max_single_cap=self.max_single_cap,
            cash_buffer=self.cash_buffer
        )

        logging.info(f"Target Portfolio Allocations ({self.allocation_method}): {target_allocations}")

        # 4. Execute entries / rebalancing into top diversified candidates
        for ticker, target_dollars in target_allocations.items():
            matching_row = df_ranked[df_ranked['Ticker'] == ticker]
            if matching_row.empty:
                continue

            current_p = matching_row['Current Price ($)'].iloc[0]
            
            # Check current position value
            current_held_val = 0.0
            if ticker in self.sim_positions:
                current_held_val = self.sim_positions[ticker]['shares'] * current_p

            dollar_diff = target_dollars - current_held_val
            
            # Rebalance if deviation is significant (> $250)
            if dollar_diff > 250.0:
                logging.info(f"Diversification Entry: Allocating ${dollar_diff:,.2f} to {ticker}")
                self.execute_paper_order(ticker, 'BUY', current_p, dollar_amount=dollar_diff)

        return df_ranked

    def start_background_loop(self, interval_seconds=3600, universe=None):
        """Starts background loop with specified hourly/interval cadence."""
        if self.is_running:
            return

        self.is_running = True
        
        def _loop():
            logging.info(f"Live Paper Trading Loop STARTED (Cadence: {interval_seconds}s).")
            while self.is_running:
                try:
                    self.run_trading_cycle(universe=universe)
                except Exception as e:
                    logging.error(f"Error in trading loop: {e}")
                
                for _ in range(int(interval_seconds)):
                    if not self.is_running:
                        break
                    time.sleep(1)
            logging.info("Live Paper Trading Loop STOPPED.")

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop_background_loop(self):
        """Stops background loop."""
        self.is_running = False
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None


_global_trader_instance = None

def get_live_trader():
    global _global_trader_instance
    if _global_trader_instance is None:
        _global_trader_instance = AlpacaPaperTrader()
    return _global_trader_instance
