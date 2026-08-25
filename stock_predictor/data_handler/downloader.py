"""
Handles downloading stock data from the Alpaca API using modern alpaca-py
with fallback mechanisms and caching.
"""
import os
import logging
from datetime import datetime
import pandas as pd
from utils import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

def download_stock_data(ticker, start_date, end_date, timeframe="1Day"):
    """
    Downloads historical stock data from Alpaca for a given ticker.

    Args:
        ticker (str): The stock symbol (e.g., 'AAPL').
        start_date (str): The start date in 'YYYY-MM-DD' format.
        end_date (str): The end date in 'YYYY-MM-DD' format.
        timeframe (str): The timeframe string ('1Min', '5Min', '15Min', '1Hour', '1Day').

    Returns:
        pd.DataFrame: A pandas DataFrame with OHLCV data indexed by timestamp.
    """
    os.makedirs(config.DATA_DIR, exist_ok=True)
    sanitized_tf = timeframe.replace(" ", "")
    file_name = f"{ticker}_{sanitized_tf}_{start_date}_to_{end_date}.csv"
    file_path = os.path.join(config.DATA_DIR, file_name)

    # Return cached file if it already exists
    if os.path.exists(file_path):
        logging.info(f"Loading cached stock data from {file_path}")
        df = pd.read_csv(file_path, index_col=0, parse_dates=True)
        return df

    if not config.API_KEY or not config.SECRET_KEY:
        logging.warning("Alpaca API credentials missing. Attempting to locate any existing cached data for ticker.")
        for f in os.listdir(config.DATA_DIR):
            if f.startswith(f"{ticker}_") and f.endswith(".csv"):
                fallback_path = os.path.join(config.DATA_DIR, f)
                logging.info(f"Using fallback cache: {fallback_path}")
                return pd.read_csv(fallback_path, index_col=0, parse_dates=True)
        return None

    logging.info(f"Downloading {ticker} ({timeframe}) from {start_date} to {end_date} via Alpaca SDK...")

    # 1. Try modern alpaca-py SDK
    try:
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

        tf_map = {
            "1day": TimeFrame.Day,
            "1hour": TimeFrame.Hour,
            "1min": TimeFrame.Minute,
            "5min": TimeFrame(5, TimeFrameUnit.Minute),
            "15min": TimeFrame(15, TimeFrameUnit.Minute),
        }
        selected_tf = tf_map.get(timeframe.strip().lower(), TimeFrame.Day)
        
        client = StockHistoricalDataClient(config.API_KEY, config.SECRET_KEY)
        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        end_dt = datetime.strptime(end_date, "%Y-%m-%d")
        
        req = StockBarsRequest(
            symbol_or_symbols=ticker,
            timeframe=selected_tf,
            start=start_dt,
            end=end_dt
        )
        
        bars = client.get_stock_bars(req).df
        if ticker in bars.index.names or (isinstance(bars.index, pd.MultiIndex)):
            bars = bars.xs(ticker, level='symbol')
            
        bars = bars[['open', 'high', 'low', 'close', 'volume']]
        bars.to_csv(file_path)
        logging.info(f"Data saved to {file_path} (Shape: {bars.shape})")
        return bars

    except Exception as e_py:
        logging.warning(f"alpaca-py download encountered an issue ({e_py}). Trying legacy REST fallback...")
        
        # 2. Legacy fallback
        try:
            from alpaca_trade_api.rest import REST, TimeFrame as OldTimeFrame, TimeFrameUnit as OldTimeFrameUnit
            api = REST(config.API_KEY, config.SECRET_KEY, base_url=config.BASE_URL)
            
            tf_lower = timeframe.strip().lower()
            if tf_lower in ["1day", "day"]:
                old_tf = OldTimeFrame.Day
            elif tf_lower in ["1hour", "hour"]:
                old_tf = OldTimeFrame.Hour
            elif tf_lower in ["5min", "5m"]:
                old_tf = OldTimeFrame(5, OldTimeFrameUnit.Minute)
            else:
                old_tf = OldTimeFrame.Day
                
            bars = api.get_bars(ticker, old_tf, start_date, end_date, adjustment='raw').df
            bars = bars[['open', 'high', 'low', 'close', 'volume']]
            bars.to_csv(file_path)
            logging.info(f"Data saved to {file_path} via fallback REST.")
            return bars
            
        except Exception as e_rest:
            logging.error(f"Failed to fetch data via all Alpaca endpoints: {e_rest}")
            return None