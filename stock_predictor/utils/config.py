import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# --- Alpaca API Configuration ---
API_KEY = os.getenv("ALPACA_API_KEY")
SECRET_KEY = os.getenv("ALPACA_SECRET_KEY")
BASE_URL = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")

# --- Data Configuration ---
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
TICKER = "AAPL"
START_DATE = "2021-01-01"
END_DATE = "2025-01-01"
TIMEFRAME = "1Day"  # Options: '1Min', '5Min', '15Min', '1Hour', '1Day'

# --- Model Hyperparameters ---
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
MODEL_NAME = "biGRU_LSTM_predictor.keras"
PREPROCESSOR_NAME = "preprocessor.joblib"
LOOK_BACK = 20
EPOCHS = 50
BATCH_SIZE = 64
VALIDATION_SPLIT = 0.2
LEARNING_RATE = 0.001

# --- Backtest & Trading Simulation Settings ---
INITIAL_INVESTMENT = 10000.0
TRANSACTION_FEE = 0.0005   # 0.05% per transaction
SLIPPAGE = 0.0002          # 0.02% slippage per transaction
BUY_THRESHOLD = 0.000      # Predicted return required to trigger BUY (e.g. > 0.0%)
