"""
Handles inference for live next-step return and price prediction.
"""
import os
import logging
import numpy as np
from tensorflow.keras.models import load_model
from utils import config
from data_handler.preprocessor import load_preprocessor, compute_technical_indicators

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

def make_prediction(recent_df):
    """
    Generates out-of-sample prediction for the next period.

    Args:
        recent_df (pd.DataFrame): DataFrame of recent OHLCV bars (must have at least look_back + 50 bars).

    Returns:
        dict: Predicted log return, forecasted next price, and directional signal.
    """
    model_path = os.path.join(config.MODEL_DIR, config.MODEL_NAME)
    if not os.path.exists(model_path):
        logging.error(f"Model file not found at {model_path}. Train the model first.")
        return None
        
    model = load_model(model_path)
    preprocessor = load_preprocessor()
    
    feature_scaler = preprocessor['feature_scaler']
    feature_cols = preprocessor['feature_cols']
    look_back = preprocessor['look_back']
    
    # 1. Compute technical indicators on recent data
    df_features = compute_technical_indicators(recent_df)
    if len(df_features) < look_back:
        raise ValueError(f"Insufficient data. Need at least {look_back} valid bars, got {len(df_features)}.")
        
    # 2. Extract and scale the most recent sequence
    recent_sequence = df_features[feature_cols].iloc[-look_back:]
    recent_scaled = feature_scaler.transform(recent_sequence)
    
    # 3. Reshape to (1, look_back, num_features)
    input_3d = np.expand_dims(recent_scaled, axis=0)
    
    # 4. Predict next-period log return
    pred_log_return = float(model.predict(input_3d, verbose=0)[0][0])
    
    # 5. Convert forecasted log return to projected next price
    last_close = float(recent_df['close'].iloc[-1])
    predicted_price = last_close * np.exp(pred_log_return)
    percent_change = (np.exp(pred_log_return) - 1.0) * 100.0
    
    signal = "BULLISH (BUY)" if pred_log_return > config.BUY_THRESHOLD else "BEARISH / FLAT (SELL/HOLD CASH)"
    
    result = {
        'last_known_close': last_close,
        'predicted_log_return': pred_log_return,
        'predicted_pct_change': percent_change,
        'predicted_next_price': predicted_price,
        'signal': signal
    }
    
    logging.info(f"Prediction complete: Current Close=${last_close:.2f} -> Forecasted=${predicted_price:.2f} ({percent_change:+.2f}%)")
    return result