"""
Handles stationary feature engineering, train-test splitting,
scaling without data leakage, and dataset sequencing.
"""
import os
import logging
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler, RobustScaler
from utils import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

def compute_technical_indicators(df):
    """
    Computes stationary financial indicators from OHLCV data.
    Ensures all engineered features are stationary (bounded or zero-mean).
    """
    df = df.copy()
    
    # 1. Price Log Returns
    df['log_return'] = np.log(df['close'] / df['close'].shift(1))
    
    # 2. Intraday Normalized Ranges
    df['hl_ratio'] = np.log(df['high'] / df['low'].replace(0, np.nan))
    df['co_ratio'] = np.log(df['close'] / df['open'].replace(0, np.nan))
    
    # 3. Volume Relative to Moving Average
    vol_sma = df['volume'].rolling(window=20).mean()
    df['vol_ratio'] = np.log((df['volume'] + 1) / (vol_sma + 1))
    
    # 4. Price to Moving Average Ratios (Stationary trend indicator)
    sma_20 = df['close'].rolling(window=20).mean()
    sma_50 = df['close'].rolling(window=50).mean()
    df['dist_sma_20'] = (df['close'] - sma_20) / sma_20
    df['dist_sma_50'] = (df['close'] - sma_50) / sma_50
    
    # 5. Relative Strength Index (RSI-14) normalized to [0, 1]
    delta = df['close'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=14, min_periods=14).mean()
    avg_loss = loss.rolling(window=14, min_periods=14).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    df['rsi_14'] = (100 - (100 / (1 + rs))) / 100.0  # scaled to 0-1
    
    # 6. MACD Normalized by Price
    ema_12 = df['close'].ewm(span=12, adjust=False).mean()
    ema_26 = df['close'].ewm(span=26, adjust=False).mean()
    macd = ema_12 - ema_26
    signal = macd.ewm(span=9, adjust=False).mean()
    df['macd_norm'] = macd / df['close']
    df['macd_signal_norm'] = signal / df['close']
    df['macd_hist_norm'] = (macd - signal) / df['close']
    
    # 7. Rolling Historical Volatility
    df['volatility_20'] = df['log_return'].rolling(window=20).std()
    
    # 8. Target Definition: Next-Bar Log Return (t+1 return forecasted from info up to t)
    df['target_return'] = df['log_return'].shift(-1)
    
    # Clean up NaNs from rolling indicators
    df.dropna(inplace=True)
    return df

def prepare_datasets(df, test_split=0.2, look_back=20):
    """
    Preprocesses data, enforces strict chronological splitting (NO data leakage),
    fits scalers only on training data, and builds 3D sequences for LSTM/GRU.
    """
    logging.info("Engineering stationary features...")
    data_with_features = compute_technical_indicators(df)
    
    feature_cols = [
        'log_return', 'hl_ratio', 'co_ratio', 'vol_ratio',
        'dist_sma_20', 'dist_sma_50', 'rsi_14',
        'macd_norm', 'macd_signal_norm', 'macd_hist_norm',
        'volatility_20'
    ]
    
    n_samples = len(data_with_features)
    split_idx = int(n_samples * (1 - test_split))
    
    train_df = data_with_features.iloc[:split_idx]
    test_df = data_with_features.iloc[split_idx:]
    
    # Fit scaler ONLY on the training features
    feature_scaler = RobustScaler()
    train_features_scaled = feature_scaler.fit_transform(train_df[feature_cols])
    test_features_scaled = feature_scaler.transform(test_df[feature_cols])
    
    train_targets = train_df['target_return'].values
    test_targets = test_df['target_return'].values
    
    # Build 3D sequences (samples, look_back, num_features)
    X_train, y_train, train_meta = create_sequences(train_features_scaled, train_targets, train_df, look_back)
    X_test, y_test, test_meta = create_sequences(test_features_scaled, test_targets, test_df, look_back)
    
    # Save preprocessor artifact to avoid loss of state
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    preprocessor_path = os.path.join(config.MODEL_DIR, config.PREPROCESSOR_NAME)
    preprocessor_state = {
        'feature_scaler': feature_scaler,
        'feature_cols': feature_cols,
        'look_back': look_back
    }
    joblib.dump(preprocessor_state, preprocessor_path)
    logging.info(f"Preprocessor artifacts saved to {preprocessor_path}")
    
    return {
        'X_train': X_train,
        'y_train': y_train,
        'X_test': X_test,
        'y_test': y_test,
        'train_df': train_df,
        'test_df': test_df,
        'test_meta': test_meta,
        'feature_scaler': feature_scaler,
        'feature_cols': feature_cols
    }

def create_sequences(features, targets, df_meta, look_back):
    """
    Builds sequential inputs for time-series models.
    At index i, X contains features from i to i + look_back - 1.
    y contains the target at index i + look_back - 1 (the next-bar return).
    """
    X, y, meta_rows = [], [], []
    for i in range(len(features) - look_back):
        X.append(features[i : i + look_back])
        y.append(targets[i + look_back - 1])
        meta_rows.append(df_meta.iloc[i + look_back - 1])
        
    meta_df = pd.DataFrame(meta_rows) if meta_rows else pd.DataFrame()
    return np.array(X), np.array(y), meta_df

def load_preprocessor():
    """
    Loads saved preprocessor artifact from disk.
    """
    path = os.path.join(config.MODEL_DIR, config.PREPROCESSOR_NAME)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Preprocessor artifact not found at {path}. Run training first.")
    return joblib.load(path)