"""
Defines the deep learning architecture for time series return prediction.
Supports customizable layer units and regularization for hyperparameter tuning.
"""
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Bidirectional, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import Huber

def create_model(
    input_shape,
    gru_units=64,
    lstm_units=48,
    dropout_rate=0.25,
    dense_units=64,
    learning_rate=0.001
):
    """
    Creates a Hybrid Bidirectional GRU + LSTM network for return regression.

    Args:
        input_shape (tuple): (look_back, num_features)
        gru_units (int): Number of units in BiGRU layer.
        lstm_units (int): Number of units in BiLSTM layer.
        dropout_rate (float): Dropout probability for regularization.
        dense_units (int): Units in top dense layer.
        learning_rate (float): Learning rate for Adam optimizer.

    Returns:
        tf.keras.Model: Compiled Keras model.
    """
    model = Sequential([
        Bidirectional(GRU(units=gru_units, return_sequences=True), input_shape=input_shape),
        Dropout(dropout_rate),
        BatchNormalization(),
        
        Bidirectional(LSTM(units=lstm_units, return_sequences=False)),
        Dropout(dropout_rate),
        BatchNormalization(),
        
        Dense(units=dense_units, activation='relu'),
        Dropout(max(0.1, dropout_rate * 0.6)),
        Dense(units=max(16, dense_units // 2), activation='relu'),
        Dense(units=1, activation='linear')
    ])
    
    optimizer = Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss=Huber(delta=1.0), metrics=['mae', 'mse'])
    return model
