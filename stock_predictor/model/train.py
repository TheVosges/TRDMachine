"""
Handles model training with early stopping, learning rate reduction, and model checkpointing.
"""
import os
import logging
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from utils import config
from model.build_model import create_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

def train_model(X_train, y_train, epochs=None, batch_size=None, validation_split=None):
    """
    Trains the BiGRU+LSTM model on stationary return features and saves the trained model.

    Args:
        X_train (np.ndarray): 3D array (samples, look_back, num_features).
        y_train (np.ndarray): 1D array of target returns.
        epochs (int, optional): Epoch count. Defaults to config.EPOCHS.
        batch_size (int, optional): Batch size. Defaults to config.BATCH_SIZE.
        validation_split (float, optional): Validation ratio. Defaults to config.VALIDATION_SPLIT.

    Returns:
        tuple: (model, history)
    """
    epochs = epochs or config.EPOCHS
    batch_size = batch_size or config.BATCH_SIZE
    val_split = validation_split or config.VALIDATION_SPLIT
    
    input_shape = (X_train.shape[1], X_train.shape[2])
    logging.info(f"Initializing BiGRU+LSTM model with input shape {input_shape}...")
    model = create_model(input_shape=input_shape, learning_rate=config.LEARNING_RATE)
    
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    model_save_path = os.path.join(config.MODEL_DIR, config.MODEL_NAME)
    
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=12,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-5,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=model_save_path,
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        )
    ]
    
    logging.info(f"Starting model training for {epochs} epochs (Batch Size: {batch_size})...")
    history = model.fit(
        X_train,
        y_train,
        batch_size=batch_size,
        epochs=epochs,
        validation_split=val_split,
        callbacks=callbacks,
        shuffle=False,  # Keep chronological order intact
        verbose=1
    )
    
    # Save final model as well
    model.save(model_save_path)
    logging.info(f"Trained model saved successfully to {model_save_path}")
    
    return model, history