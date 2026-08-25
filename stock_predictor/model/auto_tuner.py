"""
Automated Hyperparameter Optimization (AutoML) for Time-Series Return Predictor.
Explores neural network architectures and training parameters to discover optimal models.
"""
import os
import random
import logging
import numpy as np
import pandas as pd
from tensorflow.keras.callbacks import EarlyStopping

from utils import config
from data_handler import preprocessor
from model.build_model import create_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


class HyperparameterTuner:
    """
    Explores and benchmarks combinations of hyperparameters across stationary data.
    """
    PARAM_GRID = {
        'look_back': [10, 20, 30],
        'gru_units': [32, 64, 96],
        'lstm_units': [32, 48, 64],
        'dropout_rate': [0.15, 0.25, 0.35],
        'dense_units': [32, 64, 128],
        'learning_rate': [0.001, 0.0005, 0.0001],
        'batch_size': [32, 64, 128]
    }

    def __init__(self, param_grid=None):
        self.param_grid = param_grid or self.PARAM_GRID
        self.trials_history = []
        self.best_config = None
        self.best_model = None
        self.best_loss = float('inf')

    def _sample_config(self):
        """Samples a single random hyperparameter configuration."""
        return {k: random.choice(v) for k, v in self.param_grid.items()}

    def search(self, df, n_trials=8, epochs_per_trial=25, progress_callback=None):
        """
        Executes automated hyperparameter exploration.

        Args:
            df (pd.DataFrame): Raw historical OHLCV data.
            n_trials (int): Number of trials to evaluate.
            epochs_per_trial (int): Maximum epochs per trial (with early stopping).
            progress_callback (callable, optional): UI callback function(trial_idx, total_trials, current_params, current_loss).

        Returns:
            pd.DataFrame: Leaderboard table of all evaluated trials.
        """
        logging.info(f"Starting AutoML Search across {n_trials} candidate configurations...")
        self.trials_history = []
        self.best_loss = float('inf')
        self.best_config = None
        self.best_model = None
        best_data_bundle = None

        for trial_i in range(1, n_trials + 1):
            cfg = self._sample_config()
            look_back = cfg['look_back']

            # Prepare stationary dataset with trial lookback
            data_bundle = preprocessor.prepare_datasets(
                df=df,
                test_split=config.VALIDATION_SPLIT,
                look_back=look_back
            )
            X_train, y_train = data_bundle['X_train'], data_bundle['y_train']
            X_test, y_test = data_bundle['X_test'], data_bundle['y_test']

            input_shape = (X_train.shape[1], X_train.shape[2])
            
            model = create_model(
                input_shape=input_shape,
                gru_units=cfg['gru_units'],
                lstm_units=cfg['lstm_units'],
                dropout_rate=cfg['dropout_rate'],
                dense_units=cfg['dense_units'],
                learning_rate=cfg['learning_rate']
            )

            early_stop = EarlyStopping(
                monitor='val_loss',
                patience=6,
                restore_best_weights=True,
                verbose=0
            )

            history = model.fit(
                X_train,
                y_train,
                batch_size=cfg['batch_size'],
                epochs=epochs_per_trial,
                validation_split=0.2,
                callbacks=[early_stop],
                shuffle=False,
                verbose=0
            )

            # Evaluate on holdout test set
            eval_metrics = model.evaluate(X_test, y_test, verbose=0)
            val_loss = float(eval_metrics[0])
            val_mae = float(eval_metrics[1]) if len(eval_metrics) > 1 else val_loss

            # Calculate out-of-sample directional hit rate
            preds = model.predict(X_test, verbose=0).flatten()
            correct_signs = ((preds > 0) == (y_test > 0)).sum()
            hit_rate = (correct_signs / len(y_test)) * 100.0 if len(y_test) > 0 else 50.0

            trial_record = {
                'Trial': trial_i,
                'Lookback': look_back,
                'GRU Units': cfg['gru_units'],
                'LSTM Units': cfg['lstm_units'],
                'Dense Units': cfg['dense_units'],
                'Dropout': cfg['dropout_rate'],
                'Learning Rate': cfg['learning_rate'],
                'Batch Size': cfg['batch_size'],
                'Validation Loss': round(val_loss, 6),
                'Validation MAE': round(val_mae, 4),
                'Directional Accuracy (%)': round(hit_rate, 1)
            }

            self.trials_history.append(trial_record)

            if val_loss < self.best_loss:
                self.best_loss = val_loss
                self.best_config = cfg
                self.best_model = model
                best_data_bundle = data_bundle
                logging.info(f"[NEW BEST] Trial {trial_i} | Loss: {val_loss:.6f} | Accuracy: {hit_rate:.1f}%")

            if progress_callback:
                progress_callback(trial_i, n_trials, trial_record, self.best_loss)

        # Serialize the winning best model and preprocessor artifacts
        if self.best_model is not None:
            os.makedirs(config.MODEL_DIR, exist_ok=True)
            best_model_path = os.path.join(config.MODEL_DIR, config.MODEL_NAME)
            self.best_model.save(best_model_path)
            logging.info(f"Optimal model saved to {best_model_path}")

        df_leaderboard = pd.DataFrame(self.trials_history)
        df_leaderboard.sort_values(by='Validation Loss', ascending=True, inplace=True)
        df_leaderboard.reset_index(drop=True, inplace=True)
        df_leaderboard.index = df_leaderboard.index + 1
        df_leaderboard.index.name = 'Rank'
        
        return df_leaderboard
