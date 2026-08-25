"""
Main entry point for the quantitative stock prediction, single & multi-asset backtesting,
multi-stock ranking scanner, auto-hyperparameter tuning, and live paper trading system.
"""
import os
import time
import argparse
import logging
import pandas as pd
from tensorflow.keras.models import load_model

from utils import config
from data_handler import downloader, preprocessor
from model import train, predict, evaluator
from model.live_trader import MultiStockScanner, AlpacaPaperTrader, DEFAULT_UNIVERSE
from model.auto_tuner import HyperparameterTuner

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

def main(args):
    """Orchestrates data fetching, training, autotuning, backtesting, scanning, and live trading."""
    
    # 1. Multi-Stock Scanning Mode
    if args.mode == 'scan':
        tickers = [t.strip().upper() for t in args.tickers.split(',') if t.strip()] if args.tickers else DEFAULT_UNIVERSE
        print("\n========================================================")
        print(f"       SCANNING MULTI-STOCK UNIVERSE ({len(tickers)} STOCKS)       ")
        print("========================================================")
        
        scanner = MultiStockScanner(tickers=tickers, timeframe=args.timeframe)
        df_ranked = scanner.scan_universe()
        
        if not df_ranked.empty:
            print("\n--- LEADERBOARD: RANKED BY EXPECTED NEXT-PERIOD RETURN ---")
            print(df_ranked.to_string())
            print("\n========================================================\n")
        else:
            print("No scanning results available. Ensure model is trained and data is accessible.")
        return

    # 2. Live Paper Trading Mode
    elif args.mode == 'live':
        tickers = [t.strip().upper() for t in args.tickers.split(',') if t.strip()] if args.tickers else DEFAULT_UNIVERSE
        print("\n========================================================")
        print("           STARTING LIVE PAPER TRADING ENGINE           ")
        print("========================================================")
        
        trader = AlpacaPaperTrader(initial_sim_cash=args.initial_cash)
        trader.allocation_method = args.allocation_mode
        trader.max_positions = args.max_positions
        trader.max_single_cap = args.max_single_cap
        trader.cash_buffer = args.cash_buffer

        acct = trader.get_account_summary()
        print(f"Broker Mode:         {acct['mode']}")
        print(f"Total Equity:        ${acct['equity']:,.2f}")
        print(f"Available Cash:      ${acct['cash']:,.2f}")
        print(f"Universe:            {', '.join(tickers)}")
        print(f"Allocation Strategy: {args.allocation_mode} (Max Positions: {args.max_positions}, Buffer: {args.cash_buffer*100:.0f}%)")
        print(f"Polling Interval:    {args.interval} seconds")
        print("Press Ctrl+C to Stop Live Trading Loop.\n")
        
        try:
            while True:
                print(f"\n--- [{time.strftime('%Y-%m-%d %H:%M:%S')}] Executing Automated Rebalancing Cycle ---")
                df_scan = trader.run_trading_cycle(universe=tickers)
                
                if df_scan is not None and not df_scan.empty:
                    print("Top Candidates:")
                    print(df_scan[['Ticker', 'Current Price ($)', 'Expected Return (%)', 'Recommendation']].head(5).to_string())
                
                positions_df = trader.get_positions()
                if not positions_df.empty:
                    print("\nActive Open Positions:")
                    print(positions_df.to_string())
                else:
                    print("\nActive Open Positions: None (100% Cash)")
                    
                acct = trader.get_account_summary()
                print(f"\nCurrent Portfolio Equity: ${acct['equity']:,.2f} (Total PnL: {acct['pnl_pct']:+.2f}%)")
                print(f"Sleeping for {args.interval}s until next cycle...")
                time.sleep(args.interval)
                
        except KeyboardInterrupt:
            print("\n[INFO] Stopping Live Paper Trading Engine. Goodbye!")
        return

    # 3. Multi-Stock Portfolio Backtesting
    elif args.mode == 'evaluate' and args.tickers and len(args.tickers.split(',')) > 1:
        tickers = [t.strip().upper() for t in args.tickers.split(',') if t.strip()]
        print("\n========================================================")
        print(f"   RUNNING MULTI-STOCK HISTORICAL PORTFOLIO BACKTEST     ")
        print(f"   Universe: {', '.join(tickers)} ({len(tickers)} Stocks) ")
        print("========================================================")
        
        model_path = os.path.join(config.MODEL_DIR, config.MODEL_NAME)
        if not os.path.exists(model_path):
            logging.error(f"Trained model not found at {model_path}. Run --mode train first.")
            return
            
        model = load_model(model_path)
        
        universe_dict = {}
        for sym in tickers:
            df_sym = downloader.download_stock_data(sym, args.start_date, args.end_date, args.timeframe)
            if df_sym is not None and not df_sym.empty:
                universe_dict[sym] = df_sym

        evaluator.run_portfolio_backtest(
            universe_dict=universe_dict,
            model=model,
            initial_investment=args.initial_cash,
            allocation_method=args.allocation_mode,
            max_positions=args.max_positions,
            max_single_cap=args.max_single_cap,
            cash_buffer=args.cash_buffer,
            fee=args.fee,
            slippage=args.slippage
        )
        return

    # 4. Standard Single-Ticker Execution (Fetch Data)
    sanitized_tf = args.timeframe.replace(" ", "")
    data_path = os.path.join(config.DATA_DIR, f"{args.ticker}_{sanitized_tf}_{args.start_date}_to_{args.end_date}.csv")
    
    if os.path.exists(data_path) and not args.force_download:
        logging.info(f"Loading existing data from {data_path}")
        df = pd.read_csv(data_path, index_col=0, parse_dates=True)
    else:
        df = downloader.download_stock_data(
            ticker=args.ticker,
            start_date=args.start_date,
            end_date=args.end_date,
            timeframe=args.timeframe
        )
    
    if df is None or df.empty:
        logging.error("Could not retrieve stock data. Exiting.")
        return

    # Auto-Hyperparameter Tuning Mode
    if args.mode == 'autotune':
        print("\n========================================================")
        print(f"      STARTING AUTOML HYPERPARAMETER TUNING: {args.ticker} ")
        print(f"      Trials: {args.trials} | Timeframe: {args.timeframe} ")
        print("========================================================")
        
        tuner = HyperparameterTuner()
        leaderboard = tuner.search(df=df, n_trials=args.trials, epochs_per_trial=args.epochs)
        
        print("\n--- HYPERPARAMETER SEARCH LEADERBOARD ---")
        print(leaderboard.to_string())
        print(f"\nOptimal model saved to models/{config.MODEL_NAME}")
        print("========================================================\n")

    elif args.mode == 'train':
        print("\n========================================================")
        print(f"             TRAINING BI-GRU+LSTM FOR {args.ticker}     ")
        print("========================================================")
        
        data_bundle = preprocessor.prepare_datasets(
            df=df,
            test_split=config.VALIDATION_SPLIT,
            look_back=config.LOOK_BACK
        )
        
        X_train, y_train = data_bundle['X_train'], data_bundle['y_train']
        logging.info(f"Training dataset shape: X={X_train.shape}, y={y_train.shape}")
        
        model, history = train.train_model(
            X_train,
            y_train,
            epochs=args.epochs,
            batch_size=args.batch_size
        )
        print("\nTraining completed successfully! Model & Preprocessor saved to models/\n")
        
    elif args.mode == 'evaluate':
        print("\n========================================================")
        print(f"         SINGLE-ASSET BACKTESTING ON {args.ticker}     ")
        print("========================================================")
        
        model_path = os.path.join(config.MODEL_DIR, config.MODEL_NAME)
        if not os.path.exists(model_path):
            logging.error(f"Trained model not found at {model_path}. Please run --mode train first.")
            return
            
        model = load_model(model_path)
        
        data_bundle = preprocessor.prepare_datasets(
            df=df,
            test_split=config.VALIDATION_SPLIT,
            look_back=config.LOOK_BACK
        )
        
        X_test, y_test = data_bundle['X_test'], data_bundle['y_test']
        test_df = data_bundle['test_df']
        
        evaluator.run_backtest(
            model=model,
            X_test=X_test,
            y_test=y_test,
            test_df=test_df,
            initial_investment=args.initial_cash,
            fee=args.fee,
            slippage=args.slippage
        )
        
    elif args.mode == 'predict':
        print("\n========================================================")
        print(f"             OUT-OF-SAMPLE PREDICTION: {args.ticker}   ")
        print("========================================================")
        
        pred_result = predict.make_prediction(df)
        if pred_result:
            print(f"Last Recorded Close:    ${pred_result['last_known_close']:.2f}")
            print(f"Forecasted Next Price:  ${pred_result['predicted_next_price']:.2f}")
            print(f"Forecasted Return:      {pred_result['predicted_pct_change']:+.2f}%")
            print(f"Trading Signal:         {pred_result['signal']}")
            print("========================================================\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stationary Quantitative Stock Price & Return Predictor")
    
    parser.add_argument('--mode', type=str, required=True,
                        choices=['train', 'predict', 'evaluate', 'scan', 'live', 'autotune'],
                        help="Execution mode: 'train', 'predict', 'evaluate', 'scan', 'live', or 'autotune'.")
    parser.add_argument('--ticker', type=str, default=config.TICKER,
                        help="Stock ticker symbol (e.g. AAPL, MSFT, TSLA, SPY).")
    parser.add_argument('--tickers', type=str, default="AAPL,MSFT,NVDA,TSLA,AMZN,GOOGL,META,SPY",
                        help="Comma-separated stock universe for scan/live/portfolio backtest mode.")
    parser.add_argument('--timeframe', type=str, default=config.TIMEFRAME,
                        help="Data timeframe (e.g. '1Day', '1Hour', '5Min').")
    parser.add_argument('--start-date', type=str, default=config.START_DATE,
                        help="Start date YYYY-MM-DD.")
    parser.add_argument('--end-date', type=str, default=config.END_DATE,
                        help="End date YYYY-MM-DD.")
    parser.add_argument('--force-download', action='store_true',
                        help="Force fresh download bypassing local CSV cache.")
    parser.add_argument('--epochs', type=int, default=config.EPOCHS,
                        help="Training epochs.")
    parser.add_argument('--batch-size', type=int, default=config.BATCH_SIZE,
                        help="Training batch size.")
    parser.add_argument('--trials', type=int, default=8,
                        help="Number of trials for --mode autotune.")
    parser.add_argument('--initial-cash', type=float, default=config.INITIAL_INVESTMENT,
                        help="Initial cash for backtesting / live trading.")
    parser.add_argument('--fee', type=float, default=config.TRANSACTION_FEE,
                        help="Transaction fee rate (default: 0.0005 = 0.05%).")
    parser.add_argument('--slippage', type=float, default=config.SLIPPAGE,
                        help="Slippage rate (default: 0.0002 = 0.02%).")
    parser.add_argument('--interval', type=int, default=60,
                        help="Polling interval in seconds for live trading loop.")
    parser.add_argument('--allocation-mode', type=str, default="Risk Parity",
                        help="Portfolio allocation model ('Risk Parity', 'Equal Weight', 'Conviction Weighted').")
    parser.add_argument('--max-positions', type=int, default=4,
                        help="Max simultaneous stocks to hold.")
    parser.add_argument('--max-single-cap', type=float, default=0.25,
                        help="Max single-stock allocation cap (e.g. 0.25 = 25%).")
    parser.add_argument('--cash-buffer', type=float, default=0.15,
                        help="Cash reserve fraction (e.g. 0.15 = 15%).")
    
    args = parser.parse_args()
    main(args)