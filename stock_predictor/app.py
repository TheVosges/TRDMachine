"""
AI Quantitative Stock Predictor & Portfolio Manager.
Comprehensive, modular, and professional quantitative trading interface.
"""
import os
from datetime import datetime
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from tensorflow.keras.models import load_model

from utils import config
from data_handler import downloader, preprocessor
from model import train, predict, evaluator
from model.live_trader import MultiStockScanner, get_live_trader, DEFAULT_UNIVERSE
from model.auto_tuner import HyperparameterTuner

# --- Page Configuration ---
st.set_page_config(
    page_title="AI Quant Trading & Portfolio Manager",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Professional Styling ---
st.markdown("""
<style>
    .main-title {
        font-size: 2.1rem;
        font-weight: 800;
        color: #1E88E5;
        margin-bottom: 0.1rem;
    }
    .sub-title {
        font-size: 1.0rem;
        color: #6c757d;
        margin-bottom: 1.2rem;
    }
    .badge-running {
        background-color: #d4edda;
        color: #155724;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 700;
    }
    .badge-stopped {
        background-color: #f8d7da;
        color: #721c24;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)

trader = get_live_trader()

# --- Sidebar: Master Navigation & Core Config ---
st.sidebar.markdown("## 📈 **AI Quant Engine**")
st.sidebar.markdown("---")

app_mode = st.sidebar.radio(
    "Navigation Menu",
    [
        "📊 Market Explorer & AI Screener",
        "📈 Strategy Backtest Studio",
        "🤖 Live Paper Trading Room",
        "🧠 Model Studio & Auto-Tuner"
    ],
    index=0
)

st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ Timeframe & Data")
global_timeframe = st.sidebar.selectbox("Market Timeframe", ["1Day", "1Hour", "15Min", "5Min"], index=0)

model_path = os.path.join(config.MODEL_DIR, config.MODEL_NAME)
preproc_path = os.path.join(config.MODEL_DIR, config.PREPROCESSOR_NAME)
model_ready = os.path.exists(model_path) and os.path.exists(preproc_path)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🔌 System Health")
if model_ready:
    st.sidebar.success("✅ Model: Trained & Ready")
else:
    st.sidebar.warning("⚠️ Model: Needs Training")

acct_info = trader.get_account_summary()
st.sidebar.info(f"Broker: **{acct_info['mode']}**")


# ==============================================================================
# VIEW 1: Market Explorer & AI Screener
# ==============================================================================
if app_mode == "📊 Market Explorer & AI Screener":
    st.markdown('<div class="main-title">📊 Market Explorer & AI Screener</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Cross-sectional return forecasts, universe leaderboard, and technical deep-dives</div>', unsafe_allow_html=True)

    st.markdown("### 🔍 Multi-Stock Universe Ranking")
    col_u1, col_u2 = st.columns([3.5, 1])
    universe_input = col_u1.text_input(
        "Stock Universe",
        value="AAPL, MSFT, NVDA, TSLA, AMZN, GOOGL, META, SPY",
        help="Enter stock tickers to scan and rank"
    )
    scan_btn = col_u2.button("🚀 Scan Universe Now", type="primary", use_container_width=True)
    
    if scan_btn:
        tickers = [s.strip().upper() for s in universe_input.split(",") if s.strip()]
        with st.spinner(f"Scanning and forecasting returns for {len(tickers)} stocks..."):
            scanner = MultiStockScanner(tickers=tickers, timeframe=global_timeframe)
            df_ranked = scanner.scan_universe()
            st.session_state['screener_results'] = df_ranked

    active_screener = st.session_state.get('screener_results', trader.last_scan_results)
    
    if active_screener is not None and not active_screener.empty:
        top_buy = active_screener.iloc[0]
        top_sell = active_screener.iloc[-1]
        
        c_buy, c_sell = st.columns(2)
        c_buy.success(f"🟢 **TOP BUY:** `{top_buy['Ticker']}` (Expected: **{top_buy['Expected Return (%)']:+.2f}%** | Target: ${top_buy['Target Price ($)']:.2f})")
        c_sell.error(f"🔴 **TOP SELL / AVOID:** `{top_sell['Ticker']}` (Expected: **{top_sell['Expected Return (%)']:+.2f}%** | Target: ${top_sell['Target Price ($)']:.2f})")
        
        st.dataframe(
            active_screener.style.background_gradient(subset=['Expected Return (%)'], cmap='RdYlGn'),
            use_container_width=True
        )
    else:
        st.info("💡 Click **'Scan Universe Now'** to analyze market opportunities across your stock basket.")

    st.markdown("---")

    st.markdown("### 🔬 Single-Stock Deep Dive & Candlestick Chart")
    col_sym1, col_sym2, col_sym3 = st.columns([2, 1.5, 1.5])
    selected_ticker = col_sym1.text_input("Select Ticker to Inspect", value="AAPL").upper()
    dd_start = col_sym2.date_input("From Date", value=pd.to_datetime("2023-01-01")).strftime("%Y-%m-%d")
    dd_end = col_sym3.date_input("To Date", value=pd.to_datetime("2025-01-01")).strftime("%Y-%m-%d")
    
    with st.spinner(f"Loading detailed data for {selected_ticker}..."):
        df_single = downloader.download_stock_data(selected_ticker, dd_start, dd_end, global_timeframe)
    
    if df_single is not None and not df_single.empty:
        df_feat = preprocessor.compute_technical_indicators(df_single)
        
        m1, m2, m3, m4 = st.columns(4)
        latest_c = df_single['close'].iloc[-1]
        prev_c = df_single['close'].iloc[-2] if len(df_single) > 1 else latest_c
        chg = ((latest_c - prev_c) / prev_c) * 100
        
        m1.metric("Latest Close", f"${latest_c:.2f}", f"{chg:+.2f}%")
        m2.metric("20-Bar Volatility", f"{df_feat['volatility_20'].iloc[-1]:.4f}")
        m3.metric("RSI (14)", f"{df_feat['rsi_14'].iloc[-1]*100:.1f}")
        m4.metric("Total Bars Loaded", f"{len(df_single):,}")

        fig = make_subplots(
            rows=3, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.03,
            row_heights=[0.6, 0.2, 0.2],
            subplot_titles=(f"{selected_ticker} OHLC & Moving Averages (20/50)", "MACD Normalized", "RSI (14)")
        )
        
        fig.add_trace(go.Candlestick(
            x=df_single.index, open=df_single['open'], high=df_single['high'], low=df_single['low'], close=df_single['close'],
            name="OHLC"
        ), row=1, col=1)
        
        fig.add_trace(go.Scatter(x=df_single.index, y=df_single['close'].rolling(20).mean(), line=dict(color='orange', width=1.5), name="SMA 20"), row=1, col=1)
        fig.add_trace(go.Scatter(x=df_single.index, y=df_single['close'].rolling(50).mean(), line=dict(color='blue', width=1.5), name="SMA 50"), row=1, col=1)
        
        fig.add_trace(go.Scatter(x=df_feat.index, y=df_feat['macd_norm'], line=dict(color='cyan', width=1), name="MACD"), row=2, col=1)
        fig.add_trace(go.Scatter(x=df_feat.index, y=df_feat['macd_signal_norm'], line=dict(color='magenta', width=1), name="Signal"), row=2, col=1)
        fig.add_trace(go.Bar(x=df_feat.index, y=df_feat['macd_hist_norm'], name="Hist"), row=2, col=1)
        
        fig.add_trace(go.Scatter(x=df_feat.index, y=df_feat['rsi_14']*100, line=dict(color='purple', width=1.5), name="RSI"), row=3, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1)
        
        fig.update_layout(height=750, xaxis_rangeslider_visible=False, template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)


# ==============================================================================
# VIEW 2: Strategy Backtest Studio
# ==============================================================================
elif app_mode == "📈 Strategy Backtest Studio":
    st.markdown('<div class="main-title">📈 Strategy Backtest Studio</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Evaluate multi-stock or single-stock strategies on past historical data</div>', unsafe_allow_html=True)

    bt_mode = st.radio("Backtest Mode", ["🌐 Multi-Stock Portfolio Backtest", "🔍 Single-Stock Deep Dive"], horizontal=True)

    if bt_mode == "🌐 Multi-Stock Portfolio Backtest":
        st.markdown("#### Multi-Stock Ranking & Risk Parity Historical Simulation")
        
        col_p1, col_p2, col_p3, col_p4 = st.columns(4)
        bt_universe = col_p1.text_input("Universe", value="AAPL, MSFT, NVDA, TSLA, SPY")
        bt_alloc = col_p2.selectbox("Allocation Model", ["Risk Parity", "Equal Weight", "Conviction Weighted"])
        bt_cash = col_p3.number_input("Starting Capital ($)", value=10000.0, step=1000.0)
        bt_max_pos = col_p4.slider("Max Positions", min_value=2, max_value=8, value=3)

        col_d1, col_d2, col_d3, col_d4 = st.columns(4)
        bt_start = col_d1.date_input("Start Date", value=pd.to_datetime("2021-01-01")).strftime("%Y-%m-%d")
        bt_end = col_d2.date_input("End Date", value=pd.to_datetime("2025-01-01")).strftime("%Y-%m-%d")
        bt_fee = col_d3.number_input("Fee Rate (%)", value=0.05, step=0.01) / 100.0
        bt_slip = col_d4.number_input("Slippage (%)", value=0.02, step=0.01) / 100.0

        if st.button("🚀 Run Portfolio Backtest", type="primary"):
            if not model_ready:
                st.warning("⚠️ Trained model not found. Please train a model in the Model Studio first.")
            else:
                with st.spinner("Simulating multi-asset historical replay..."):
                    model = load_model(model_path)
                    tickers = [s.strip().upper() for s in bt_universe.split(",") if s.strip()]
                    
                    universe_dict = {}
                    for sym in tickers:
                        s_df = downloader.download_stock_data(sym, bt_start, bt_end, global_timeframe)
                        if s_df is not None and not s_df.empty:
                            universe_dict[sym] = s_df
                            
                    res = evaluator.run_portfolio_backtest(
                        universe_dict=universe_dict,
                        model=model,
                        initial_investment=bt_cash,
                        allocation_method=bt_alloc,
                        max_positions=bt_max_pos,
                        max_single_cap=0.30,
                        cash_buffer=0.15,
                        fee=bt_fee,
                        slippage=bt_slip
                    )
                    
                    m = res['metrics']
                    eq_df = res['equity_df']
                    trades_df = res['trades_df']
                    
                    c1, c2, c3, c4, c5 = st.columns(5)
                    c1.metric("Portfolio Return", f"{m['model_total_return']:+.2f}%", f"${m['final_portfolio_value']:,.2f}")
                    c2.metric("Benchmark Return", f"{m['benchmark_total_return']:+.2f}%", f"${m['final_benchmark_value']:,.2f}")
                    c3.metric("Annualized Sharpe", f"{m['sharpe_ratio']:.2f}")
                    c4.metric("Max Drawdown", f"{m['max_drawdown']:.2f}%")
                    c5.metric("Total Trades", f"{m['num_trades']}")
                    
                    fig_eq = go.Figure()
                    fig_eq.add_trace(go.Scatter(x=eq_df.index, y=eq_df['portfolio_value'], name=f"AI Strategy Portfolio ({bt_alloc})", line=dict(color="green", width=2.5)))
                    fig_eq.add_trace(go.Scatter(x=eq_df.index, y=eq_df['benchmark_value'], name="Equal-Weight Benchmark", line=dict(color="gray", dash="dot")))
                    fig_eq.update_layout(title="Historical Portfolio Cumulative Equity vs Benchmark", xaxis_title="Date", yaxis_title="Portfolio Value ($)", template="plotly_white", height=480)
                    st.plotly_chart(fig_eq, use_container_width=True)
                    
                    fig_dd = go.Figure()
                    fig_dd.add_trace(go.Scatter(x=eq_df.index, y=eq_df['drawdown']*100, fill='tozeroy', name="Drawdown %", line=dict(color="red")))
                    fig_dd.update_layout(title="Portfolio Drawdown (%)", xaxis_title="Date", yaxis_title="Drawdown %", template="plotly_white", height=280)
                    st.plotly_chart(fig_dd, use_container_width=True)

    else:
        st.markdown("#### Single-Stock Strategy Simulation")
        col_s1, col_s2, col_s3 = st.columns(3)
        single_ticker = col_s1.text_input("Ticker", value="AAPL").upper()
        s_start = col_s2.date_input("Start Date", value=pd.to_datetime("2021-01-01"), key="s_start").strftime("%Y-%m-%d")
        s_end = col_s3.date_input("End Date", value=pd.to_datetime("2025-01-01"), key="s_end").strftime("%Y-%m-%d")

        if st.button("📊 Run Single-Stock Backtest", type="primary"):
            if not model_ready:
                st.warning("⚠️ Trained model not found. Please train the model first.")
            else:
                with st.spinner(f"Simulating strategy on {single_ticker}..."):
                    model = load_model(model_path)
                    s_df = downloader.download_stock_data(single_ticker, s_start, s_end, global_timeframe)
                    
                    data_bundle = preprocessor.prepare_datasets(df=s_df, test_split=config.VALIDATION_SPLIT, look_back=config.LOOK_BACK)
                    X_test, y_test = data_bundle['X_test'], data_bundle['y_test']
                    test_df = data_bundle['test_df']
                    
                    res = evaluator.run_backtest(model=model, X_test=X_test, y_test=y_test, test_df=test_df, initial_investment=10000.0)
                    m = res['metrics']
                    eq_df = res['equity_df']
                    
                    c1, c2, c3, c4, c5 = st.columns(5)
                    c1.metric("Strategy Return", f"{m['model_total_return']:+.2f}%", f"${m['final_portfolio_value']:,.2f}")
                    c2.metric("Buy & Hold Return", f"{m['benchmark_total_return']:+.2f}%", f"${m['final_benchmark_value']:,.2f}")
                    c3.metric("Annualized Sharpe", f"{m['sharpe_ratio']:.2f}")
                    c4.metric("Max Drawdown", f"{m['max_drawdown']:.2f}%")
                    c5.metric("Win Rate", f"{m['win_rate']:.1f}%")
                    
                    fig_eq = go.Figure()
                    fig_eq.add_trace(go.Scatter(x=eq_df.index, y=eq_df['portfolio_value'], name=f"AI Strategy ({single_ticker})", line=dict(color="green", width=2)))
                    fig_eq.add_trace(go.Scatter(x=eq_df.index, y=eq_df['benchmark_value'], name=f"Buy & Hold ({single_ticker})", line=dict(color="gray", dash="dot")))
                    fig_eq.update_layout(title=f"Cumulative Equity vs Buy & Hold for {single_ticker}", template="plotly_white", height=480)
                    st.plotly_chart(fig_eq, use_container_width=True)


# ==============================================================================
# VIEW 3: Live Paper Trading Room
# ==============================================================================
elif app_mode == "🤖 Live Paper Trading Room":
    st.markdown('<div class="main-title">🤖 Live Paper Trading Room</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Live multi-stock execution, Alpaca paper trading, and automated self-correcting telemetry</div>', unsafe_allow_html=True)

    # 1. Main Command & Control Bar
    st.markdown("### 🎛️ Live Execution Control Center")
    col_c1, col_c2, col_c3, col_c4 = st.columns([2, 1.5, 1.5, 1])
    
    if trader.is_running:
        col_c1.markdown('<span class="badge-running">🟢 BOT STATUS: RUNNING (Automated Cycle Active)</span>', unsafe_allow_html=True)
        if col_c2.button("⏹️ STOP Live Trading", type="secondary", use_container_width=True):
            trader.stop_background_loop()
            st.rerun()
    else:
        col_c1.markdown('<span class="badge-stopped">🔴 BOT STATUS: STOPPED (Idle)</span>', unsafe_allow_html=True)
        if col_c2.button("▶️ START Live Trading", type="primary", use_container_width=True):
            trader.start_background_loop(interval_seconds=3600)
            st.rerun()

    if col_c3.button("⚡ Run Instant Cycle Now", use_container_width=True):
        with st.spinner("Running automated portfolio rebalance cycle..."):
            trader.run_trading_cycle()
            st.success("Rebalance complete!")
            st.rerun()

    if col_c4.button("🔄 Refresh", use_container_width=True):
        st.rerun()

    st.markdown("---")

    # 2. Account Overview Metrics
    acct = trader.get_account_summary()
    st.markdown(f"#### 💳 Account Overview ({acct['mode']})")
    
    col_a1, col_a2, col_a3, col_a4 = st.columns(4)
    col_a1.metric("Portfolio Equity", f"${acct['equity']:,.2f}", f"{acct['pnl_pct']:+.2f}%")
    col_a2.metric("Available Cash", f"${acct['cash']:,.2f}")
    col_a3.metric("Buying Power", f"${acct['buying_power']:,.2f}")
    col_a4.metric("Unrealized PnL", f"${acct['unrealized_pnl']:,.2f}")

    # 3. Adaptive Strategy Telemetry
    st.markdown("#### 🧠 Hourly Self-Correction & Risk Telemetry")
    col_ad1, col_ad2, col_ad3, col_ad4 = st.columns(4)
    adaptive = trader.adaptive_engine
    col_ad1.metric("Directional Hit Rate", f"{adaptive.rolling_hit_rate:.1f}%")
    col_ad2.metric("Forecast RMSE Error", f"{adaptive.rolling_rmse:.2f}%")
    col_ad3.metric("Market Regime", adaptive.regime)
    col_ad4.metric("Active Risk Multiplier", f"{adaptive.risk_multiplier*100:.0f}%")

    st.markdown("---")

    # 4. Open Holdings & Portfolio Allocation Pie Chart
    col_pos, col_pie = st.columns([1.6, 1])
    pos_df = trader.get_positions()
    with col_pos:
        st.markdown("#### 💼 Active Open Positions")
        if not pos_df.empty:
            st.dataframe(pos_df, use_container_width=True)
        else:
            st.info("No active open positions. Portfolio is currently in 100% Cash.")

    with col_pie:
        st.markdown("#### 🥧 Asset Allocation Breakdown")
        alloc_items = []
        if not pos_df.empty:
            for _, row in pos_df.iterrows():
                alloc_items.append({'Asset': row['Ticker'], 'Value': row['Market Value ($)']})
        alloc_items.append({'Asset': 'CASH', 'Value': acct['cash']})
        
        alloc_df = pd.DataFrame(alloc_items)
        fig_pie = px.pie(alloc_df, values='Value', names='Asset', hole=0.4, color_discrete_sequence=px.colors.qualitative.Prism)
        fig_pie.update_layout(margin=dict(t=5, b=5, l=5, r=5), height=250)
        st.plotly_chart(fig_pie, use_container_width=True)


# ==============================================================================
# VIEW 4: Model Studio & Auto-Tuner
# ==============================================================================
elif app_mode == "🧠 Model Studio & Auto-Tuner":
    st.markdown('<div class="main-title">🧠 Model Studio & Auto-Hyperparameter Tuner</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">AutoML hyperparameter optimization, custom architecture training, and learning curves</div>', unsafe_allow_html=True)

    tab_auto, tab_manual = st.tabs(["🎯 Auto-Hyperparameter Tuner (AutoML)", "🛠️ Manual Model Training"])

    # --- TAB 1: Auto-Hyperparameter Tuner ---
    with tab_auto:
        st.markdown("### 🎯 Automated Architecture Search & Optimization")
        st.info("💡 Explores combinations of lookback windows (10-30), BiGRU/LSTM units (32-96), dropout rates, and learning rates. The best-performing model is automatically deployed.")

        col_at1, col_at2, col_at3 = st.columns(3)
        auto_ticker = col_at1.text_input("Optimization Ticker", value="AAPL", key="auto_tick").upper()
        auto_trials = col_at2.slider("Number of Search Trials", min_value=3, max_value=20, value=6)
        auto_epochs = col_at3.slider("Max Epochs Per Trial", min_value=10, max_value=50, value=20)

        col_at_d1, col_at_d2 = st.columns(2)
        auto_start = col_at_d1.date_input("Start Date", value=pd.to_datetime("2021-01-01"), key="auto_start").strftime("%Y-%m-%d")
        auto_end = col_at_d2.date_input("End Date", value=pd.to_datetime("2025-01-01"), key="auto_end").strftime("%Y-%m-%d")

        if st.button("🚀 Start AutoML Search", type="primary"):
            with st.spinner(f"Running AutoML exploration on {auto_ticker} across {auto_trials} candidate trials..."):
                t_df = downloader.download_stock_data(auto_ticker, auto_start, auto_end, global_timeframe)
                if t_df is not None and not t_df.empty:
                    progress_bar = st.progress(0.0)
                    status_placeholder = st.empty()

                    def update_ui_progress(trial_idx, total_trials, record, best_loss):
                        progress_bar.progress(trial_idx / total_trials)
                        status_placeholder.text(f"Evaluated Trial {trial_idx}/{total_trials}: Val Loss={record['Validation Loss']:.6f} | Current Best={best_loss:.6f}")

                    tuner = HyperparameterTuner()
                    leaderboard = tuner.search(
                        df=t_df,
                        n_trials=auto_trials,
                        epochs_per_trial=auto_epochs,
                        progress_callback=update_ui_progress
                    )
                    
                    st.success(f"🎉 Search Complete! Optimal Model (Val Loss: {tuner.best_loss:.6f}) has been saved and deployed.")
                    
                    # Winner Summary Card
                    best_cfg = tuner.best_config
                    w1, w2, w3, w4, w5 = st.columns(5)
                    w1.metric("Best Lookback", f"{best_cfg['look_back']} bars")
                    w2.metric("Best GRU Units", f"{best_cfg['gru_units']}")
                    w3.metric("Best LSTM Units", f"{best_cfg['lstm_units']}")
                    w4.metric("Best Learning Rate", f"{best_cfg['learning_rate']}")
                    w5.metric("Best Val Loss", f"{tuner.best_loss:.6f}")

                    st.markdown("#### 🏆 Hyperparameter Trials Leaderboard")
                    st.dataframe(
                        leaderboard.style.background_gradient(subset=['Validation Loss'], cmap='Greens_r'),
                        use_container_width=True
                    )
                else:
                    st.error("Could not fetch data for AutoML search.")

    # --- TAB 2: Manual Training ---
    with tab_manual:
        st.markdown("### 🛠️ Train BiGRU + LSTM with Custom Hyperparameters")
        
        col_tr1, col_tr2, col_tr3 = st.columns(3)
        train_ticker = col_tr1.text_input("Training Stock Ticker", value="AAPL").upper()
        train_start = col_tr2.date_input("Training Start Date", value=pd.to_datetime("2020-01-01")).strftime("%Y-%m-%d")
        train_end = col_tr3.date_input("Training End Date", value=pd.to_datetime("2025-01-01")).strftime("%Y-%m-%d")

        col_h1, col_h2, col_h3, col_h4 = st.columns(4)
        tr_lookback = col_h1.number_input("Lookback Window (bars)", min_value=5, max_value=60, value=20)
        tr_epochs = col_h2.number_input("Epochs", min_value=5, max_value=150, value=30)
        tr_batch = col_h3.selectbox("Batch Size", [16, 32, 64, 128], index=2)
        tr_val = col_h4.slider("Validation Split", min_value=0.1, max_value=0.3, value=0.2, step=0.05)

        if st.button("🚀 Train Model Now", type="primary"):
            with st.spinner(f"Training model on {train_ticker}..."):
                t_df = downloader.download_stock_data(train_ticker, train_start, train_end, global_timeframe)
                if t_df is not None and not t_df.empty:
                    data_bundle = preprocessor.prepare_datasets(df=t_df, test_split=tr_val, look_back=tr_lookback)
                    X_train, y_train = data_bundle['X_train'], data_bundle['y_train']
                    
                    trained_m, history = train.train_model(X_train, y_train, epochs=tr_epochs, batch_size=tr_batch, validation_split=tr_val)
                    st.success("🎉 Model & Preprocessor successfully trained and saved to `models/`!")
                    
                    hist_df = pd.DataFrame(history.history)
                    fig_loss = go.Figure()
                    fig_loss.add_trace(go.Scatter(y=hist_df['loss'], name="Train Loss (Huber)", line=dict(color="blue")))
                    if 'val_loss' in hist_df.columns:
                        fig_loss.add_trace(go.Scatter(y=hist_df['val_loss'], name="Validation Loss", line=dict(color="red", dash="dash")))
                    fig_loss.update_layout(title="Model Training Loss Curve", xaxis_title="Epoch", yaxis_title="Loss", template="plotly_white")
                    st.plotly_chart(fig_loss, use_container_width=True)
