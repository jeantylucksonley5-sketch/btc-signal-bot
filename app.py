import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import warnings

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Trading Signal Bot", layout="centered")

# Tèm nwa pou telefòn
st.markdown("""
    <style>
    .stApp { background-color: #0b0e11; color: #eaecef; }
    .signal-box {
        padding: 20px; border-radius: 12px; text-align: center;
        font-size: 32px; font-weight: bold; margin: 15px 0;
    }
    .BUY { background-color: #0ecb81; color: #0b0e11; }
    .SELL { background-color: #f6465d; color: #ffffff; }
    .HOLD { background-color: #474d57; color: #ffffff; }
    </style>
""", unsafe_allow_html=True)

def smma(series, period):
    return series.ewm(alpha=1 / period, adjust=False).mean()

def calculate_rsi(df, period=14):
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = smma(gain, period)
    avg_loss = smma(loss, period)
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(100)

def calculate_alligator(df):
    df = df.copy()
    median_price = (df["high"] + df["low"]) / 2
    df["jaw"] = smma(median_price, 13).shift(8)
    df["teeth"] = smma(median_price, 8).shift(5)
    df["lips"] = smma(median_price, 5).shift(3)
    return df

def calculate_moving_averages(df):
    df = df.copy()
    df["ema_9"] = df["close"].ewm(span=9, adjust=False).mean()
    df["ema_21"] = df["close"].ewm(span=21, adjust=False).mean()
    return df

def generate_signals(df):
    df = calculate_alligator(df)
    df = calculate_moving_averages(df)
    df["rsi"] = calculate_rsi(df)

    signals = []
    for i in range(len(df)):
        if i < 8 or pd.isna(df["jaw"].iloc[i]):
            signals.append("HOLD")
            continue

        ema9 = df["ema_9"].iloc[i]
        ema21 = df["ema_21"].iloc[i]
        lips = df["lips"].iloc[i]
        teeth = df["teeth"].iloc[i]
        jaw = df["jaw"].iloc[i]
        rsi = df["rsi"].iloc[i]

        ema9_prev = df["ema_9"].iloc[i - 1]
        ema21_prev = df["ema_21"].iloc[i - 1]

        bullish_cross = (ema9 > ema21) and (ema9_prev <= ema21_prev)
        bearish_cross = (ema9 < ema21) and (ema9_prev >= ema21_prev)
        bullish_alligator = (lips > teeth) and (teeth > jaw)
        bearish_alligator = (lips < teeth) and (teeth < jaw)

        if bullish_cross and bullish_alligator and rsi < 70:
            signals.append("BUY")
        elif bearish_cross and bearish_alligator and rsi > 30:
            signals.append("SELL")
        else:
            signals.append("HOLD")

    df["signal"] = signals
    return df

st.title("📈 Siyal Trading (BTC / Crypto)")

col1, col2 = st.columns(2)
symbol = col1.selectbox("Pè Mache", ["BTC-USD", "ETH-USD", "EURUSD=X", "GBPUSD=X"])
interval = col2.selectbox("Interval", ["15m", "1h", "4h"], index=1)

if st.button("🔄 Aktyalize Siyal la", use_container_width=True):
    st.rerun()

period_map = {"15m": "7d", "1h": "30d", "4h": "60d"}
raw = yf.download(symbol, period=period_map[interval], interval=interval, progress=False)

if not raw.empty:
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    df_real = raw.rename(columns={
        "High": "high", "Low": "low", "Close": "close"
    })[["high", "low", "close"]].dropna().copy()

    res = generate_signals(df_real)
    last = res.iloc[-1]
    sig = last["signal"]

    st.markdown(f'<div class="signal-box {sig}">{sig}</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    c1.metric("Dènye Pri", f"{last['close']:.2f}")
    c2.metric("RSI (14)", f"{last['rsi']:.2f}")

    st.subheader("5 dènye siyal BUY / SELL")
    only_sig = res[res["signal"].isin(["BUY", "SELL"])][["close", "rsi", "signal"]].tail(5)
    if not only_sig.empty:
        st.dataframe(only_sig, use_container_width=True)
    else:
        st.info("Pa gen siyal BUY/SELL ki konfime nan peryòd sa a.")
else:
    st.error("Pa ka rale done yo kounye a. Eseye ankò.")
    
