import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import warnings

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Sonley Signal Pro", layout="centered")

st.markdown("""
<style>
  .stApp {
    background: radial-gradient(circle at top, #151c28 0%, #090c12 65%);
    color: #f3f6fb;
  }
  .hero-card {
    background: linear-gradient(145deg, rgba(22,29,42,0.95), rgba(12,16,24,0.95));
    border: 1px solid rgba(255,215,102,0.22);
    border-radius: 18px;
    padding: 18px;
    margin-bottom: 14px;
    box-shadow: 0 12px 30px rgba(0,0,0,0.45);
  }
  .signal-pill {
    display: inline-block;
    padding: 10px 26px;
    border-radius: 999px;
    font-size: 26px;
    font-weight: 800;
    letter-spacing: 1px;
    margin: 8px 0 6px 0;
  }
  .BUY { background: #00e676; color: #07130d; }
  .SELL { background: #ff5252; color: #ffffff; }
  .HOLD { background: #2c3545; color: #e6edf7; border: 1px solid #4b5870; }
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 10px;
    margin-top: 10px;
  }
  .kpi {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px;
    padding: 12px;
  }
  .kpi-label { font-size: 12px; color: #9fb0c7; }
  .kpi-val { font-size: 20px; font-weight: 700; color: #ffd566; margin-top: 2px; }
  .stButton > button {
    background: linear-gradient(90deg, #f5b700, #ff8f00);
    color: #0b0e14;
    font-weight: 700;
    border: none;
    border-radius: 12px;
  }
</style>
""", unsafe_allow_html=True)

PAIRS = {
    "Crypto": [
        "BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD",
        "ADA-USD", "DOGE-USD", "AVAX-USD", "LINK-USD", "TRX-USD"
    ],
    "Forex": [
        "EURUSD=X", "GBPUSD=X", "USDJPY=X", "USDCHF=X", "AUDUSD=X",
        "USDCAD=X", "EURJPY=X", "GBPJPY=X", "EURGBP=X", "NZDUSD=X"
    ],
    "Endis & Metal": [
        "GC=F", "SI=F", "CL=F", "^GSPC", "^NDX", "^DJI"
    ],
}

def smma(series, period):
    return series.ewm(alpha=1 / period, adjust=False).mean()

def calculate_rsi(df, period=14):
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = smma(gain, period)
    avg_loss = smma(loss, period)
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return (100 - (100 / (1 + rs))).fillna(100)

def calculate_alligator(df):
    df = df.copy()
    median_price = (df["high"] + df["low"]) / 2
    df["jaw"] = smma(median_price, 13).shift(8)
    df["teeth"] = smma(median_price, 8).shift(5)
    df["lips"] = smma(median_price, 5).shift(3)
    return df

def generate_signals(df):
    df = calculate_alligator(df)
    df["ema_9"] = df["close"].ewm(span=9, adjust=False).mean()
    df["ema_21"] = df["close"].ewm(span=21, adjust=False).mean()
    df["rsi"] = calculate_rsi(df)

    signals = ["HOLD"] * len(df)
    for i in range(1, len(df)):
        if i < 8 or pd.isna(df["jaw"].iloc[i]):
            continue
        ema9, ema21 = df["ema_9"].iloc[i], df["ema_21"].iloc[i]
        ema9_p, ema21_p = df["ema_9"].iloc[i - 1], df["ema_21"].iloc[i - 1]
        lips, teeth, jaw = df["lips"].iloc[i], df["teeth"].iloc[i], df["jaw"].iloc[i]
        rsi = df["rsi"].iloc[i]

        bull_x = (ema9 > ema21) and (ema9_p <= ema21_p)
        bear_x = (ema9 < ema21) and (ema9_p >= ema21_p)
        bull_all = (lips > teeth) and (teeth > jaw)
        bear_all = (lips < teeth) and (teeth < jaw)

        if bull_x and bull_all and rsi < 70:
            signals[i] = "BUY"
        elif bear_x and bear_all and rsi > 30:
            signals[i] = "SELL"

    df["signal"] = signals
    return df

st.markdown("### ⚡ Sonley Signal Pro")
tab_live, tab_otc = st.tabs(["📊 Mache Reyèl", "🧪 OTC (Manyèl / CSV)"])

with tab_live:
    col_cat, col_tf = st.columns([1, 1])
    cat = col_cat.selectbox("Kategori", list(PAIRS.keys()))
    interval = col_tf.selectbox("Interval", ["5m", "15m", "1h", "4h", "1d"], index=2)

    pair_list = PAIRS[cat]
    symbol = st.selectbox("Pè Mache", pair_list)
    custom_sym = st.text_input("Oswa tape lòt senbòl (egzanp SUI-USD)", "").strip().upper()
    if custom_sym:
        symbol = custom_sym

    if st.button("🔄 Aktyalize Kounye a", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    period_map = {"5m": "5d", "15m": "7d", "1h": "30d", "4h": "60d", "1d": "1y"}

    @st.cache_data(ttl=120)
    def load_data(sym, tf):
        return yf.download(sym, period=period_map[tf], interval=tf, progress=False)

    raw = load_data(symbol, interval)
    if not raw.empty:
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        df = raw.rename(columns={"High": "high", "Low": "low", "Close": "close"})[["high", "low", "close"]].dropna()
        res = generate_signals(df)
        last = res.iloc[-1]
        sig = last["signal"]

        st.markdown(f"""
        <div class="hero-card">
          <div style="color:#9fb0c7;font-size:13px;">{symbol} • {interval}</div>
          <div class="signal-pill {sig}">{sig}</div>
          <div class="kpi-grid">
            <div class="kpi"><div class="kpi-label">Dènye Pri</div><div class="kpi-val">{last['close']:.4f}</div></div>
            <div class="kpi"><div class="kpi-label">RSI (14)</div><div class="kpi-val">{last['rsi']:.2f}</div></div>
            <div class="kpi"><div class="kpi-label">EMA 9 / 21</div><div class="kpi-val">{last['ema_9']:.2f} / {last['ema_21']:.2f}</div></div>
            <div class="kpi"><div class="kpi-label">Alligator</div><div class="kpi-val">{'Bull' if last['lips']>last['teeth']>last['jaw'] else ('Bear' if last['lips']<last['teeth']<last['jaw'] else 'Flat')}</div></div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.line_chart(res[["close", "ema_9", "ema_21"]].tail(80), height=220)

        sig_hist = res[res["signal"].isin(["BUY", "SELL"])][["close", "rsi", "signal"]].tail(8)
        if not sig_hist.empty:
            st.dataframe(sig_hist, use_container_width=True)
        else:
            st.info("Pa gen siyal BUY/SELL ki konfime sou dènye bouji yo.")
    else:
        st.error("Pa ka rale done pè sa a sou Yahoo Finance.")

with tab_otc:
    st.caption("Yahoo Finance pa bay OTC koutye binè an dirèk. Chaje yon CSV (kolòn high, low, close) oswa kole pri fèmen yo.")
    uploaded = st.file_uploader("Chaje CSV OTC", type=["csv"])
    raw_prices = st.text_area("Kole pri close (separe ak vigil)", "1.0810, 1.0815, 1.0812, 1.0820, 1.0828, 1.0831")

    if uploaded is not None:
        otc_df = pd.read_csv(uploaded)
        otc_df.columns = [c.lower() for c in otc_df.columns]
    else:
        vals = [float(x.strip()) for x in raw_prices.split(",") if x.strip()]
        otc_df = pd.DataFrame({"close": vals, "high": vals, "low": vals})

    if len(otc_df) >= 25:
        otc_res = generate_signals(otc_df)
        last_otc = otc_res.iloc[-1]
        st.success(f"Siyal OTC: {last_otc['signal']} | RSI: {last_otc['rsi']:.2f}")
        st.line_chart(otc_res[["close", "ema_9", "ema_21"]], height=200)
    else:
        st.warning("Mete omwen 25 valè pri pou kalkile EMA/RSI/Alligator.")
        
