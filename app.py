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
  .kpi-val { font-size: 18px; font-weight: 700; color: #ffd566; margin-top: 2px; }
  .stButton > button {
    background: linear-gradient(90deg, #f5b700, #ff8f00);
    color: #0b0e14;
    font-weight: 700;
    border: none;
    border-radius: 12px;
  }
</style>
""", unsafe_allow_html=True)

OTC_PAIRS = [
    "EUR/USD OTC", "GBP/USD OTC", "AUD/USD OTC", "USD/JPY OTC", "USD/CAD OTC",
    "USD/CHF OTC", "NZD/USD OTC", "EUR/GBP OTC", "EUR/JPY OTC", "EUR/CHF OTC",
    "EUR/NZD OTC", "EUR/RUB OTC", "EUR/TRY OTC", "EUR/HUF OTC", "GBP/JPY OTC",
    "GBP/AUD OTC", "AUD/JPY OTC", "AUD/CHF OTC", "AUD/CAD OTC", "AUD/NZD OTC",
    "CAD/JPY OTC", "CAD/CHF OTC", "CHF/JPY OTC", "CHF/NOK OTC", "NZD/JPY OTC",
    "USD/THB OTC", "USD/ARS OTC", "USD/IDR OTC", "USD/VND OTC", "USD/BDT OTC",
    "USD/PHP OTC", "USD/PKR OTC", "USD/BRL OTC", "USD/MXN OTC", "USD/INR OTC",
    "USD/SGD OTC", "USD/MYR OTC", "USD/CNH OTC", "USD/COP OTC", "USD/CLP OTC",
    "USD/EGP OTC", "USD/DZD OTC", "USD/RUB OTC", "AED/CNY OTC", "BHD/CNY OTC",
    "JOD/CNY OTC", "OMR/CNY OTC", "QAR/CNY OTC", "SAR/CNY OTC", "NGN/USD OTC",
    "LBP/USD OTC", "TND/USD OTC", "YER/USD OTC", "ZAR/USD OTC", "KES/USD OTC",
    "UAH/USD OTC", "MAD/USD OTC",
]

LIVE_PAIRS = [
    "EUR/USD", "GBP/USD", "USD/JPY", "USD/CHF", "USD/CAD", "AUD/USD",
    "NZD/USD", "EUR/GBP", "EUR/JPY", "EUR/CHF", "GBP/JPY", "GBP/AUD",
    "AUD/JPY", "AUD/CHF", "AUD/CAD", "CAD/JPY", "CAD/CHF", "CHF/JPY",
]

def to_yf_symbol(pair: str) -> str:
    clean = pair.replace(" OTC", "").replace("/", "")
    return f"{clean}=X"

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

def calculate_support_resistance(df, lookback=20):
    df = df.copy()
    df["support"] = df["low"].rolling(window=lookback, min_periods=1).min().shift(1)
    df["resistance"] = df["high"].rolling(window=lookback, min_periods=1).max().shift(1)
    return df

def generate_signals(df, lookback=20, use_sr_filter=True):
    df = calculate_alligator(df)
    df = calculate_support_resistance(df, lookback=lookback)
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
        close_p = df["close"].iloc[i]
        sup = df["support"].iloc[i]
        res = df["resistance"].iloc[i]

        bull_x = (ema9 > ema21) and (ema9_p <= ema21_p)
        bear_x = (ema9 < ema21) and (ema9_p >= ema21_p)
        bull_all = (lips > teeth) and (teeth > jaw)
        bear_all = (lips < teeth) and (teeth < jaw)

        # Filtè S/R opsyonèl: evite achte jis sou rezistans oswa vann jis sou sipò
        sr_buy_ok = True if not use_sr_filter or pd.isna(res) else (close_p < res * 0.998)
        sr_sell_ok = True if not use_sr_filter or pd.isna(sup) else (close_p > sup * 1.002)

        if bull_x and bull_all and rsi < 70 and sr_buy_ok:
            signals[i] = "BUY"
        elif bear_x and bear_all and rsi > 30 and sr_sell_ok:
            signals[i] = "SELL"

    df["signal"] = signals
    return df

def simulate_otc_df(pair_name: str, bars: int = 160, seed_offset: int = 0) -> pd.DataFrame:
    seed = (sum(ord(c) for c in pair_name) + seed_offset) % 100000
    rng = np.random.default_rng(seed)
    base = 1.10 if "USD" in pair_name[:3] or "EUR" in pair_name[:3] else 120.0
    step_scale = base * 0.0022
    returns = rng.normal(0, step_scale, size=bars)
    close = np.maximum(0.0001, base + np.cumsum(returns))
    spread = np.abs(rng.normal(step_scale * 0.6, step_scale * 0.25, size=bars))
    high = close + spread
    low = np.maximum(0.0001, close - spread)
    idx = pd.date_range(end=pd.Timestamp.utcnow(), periods=bars, freq="1min")
    return pd.DataFrame({"high": high, "low": low, "close": close}, index=idx)

def render_demo_tester(label: str, res: pd.DataFrame):
    if "demo_trades" not in st.session_state:
        st.session_state["demo_trades"] = []

    last = res.iloc[-1]
    stake = st.number_input("Montan Demo ($)", min_value=1.0, max_value=10000.0, value=10.0, step=1.0, key=f"stake_{label}")
    payout = st.slider("Payout Demo (%)", min_value=50, max_value=95, value=82, key=f"pay_{label}")

    c1, c2, c3 = st.columns(3)
    if c1.button("🟢 Demo BUY", use_container_width=True, key=f"buy_{label}"):
        st.session_state["demo_trades"].append({"pair": label, "dir": "BUY", "entry": float(last["close"]), "stake": stake, "payout": payout})
    if c2.button("🔴 Demo SELL", use_container_width=True, key=f"sell_{label}"):
        st.session_state["demo_trades"].append({"pair": label, "dir": "SELL", "entry": float(last["close"]), "stake": stake, "payout": payout})
    if c3.button("🗑️ Efase Demo", use_container_width=True, key=f"clr_{label}"):
        st.session_state["demo_trades"] = []

    trades = st.session_state["demo_trades"]
    if trades:
        tdf = pd.DataFrame(trades)
        cur_price = float(last["close"])
        pnl_list = []
        status_list = []
        for _, row in tdf.iterrows():
            won = (cur_price > row["entry"]) if row["dir"] == "BUY" else (cur_price < row["entry"])
            if won:
                pnl = row["stake"] * (row["payout"] / 100.0)
                status_list.append("WIN")
            else:
                pnl = -row["stake"]
                status_list.append("LOSS")
            pnl_list.append(round(pnl, 2))
        tdf["status"] = status_list
        tdf["pnl_demo"] = pnl_list
        st.dataframe(tdf.tail(10), use_container_width=True)
        st.caption(f"Total PnL Demo (kontra dènye pri {cur_price:.5f}): {sum(pnl_list):+.2f}")

def render_card(label, tf, res):
    last = res.iloc[-1]
    sig = last["signal"]
    sup_val = last["support"] if pd.notna(last["support"]) else last["close"]
    res_val = last["resistance"] if pd.notna(last["resistance"]) else last["close"]
    all_state = (
        "Bull" if last["lips"] > last["teeth"] > last["jaw"]
        else ("Bear" if last["lips"] < last["teeth"] < last["jaw"] else "Flat")
    )
    st.markdown(f"""
    <div class="hero-card">
      <div style="color:#9fb0c7;font-size:13px;">{label} • {tf}</div>
      <div class="signal-pill {sig}">{sig}</div>
      <div class="kpi-grid">
        <div class="kpi"><div class="kpi-label">Dènye Pri</div><div class="kpi-val">{last['close']:.5f}</div></div>
        <div class="kpi"><div class="kpi-label">RSI (14)</div><div class="kpi-val">{last['rsi']:.2f}</div></div>
        <div class="kpi"><div class="kpi-label">Sipò (S)</div><div class="kpi-val">{sup_val:.5f}</div></div>
        <div class="kpi"><div class="kpi-label">Rezistans (R)</div><div class="kpi-val">{res_val:.5f}</div></div>
        <div class="kpi"><div class="kpi-label">EMA 9 / 21</div><div class="kpi-val">{last['ema_9']:.4f} / {last['ema_21']:.4f}</div></div>
        <div class="kpi"><div class="kpi-label">Alligator</div><div class="kpi-val">{all_state}</div></div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    chart_df = res[["close", "ema_9", "ema_21", "support", "resistance"]].tail(80)
    st.line_chart(chart_df, height=240)

    sig_hist = res[res["signal"].isin(["BUY", "SELL"])][["close", "support", "resistance", "rsi", "signal"]].tail(8)
    if not sig_hist.empty:
        st.dataframe(sig_hist, use_container_width=True)
    else:
        st.info("Pa gen siyal BUY/SELL ki konfime sou dènye bouji yo.")

    with st.expander("🧪 Tès Demo (Paper Trade)"):
        render_demo_tester(label, res)

st.markdown("### ⚡ Sonley Signal Pro")

with st.sidebar:
    st.subheader("Paramèt Siyal")
    lookback = st.slider("Peryòd Sipò/Rezistans", min_value=10, max_value=60, value=20, step=5)
    use_sr_filter = st.checkbox("Filtre ak Sipò/Rezistans", value=True)

tab_otc, tab_live = st.tabs([f"🧪 OTC ({len(OTC_PAIRS)})", f"📊 Mache Reyèl ({len(LIVE_PAIRS)})"])

with tab_otc:
    col1, col2 = st.columns([2, 1])
    otc_pair = col1.selectbox("Pè OTC", OTC_PAIRS)
    otc_tf = col2.selectbox("Tf OTC", ["M1", "M5", "M15"], index=0)
    mode = st.radio("Sous Done OTC", ["Similasyon (Demo)", "Manyèl / CSV"], horizontal=True)

    if st.button("🔄 Aktyalize OTC", use_container_width=True):
        st.session_state["otc_seed"] = st.session_state.get("otc_seed", 0) + 1
        st.rerun()

    if mode == "Similasyon (Demo)":
        st.caption("Avètisman: Done similasyon OTC se pou tès/demo sèlman, pa pri ofisyèl koutye a.")
        df_otc = simulate_otc_df(otc_pair, bars=160, seed_offset=st.session_state.get("otc_seed", 0))
        res_otc = generate_signals(df_otc, lookback=lookback, use_sr_filter=use_sr_filter)
        render_card(otc_pair, otc_tf, res_otc)
    else:
        uploaded = st.file_uploader("Chaje CSV OTC (high, low, close)", type=["csv"])
        raw_prices = st.text_area("Oswa kole pri close (separe ak vigil)", "1.0810, 1.0815, 1.0812, 1.0820, 1.0828, 1.0831")
        if uploaded is not None:
            df_m = pd.read_csv(uploaded)
            df_m.columns = [c.lower() for c in df_m.columns]
        else:
            vals = [float(x.strip()) for x in raw_prices.split(",") if x.strip()]
            df_m = pd.DataFrame({"close": vals, "high": vals, "low": vals})
        if len(df_m) >= 25:
            res_m = generate_signals(df_m, lookback=lookback, use_sr_filter=use_sr_filter)
            render_card(f"{otc_pair} (CSV/Manyèl)", otc_tf, res_m)
        else:
            st.warning("Mete omwen 25 valè pri pou kalkile EMA/RSI/Alligator/S&R.")

with tab_live:
    col1, col2 = st.columns([2, 1])
    live_pair = col1.selectbox("Pè Mache Reyèl", LIVE_PAIRS)
    live_tf = col2.selectbox("Interval", ["5m", "15m", "1h", "4h", "1d"], index=2)

    if st.button("🔄 Aktyalize Mache Reyèl", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    period_map = {"5m": "5d", "15m": "7d", "1h": "30d", "4h": "60d", "1d": "1y"}
    yf_sym = to_yf_symbol(live_pair)

    @st.cache_data(ttl=120)
    def load_live(sym, tf):
        return yf.download(sym, period=period_map[tf], interval=tf, progress=False)

    raw = load_live(yf_sym, live_tf)
    if not raw.empty:
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        df_live = raw.rename(columns={"High": "high", "Low": "low", "Close": "close"})[["high", "low", "close"]].dropna()
        res_live = generate_signals(df_live, lookback=lookback, use_sr_filter=use_sr_filter)
        render_card(f"{live_pair} ({yf_sym})", live_tf, res_live)
    else:
        st.error(f"Pa ka rale done pou {live_pair} ({yf_sym}) kounye a.")
        
