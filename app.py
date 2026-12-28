import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import warnings

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Scanner Bouji", layout="centered")

st.markdown("""
<style>
  .stApp { background: #090c12; color: #f3f6fb; }
  .row-card {
    background: #121824; border: 1px solid #243047; border-radius: 14px;
    padding: 14px 16px; margin-bottom: 10px;
    display: flex; justify-content: space-between; align-items: center;
  }
  .tag-buy { background: #00e676; color: #07130d; padding: 6px 14px; border-radius: 999px; font-weight: 800; }
  .tag-sell { background: #ff5252; color: #ffffff; padding: 6px 14px; border-radius: 999px; font-weight: 800; }
  .muted { color: #8fa1bd; font-size: 13px; }
</style>
""", unsafe_allow_html=True)

LIVE_PAIRS = [
    "EUR/USD", "GBP/USD", "USD/JPY", "USD/CHF", "USD/CAD", "AUD/USD",
    "NZD/USD", "EUR/GBP", "EUR/JPY", "EUR/CHF", "GBP/JPY", "GBP/AUD",
    "AUD/JPY", "AUD/CHF", "AUD/CAD", "CAD/JPY", "CAD/CHF", "CHF/JPY",
]

def smma(s, p):
    return s.ewm(alpha=1 / p, adjust=False).mean()

def rsi_series(close, p=14):
    d = close.diff()
    g = smma(d.clip(lower=0), p)
    l = smma((-d.clip(upper=0)), p)
    rs = g / l.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)

def scan_df(df, lookback=20):
    if df is None or len(df) < 35:
        return None
    df = df.copy()
    med = (df["high"] + df["low"]) / 2
    jaw = smma(med, 13).shift(8)
    teeth = smma(med, 8).shift(5)
    lips = smma(med, 5).shift(3)
    ema9 = df["close"].ewm(span=9, adjust=False).mean()
    ema21 = df["close"].ewm(span=21, adjust=False).mean()
    rsi = rsi_series(df["close"], 14)

    sup = df["low"].rolling(lookback, min_periods=1).min().shift(1).iloc[-1]
    res = df["high"].rolling(lookback, min_periods=1).max().shift(1).iloc[-1]

    c, cp = df["close"].iloc[-1], df["close"].iloc[-2]
    e9, e9p = ema9.iloc[-1], ema9.iloc[-2]
    e21, e21p = ema21.iloc[-1], ema21.iloc[-2]
    l, t, j = lips.iloc[-1], teeth.iloc[-1], jaw.iloc[-1]
    r = rsi.iloc[-1]

    if pd.isna(j) or pd.isna(sup) or pd.isna(res):
        return None

    # Bouji ki konfime direksyon + filtè S/R
    bull_candle = c > cp and (e9 > e21 or (e9 > e21 and e9p <= e21p))
    bear_candle = c < cp and (e9 < e21 or (e9 < e21 and e9p >= e21p))

    if bull_candle and (l > t > j) and (r < 70) and (c < res * 0.998):
        sig = "BUY"
    elif bear_candle and (l < t < j) and (r > 30) and (c > sup * 1.002):
        sig = "SELL"
    else:
        return None

    return {"sig": sig, "price": float(c), "rsi": float(r), "sup": float(sup), "res": float(res)}

@st.cache_data(ttl=120)
def fetch_live(pair, tf):
    sym = pair.replace("/", "") + "=X"
    period_map = {"5m": "5d", "15m": "7d", "1h": "30d", "4h": "60d", "1d": "1y"}
    raw = yf.download(sym, period=period_map[tf], interval=tf, progress=False)
    if raw.empty:
        return None
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    return raw.rename(columns={"High": "high", "Low": "low", "Close": "close"})[["high", "low", "close"]].dropna()

st.markdown("### 🎯 Scanner Bouji Otomatik")

c1, c2, c3 = st.columns([2, 1, 1])
tf = c1.selectbox("Interval", ["5m", "15m", "1h", "4h", "1d"], index=1)
lookback = c2.selectbox("S/R", [15, 20, 30, 50], index=1)
auto = c3.checkbox("Auto", value=False)

if st.button("🔍 Eskane Kounye a", use_container_width=True) or auto:
    hits = []
    for p in LIVE_PAIRS:
        df = fetch_live(p, tf)
        out = scan_df(df, lookback=lookback)
        if out:
            hits.append({"pair": p, **out})

    if not hits:
        st.warning("Okenn pè pa bon kounye a — pa gen siyal BUY/SELL ki pwòp.")
    else:
        for h in hits:
            badge = f'<span class="tag-buy">BUY</span>' if h["sig"] == "BUY" else f'<span class="tag-sell">SELL</span>'
            st.markdown(f"""
            <div class="row-card">
              <div>
                <div style="font-size:18px;font-weight:700;">{h['pair']}</div>
                <div class="muted">Pri {h['price']:.5f} · RSI {h['rsi']:.1f} · S {h['sup']:.5f} · R {h['res']:.5f}</div>
              </div>
              {badge}
            </div>
            """, unsafe_allow_html=True)

with st.expander("OTC (CSV sèlman)"):
    up = st.file_uploader("Chaje CSV (high, low, close)", type=["csv"])
    if up is not None:
        odf = pd.read_csv(up)
        odf.columns = [c.lower() for c in odf.columns]
        res_otc = scan_df(odf, lookback=lookback)
        if res_otc:
            st.success(f"OTC: {res_otc['sig']} @ {res_otc['price']:.5f}")
        else:
            st.info("OTC pa gen siyal klè.")

if auto:
    st.caption("Mòd Auto aktif (chak ~60s lè w rafrechi oswa re-ekzekite).")
    import time
    time.sleep(60)
    st.rerun()
  
