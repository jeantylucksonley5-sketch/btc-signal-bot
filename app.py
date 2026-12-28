import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import warnings

warnings.filterwarnings("ignore")
st.set_page_config(page_title="SONLEY AI SIGNAL PRO", layout="centered")

st.markdown("""
<style>
  .stApp {
    background: radial-gradient(circle at top, #072219 0%, #05080d 55%, #030407 100%);
    color: #eef7f2;
  }
  .top-banner {
    background: linear-gradient(135deg, rgba(0,230,118,0.16), rgba(9,18,28,0.92));
    border: 1px solid rgba(0,230,118,0.45);
    border-radius: 18px;
    padding: 16px 18px;
    margin-bottom: 14px;
    box-shadow: 0 12px 32px rgba(0,230,118,0.12);
  }
  .neon-title {
    font-size: 22px;
    font-weight: 900;
    letter-spacing: 0.6px;
    color: #39ff9c;
    margin: 0;
  }
  .neon-sub {
    color: #9ec4b2;
    font-size: 13px;
    margin-top: 4px;
  }
  .stats-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin: 12px 0 16px 0;
  }
  .stat-box {
    background: rgba(10, 24, 20, 0.88);
    border: 1px solid rgba(57, 255, 156, 0.28);
    border-radius: 14px;
    padding: 12px;
    text-align: center;
  }
  .stat-num { font-size: 22px; font-weight: 900; color: #39ff9c; }
  .stat-num.loss { color: #ff5c77; }
  .stat-num.gold { color: #ffd166; }
  .stat-lbl { font-size: 11px; color: #9ab5a8; text-transform: uppercase; letter-spacing: 0.5px; }

  .pair-card {
    background: linear-gradient(180deg, rgba(12,26,22,0.95), rgba(7,12,18,0.96));
    border: 1px solid rgba(57,255,156,0.22);
    border-radius: 16px;
    padding: 14px 16px;
    margin-bottom: 10px;
  }
  .pair-card.active-buy {
    border-color: #00ff88;
    box-shadow: 0 0 18px rgba(0,255,136,0.16);
  }
  .pair-card.active-sell {
    border-color: #ff5252;
    box-shadow: 0 0 18px rgba(255,82,82,0.14);
  }
  .row-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
  }
  .pair-name { font-size: 17px; font-weight: 800; color: #ffffff; }
  .pair-meta { font-size: 12px; color: #9bb7a9; margin-top: 4px; }
  .badge-buy {
    background: #00ff88; color: #04130b; font-weight: 900;
    padding: 6px 14px; border-radius: 999px; font-size: 12px;
  }
  .badge-sell {
    background: #ff4d6d; color: #ffffff; font-weight: 900;
    padding: 6px 14px; border-radius: 999px; font-size: 12px;
  }
  .badge-wait {
    background: rgba(255,255,255,0.07); color: #9eb3a9; border: 1px solid rgba(255,255,255,0.14);
    font-weight: 700; padding: 6px 12px; border-radius: 999px; font-size: 12px;
  }
  .stButton > button {
    background: linear-gradient(90deg, #00e676, #00b862) !important;
    color: #04130b !important;
    font-weight: 900 !important;
    border: none !important;
    border-radius: 12px !important;
  }
</style>
""", unsafe_allow_html=True)

ALL_PAIRS = [
    "EUR/USD", "GBP/USD", "USD/JPY", "USD/CHF", "USD/CAD", "AUD/USD",
    "NZD/USD", "EUR/GBP", "EUR/JPY", "EUR/CHF", "GBP/JPY", "GBP/AUD",
    "AUD/JPY", "AUD/CHF", "AUD/CAD", "CAD/JPY", "CAD/CHF", "CHF/JPY",
    "BTC-USD", "ETH-USD", "SOL-USD",
]

def smma(s, p):
    return s.ewm(alpha=1 / p, adjust=False).mean()

def rsi_series(close, p=14):
    d = close.diff()
    g = smma(d.clip(lower=0), p)
    l = smma((-d.clip(upper=0)), p)
    rs = g / l.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)

def to_yf_symbol(pair: str) -> str:
    if "-USD" in pair:
        return pair
    return pair.replace("/", "") + "=X"

@st.cache_data(ttl=120)
def fetch_pair_df(pair: str, tf: str):
    sym = to_yf_symbol(pair)
    period_map = {"5m": "5d", "15m": "7d", "1h": "30d", "4h": "60d", "1d": "1y"}
    raw = yf.download(sym, period=period_map[tf], interval=tf, progress=False)
    if raw is None or raw.empty:
        return None
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    cols = {c.lower(): c for c in raw.columns}
    if not {"high", "low", "close"}.issubset(cols.keys()):
        return None
    out = pd.DataFrame({
        "high": raw[cols["high"]],
        "low": raw[cols["low"]],
        "close": raw[cols["close"]],
    }).dropna()
    return out if len(out) >= 35 else None

def analyze_pair(df: pd.DataFrame, lookback: int = 20, horizon: int = 3):
    df = df.copy()
    med = (df["high"] + df["low"]) / 2
    jaw = smma(med, 13).shift(8)
    teeth = smma(med, 8).shift(5)
    lips = smma(med, 5).shift(3)
    ema9 = df["close"].ewm(span=9, adjust=False).mean()
    ema21 = df["close"].ewm(span=21, adjust=False).mean()
    rsi = rsi_series(df["close"], 14)

    sup = df["low"].rolling(lookback, min_periods=1).min().shift(1)
    res = df["high"].rolling(lookback, min_periods=1).max().shift(1)

    wins, losses = 0, 0
    for i in range(10, len(df) - horizon):
        if pd.isna(jaw.iloc[i]) or pd.isna(sup.iloc[i]) or pd.isna(res.iloc[i]):
            continue
        c = df["close"].iloc[i]
        cp = df["close"].iloc[i - 1]
        bull_ok = (c > cp) and (ema9.iloc[i] > ema21.iloc[i]) and (lips.iloc[i] > teeth.iloc[i] > jaw.iloc[i]) and (rsi.iloc[i] < 70) and (c < res.iloc[i] * 0.998)
        bear_ok = (c < cp) and (ema9.iloc[i] < ema21.iloc[i]) and (lips.iloc[i] < teeth.iloc[i] < jaw.iloc[i]) and (rsi.iloc[i] > 30) and (c > sup.iloc[i] * 1.002)

        future_c = df["close"].iloc[i + horizon]
        if bull_ok:
            if future_c > c:
                wins += 1
            else:
                losses += 1
        elif bear_ok:
            if future_c < c:
                wins += 1
            else:
                losses += 1

    total_hist = wins + losses
    ai_score = round((wins / total_hist) * 100, 1) if total_hist > 0 else 50.0

    i = len(df) - 1
    c, cp = df["close"].iloc[i], df["close"].iloc[i - 1]
    s_val, r_val = sup.iloc[i], res.iloc[i]
    bull_now = (not pd.isna(jaw.iloc[i])) and (c > cp) and (ema9.iloc[i] > ema21.iloc[i]) and (lips.iloc[i] > teeth.iloc[i] > jaw.iloc[i]) and (rsi.iloc[i] < 70) and (c < r_val * 0.998)
    bear_now = (not pd.isna(jaw.iloc[i])) and (c < cp) and (ema9.iloc[i] < ema21.iloc[i]) and (lips.iloc[i] < teeth.iloc[i] < jaw.iloc[i]) and (rsi.iloc[i] > 30) and (c > s_val * 1.002)

    if bull_now:
        signal = "BUY"
    elif bear_now:
        signal = "SELL"
    else:
        signal = "WAIT"

    return {
        "signal": signal,
        "price": float(c),
        "rsi": float(rsi.iloc[i]),
        "sup": float(s_val) if pd.notna(s_val) else float(c),
        "res": float(r_val) if pd.notna(r_val) else float(c),
        "wins": wins,
        "losses": losses,
        "ai_score": ai_score,
    }

st.markdown("""
<div class="top-banner">
  <div class="neon-title">⚡ SONLEY AI SIGNAL PRO</div>
  <div class="neon-sub">Eskanè bouji · Tout pè vizib · Pèfòmans istorik AI (pa garanti lavni)</div>
</div>
""", unsafe_allow_html=True)

c1, c2, c3 = st.columns([2, 1, 1])
tf = c1.selectbox("Interval", ["5m", "15m", "1h", "4h", "1d"], index=1)
lookback = c2.selectbox("S/R", [15, 20, 30, 50], index=1)
only_signals = c3.checkbox("Siyal sèlman", value=False)

if st.button("🚀 Eskane Tout Pè Yo", use_container_width=True):
    st.cache_data.clear()

results = []
for pair in ALL_PAIRS:
    df = fetch_pair_df(pair, tf)
    if df is not None:
        info = analyze_pair(df, lookback=lookback, horizon=3)
        results.append({"pair": pair, **info})

total_wins = sum(r["wins"] for r in results)
total_losses = sum(r["losses"] for r in results)
total_trades = total_wins + total_losses
win_rate = round((total_wins / total_trades) * 100, 1) if total_trades > 0 else 0.0

st.markdown(f"""
<div class="stats-grid">
  <div class="stat-box"><div class="stat-num">{total_wins}</div><div class="stat-lbl">Pase (Hist.)</div></div>
  <div class="stat-box"><div class="stat-num loss">{total_losses}</div><div class="stat-lbl">Pèdi (Hist.)</div></div>
  <div class="stat-box"><div class="stat-num gold">{win_rate}%</div><div class="stat-lbl">AI Score</div></div>
</div>
""", unsafe_allow_html=True)

shown = [r for r in results if r["signal"] in ("BUY", "SELL")] if only_signals else results
shown.sort(key=lambda x: (0 if x["signal"] in ("BUY", "SELL") else 1, -x["ai_score"]))

if not shown:
    st.info("Pa gen siyal BUY/SELL aktif kounye a. Dekoche « Siyal sèlman » pou w wè tout pè yo.")
else:
    for r in shown:
        sig = r["signal"]
        card_cls = "active-buy" if sig == "BUY" else ("active-sell" if sig == "SELL" else "")
        badge = (
            '<span class="badge-buy">BUY</span>' if sig == "BUY"
            else ('<span class="badge-sell">SELL</span>' if sig == "SELL" else '<span class="badge-wait">WAIT</span>')
        )
        st.markdown(f"""
        <div class="pair-card {card_cls}">
          <div class="row-top">
            <div>
              <div class="pair-name">{r['pair']}</div>
              <div class="pair-meta">Pri {r['price']:.5f} · RSI {r['rsi']:.1f} · S {r['sup']:.5f} · R {r['res']:.5f} · AI {r['ai_score']}% ({r['wins']}W/{r['losses']}L)</div>
            </div>
            {badge}
          </div>
        </div>
        """, unsafe_allow_html=True)
        
