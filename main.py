
import os, sys, pathlib
import streamlit as st
import pandas as pd
import numpy as np

BASE_DIR = pathlib.Path(__file__).resolve().parent

@st.cache_data(ttl=3600)
def load_history(symbol: str) -> pd.DataFrame:
    # Try Yahoo first
    try:
        import yfinance as yf
        df = yf.Ticker(symbol).history(period="9mo", interval="1d", auto_adjust=False)
        if df is not None and not df.empty:
            df = df.reset_index().rename(columns=str.title)
            return df[["Date","Open","High","Low","Close","Volume"]]
    except Exception:
        pass
    # Fallback to local CSV
    csv_path = BASE_DIR / "data" / "demo" / f"{symbol.lower()}_demo.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        return df[["Date","Open","High","Low","Close","Volume"]]
    return pd.DataFrame()

def atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    high, low, close = df["High"], df["Low"], df["Close"]
    prev_close = close.shift(1)
    tr = np.maximum(high - low, np.maximum((high - prev_close).abs(), (low - prev_close).abs()))
    w = min(window, max(5, len(df)//2))
    return tr.rolling(w).mean().fillna(tr.ewm(span=w, adjust=False).mean())

def price_landmarks(df: pd.DataFrame) -> pd.DataFrame:
    # Внутренне считаем как классические уровни, но UI названия другие
    h1, l1, c1 = df["High"].shift(1), df["Low"].shift(1), df["Close"].shift(1)
    key_mark = (h1 + l1 + c1) / 3.0     # бывш. pivot
    upper_zone = 2*key_mark - l1        # бывш. R1
    lower_zone = 2*key_mark - h1        # бывш. S1
    return pd.DataFrame({"key_mark":key_mark, "upper_zone":upper_zone, "lower_zone":lower_zone})

def compute_signal_levels(df: pd.DataFrame, horizon: str) -> dict:
    if df is None or df.empty:
        raise RuntimeError("Нет данных для анализа")
    df = df.copy()
    df["ATR14"] = atr(df, 14)
    df = pd.concat([df, price_landmarks(df)], axis=1)
    latest = df.iloc[-1]

    px = float(latest["Close"])
    a  = float(latest["ATR14"] or 0.0)
    KM = float(latest["key_mark"] or px)     # ключевая отметка
    UZ = float(latest["upper_zone"] or px)   # верхняя зона сопротивления
    LZ = float(latest["lower_zone"] or px)   # нижняя зона спроса

    # horizon presets
    if horizon == "Краткосрок":
        scale = 2.0; tp_mult1, tp_mult2, sl_mult = 0.5, 1.0, 0.8
    elif horizon == "Долгосрок":
        scale = 3.5; tp_mult1, tp_mult2, sl_mult = 0.8, 1.8, 1.2
    else:  # Среднесрок
        scale = 2.8; tp_mult1, tp_mult2, sl_mult = 0.6, 1.4, 1.0

    # score: позиция цены относительно ключевой отметки, нормированная на ATR
    score = 0.5 if a <= 0 else max(0.0, min(1.0, 0.5 + (px - KM) / (scale * a)))
    action = "BUY" if score >= 0.6 else ("SHORT" if score <= 0.4 else "WAIT")

    if action == "BUY":
        entry = px
        tp1 = max(px + tp_mult1*a, UZ)
        tp2 = max(px + tp_mult2*a, KM + (UZ - KM)*1.5)
        sl  = px - sl_mult*a
    elif action == "SHORT":
        entry = px
        tp1 = min(px - tp_mult1*a, LZ)
        tp2 = min(px - tp_mult2*a, KM - (KM - LZ)*1.5)
        sl  = px + sl_mult*a
    else:
        entry = px
        tp1 = px + (tp_mult1+0.2)*a
        tp2 = px + (tp_mult2+0.4)*a
        sl  = px - (sl_mult-0.2)*a

    return {
        "price": round(px,2), "atr": round(a,2),
        "key_mark": round(KM,2), "upper_zone": round(UZ,2), "lower_zone": round(LZ,2),
        "action": action, "confidence": round(float(score),2),
        "entry": round(entry,2), "tp1": round(tp1,2), "tp2": round(tp2,2), "sl": round(sl,2)
    }

def human_note(symbol: str, horizon: str, c: dict) -> str:
    side = "покупку" if c["action"] == "BUY" else ("шорт" if c["action"] == "SHORT" else "ожидание")
    bias = "выше" if c["price"] >= c["key_mark"] else "ниже"
    tone = (
        "сбалансированный риск/потенциал" if 0.45 <= c["confidence"] <= 0.55 else
        "повышенная уверенность" if c["confidence"] > 0.55 else
        "консервативный сценарий"
    )
    horizon_note = {
        "Краткосрок": "фокус 3–10 торговых дней",
        "Среднесрок": "горизонт 3–8 недель",
        "Долгосрок": "горизонт 1–3 месяца"
    }[horizon]
    return (
        f"Для {symbol} цена {bias} ключевой ценовой отметки, что даёт сигнал на {side}. "
        f"Текущая волатильность (ATR≈{c['atr']}) учтена в уровнях; {tone}. "
        f"План: вход {c['entry']} • стоп {c['sl']} • цели {c['tp1']} / {c['tp2']}. "
        f"Контекст: {horizon_note}. Следим за реакцией в диапазоне {c['lower_zone']}–{c['upper_zone']}."
    )

# ===== UI =====
st.set_page_config(page_title="AI Signals — Investor Demo (No Pivot Wording)", layout="wide")
st.title("AI Signals — Investor Demo")
st.caption("Демо: цветные сигналы, уровни и разбор. Без упоминания pivot — нейтральные формулировки.")

default_tickers = "QQQ,AAPL,MSFT,NVDA"
tickers = st.text_input("Tickers", value=default_tickers).upper()
tickers_list = [t.strip() for t in tickers.split(",") if t.strip()]
horizon = st.selectbox("Горизонт", ["Краткосрок", "Среднесрок", "Долгосрок"], index=1)
selected = st.selectbox("Тикер", tickers_list, index=0)

colA, colB = st.columns([1,2])
with colA:
    if st.button("Сгенерировать сигнал"):
        try:
            levels = compute_signal_levels(load_history(selected), horizon)
            st.session_state["levels"] = levels
            st.session_state["horizon"] = horizon
        except Exception as e:
            st.error(str(e))

with colB:
    c = st.session_state.get("levels")
    hz = st.session_state.get("horizon", horizon)
    if c:
        st.subheader(f"{selected} — {hz}")
        color = "#16a34a" if c["action"]=="BUY" else ("#dc2626" if c["action"]=="SHORT" else "#6b7280")
        st.markdown(f"<div style='display:inline-block;padding:6px 10px;border-radius:8px;background:{color};color:white;font-weight:600'>{c['action']}</div>", unsafe_allow_html=True)
        st.write(" ")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Entry", c["entry"])
        m2.metric("TP1", c["tp1"])
        m3.metric("TP2", c["tp2"])
        m4.metric("SL", c["sl"])
        d1, d2, d3 = st.columns(3)
        d1.metric("Ключевая отметка", c["key_mark"])
        d2.metric("Верхняя зона сопротивления", c["upper_zone"])
        d3.metric("Нижняя зона спроса", c["lower_zone"])
        st.metric("Confidence", c["confidence"])
        st.write(human_note(selected, hz, c))
        with st.expander("Последние строки данных"):
            st.dataframe(load_history(selected).tail(12))
    else:
        st.info("Нажмите «Сгенерировать сигнал».")
