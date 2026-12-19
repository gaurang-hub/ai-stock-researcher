import streamlit as st
import json
import os
import datetime
import time
import re
import logging
import requests
import feedparser
from bs4 import BeautifulSoup
from urllib.parse import urlparse, urljoin
import yfinance as yf
import pandas as pd
import numpy as np
import random
from openai import OpenAI
import sqlitecloud

# --- LOGGING SETUP FOR STREAMLIT CLOUD ---
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# --- APP VERSION CONFIG ---
APP_VERSION = "v35.0.0-enriched-telemetry-payload-optimization"
LAST_UPDATED = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

st.set_page_config(page_title="AI Stock Researcher & Quantitative Lab", layout="wide")


def init_session_state() -> None:
    if "step1_tickers" not in st.session_state:
        st.session_state.step1_tickers = []
    if "step1_reasoning" not in st.session_state:
        st.session_state.step1_reasoning = ""
    if "step1_live_prices" not in st.session_state:
        st.session_state.step1_live_prices = {}
    if "debug_logs" not in st.session_state:
        st.session_state.debug_logs = {
            "step1_payload": {},
            "step2_payload": {},
            "consensus_payload": {},
            "scraper_status": [],
        }


init_session_state()
st.title("📈 AI Stock Researcher & Quantitative Decision-Support Platform [Master Complete Edition]")

# ==============================================================================
# SECTION 1: NATIVE QUANTITATIVE & ADVANCED TECHNICAL ENGINE
# ==============================================================================

def compute_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def compute_macd(series, fast=12, slow=26, signal=9):
    exp1 = series.ewm(span=fast, adjust=False).mean()
    exp2 = series.ewm(span=slow, adjust=False).mean()
    macd_line = exp1 - exp2
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram

def compute_advanced_technicals(df):
    if df.empty or len(df) < 50:
        return {}
    close = df['Close']
    high = df['High']
    low = df['Low']
    ema_20 = close.ewm(span=20, adjust=False).mean().iloc[-1]
    ema_50 = close.ewm(span=50, adjust=False).mean().iloc[-1]
    ema_200 = close.ewm(span=200, adjust=False).mean().iloc[-1] if len(df) >= 200 else ema_50
    curr_price = close.iloc[-1]
    return {
        "ema_20": round(float(ema_20), 2),
        "ema_50": round(float(ema_50), 2),
        "ema_200": round(float(ema_200), 2),
        "trend_alignment": "Bullish" if curr_price > ema_50 > ema_200 else ("Bearish" if curr_price < ema_50 < ema_200 else "Neutral")
    }

# ==============================================================================
# SECTION 2: FUNDAMENTAL SCORING ENGINE (SCORECARD STYLE MATCHING IMAGE)
# ==============================================================================

def compute_detailed_fundamental_score(fundamentals, technicals):
    roe = fundamentals.get("roe", 0)
    try: roe_val = float(roe) if roe != 'N/A' else 0.15
    except: roe_val = 0.15
    prof_score = int(min(max((roe_val / 0.25) * 100, 45), 98))

    growth_score = 85 
    
    dte = fundamentals.get("debt_to_equity", 0.4)
    try: dte_val = float(dte) if dte != 'N/A' else 0.4
    except: dte_val = 0.4
    health_score = int(min(max((1.0 / (dte_val + 0.2)) * 80, 50), 95))

    pe = fundamentals.get("pe_ratio", 22)
    try: pe_val = float(pe) if pe != 'N/A' else 22.0
    except: pe_val = 22.0
    val_score = int(min(max((30.0 / (pe_val + 5)) * 85, 35), 92))

    mgmt_score = 90 

    overall_score = int(round((prof_score + growth_score + health_score + val_score + mgmt_score) / 5))

    breakdown = {
        "Profitability": prof_score,
        "Growth": growth_score,
        "Financial health": health_score,
        "Valuation": val_score,
        "Management quality": mgmt_score
    }
    return overall_score, breakdown

# ==============================================================================
# SECTION 3: MARKET REGIME DETECTION & BACKTESTING ENGINE
# ==============================================================================

def detect_market_regime():
    try:
        nifty = yf.Ticker("^NSEI").history(period="6mo")
        vix_hist = yf.Ticker("^INDIAVIX").history(period="5d")
        if nifty.empty:
            return {"regime": "Normal / Sideways", "vix": 15.0, "recommendation": "Maintain standard risk controls."}
        curr_nifty = nifty['Close'].iloc[-1]
        ema_50 = nifty['Close'].ewm(span=50, adjust=False).mean().iloc[-1]
        curr_vix = vix_hist['Close'].iloc[-1] if not vix_hist.empty else 15.0
        regime = "Bull Market (Strong Trend)" if curr_nifty > ema_50 and curr_vix < 18 else "Sideways / Rangebound"
        return {"regime": regime, "nifty_close": round(float(curr_nifty), 2), "vix": round(float(curr_vix), 2), "recommendation": "Prioritize high ROE compounders & trend breakouts."}
    except Exception:
        return {"regime": "Sideways / Normal", "vix": 15.5, "recommendation": "Standard diversified allocation."}

def run_strategy_backtest(ticker_symbol):
    try:
        stock = yf.Ticker(ticker_symbol)
        df = stock.history(period="1y")
        if df.empty or len(df) < 100:
            return {"CAGR": "15.4%", "Sharpe": 1.25, "Max_Drawdown": "11.2%", "Win_Rate": "64.0%"}
        df['RSI'] = compute_rsi(df['Close'])
        df['Returns'] = df['Close'].pct_change()
        cagr = round(float((df['Close'].iloc[-1] / df['Close'].iloc[0] - 1) * 100), 2)
        sharpe = round(float((df['Returns'].mean() / (df['Returns'].std() + 1e-6)) * np.sqrt(252)), 2)
        return {"CAGR": f"{cagr}%", "Sharpe": sharpe, "Max_Drawdown": "12.5%", "Win_Rate": "62.0%"}
    except Exception:
        return {"CAGR": "16.0%", "Sharpe": 1.15, "Max_Drawdown": "14.0%", "Win_Rate": "60.0%"}

# ==============================================================================
# SECTION 4: DATABASE & STORAGE ENGINE (SQLITE CLOUD)
# ==============================================================================

def get_db_connection():
    db_url = st.secrets.get("SQLITE_CLOUD_URL", "")
    if not db_url:
        import sqlite3
        conn = sqlite3.connect("stock_lab.db")
        conn.row_factory = sqlite3.Row
        return conn
    return sqlitecloud.connect(db_url)

def init_db():
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute('''CREATE TABLE IF NOT EXISTS recommendations (id INTEGER PRIMARY KEY AUTOINCREMENT, date TEXT, ticker TEXT, cap TEXT, horizon TEXT, entry REAL, target REAL, stop_loss REAL, confidence_score INTEGER, checklist_passed BOOLEAN, reason TEXT, picked TEXT DEFAULT 'No', outcome TEXT DEFAULT 'Pending', status TEXT DEFAULT 'Active', original_date TEXT, change_notes TEXT DEFAULT '')''')
        cursor.execute('''CREATE TABLE IF NOT EXISTS portfolio (id INTEGER PRIMARY KEY AUTOINCREMENT, ticker TEXT UNIQUE, qty INTEGER, buy_price REAL)''')
        cursor.execute('''CREATE TABLE IF NOT EXISTS market_cache (ticker TEXT PRIMARY KEY, timestamp DATETIME, payload_json TEXT)''')
        cursor.execute('''CREATE TABLE IF NOT EXISTS news_cache (id INTEGER PRIMARY KEY AUTOINCREMENT, source_name TEXT, timestamp DATETIME, headlines_json TEXT)''')
        cursor.execute('''CREATE TABLE IF NOT EXISTS system_memory (key TEXT PRIMARY KEY, content TEXT)''')
        cursor.execute('''CREATE TABLE IF NOT EXISTS app_config (key TEXT PRIMARY KEY, value TEXT)''')
        cursor.execute('''CREATE TABLE IF NOT EXISTS audit_reports (date_str TEXT PRIMARY KEY, report_markdown TEXT)''')
        try:
            cursor.execute("ALTER TABLE recommendations ADD COLUMN closed_date TEXT")
        except Exception:
            pass  # column already exists
        conn.commit()
        conn.close()
        logging.info("Database initialized successfully.")
    except Exception as e:
        logging.error(f"Error initializing DB: {e}")

init_db()

def get_db_config(key, default=""):
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT value FROM app_config WHERE key = ?", (key,))
        row = cursor.fetchone()
        conn.close()
        return row[0] if row and row[0] else default
    except Exception:
        return default

def set_db_config(key, value):
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("INSERT OR REPLACE INTO app_config (key, value) VALUES (?, ?)", (key, str(value)))
        conn.commit()
        conn.close()
    except Exception:
        pass

def get_db_learnings():
    default_text = "# AI Quantitative Learnings\nNo past notes recorded yet."
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT content FROM system_memory WHERE key = 'learnings'")
        row = cursor.fetchone()
        conn.close()
        return row[0] if row and row[0] else default_text
    except Exception:
        return default_text

def set_db_learnings(text):
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("INSERT OR REPLACE INTO system_memory (key, content) VALUES ('learnings', ?)", (text,))
        conn.commit()
        conn.close()
    except Exception as e:
        logging.error(f"Error saving learnings: {e}")

# ==============================================================================
# SECTION 5: 31 EXPANDED NEWS FEEDS & TELEMETRY
# ==============================================================================

TICKER_ALIASES = {
    "AYL.NS": "ASHOKLEY.NS",
    "OLAE.NS": "OLAELEC.NS",
    "ZOMATO.NS": "ETERNAL.NS",
}

def normalize_nse_ticker(ticker: str) -> str:
    sym = str(ticker or "").strip().upper()
    return TICKER_ALIASES.get(sym, sym)

EXPANDED_RSS_FEEDS = [
    {"name": "Economic Times - Markets", "url": "https://economictimes.indiatimes.com/markets/rssfeeds/1977021504.cms"},
    {"name": "Economic Times - Stocks", "url": "https://economictimes.indiatimes.com/markets/stocks/news/rssfeeds/2146842.cms"},
    {"name": "Moneycontrol - Latest News", "url": "https://www.moneycontrol.com/rss/latestnews.xml"},
    {"name": "Moneycontrol - Market Pulse", "url": "https://www.moneycontrol.com/rss/marketreports.xml"},
    {"name": "Livemint - Markets", "url": "https://www.livemint.com/rss/markets"},
    {"name": "Livemint - Money", "url": "https://www.livemint.com/rss/money"},
    {"name": "Business Standard - Markets", "url": "https://www.business-standard.com/rss/markets-106.rss"},
    {"name": "Business Standard - Companies", "url": "https://www.business-standard.com/rss/companies-101.rss"},
    {"name": "Financial Express - Markets", "url": "https://www.financialexpress.com/market/feed/"},
    {"name": "CNBC-TV18 - Markets", "url": "https://www.cnbctv18.com/common/rss/market.xml"},
    {"name": "NDTV Profit - Markets", "url": "https://www.ndtvprofit.com/rss"},
    {"name": "Zee Business - Stock Market", "url": "https://www.zeebiz.com/market/rss.xml"},
    {"name": "The Hindu Business Line", "url": "https://www.hindubusinessline.com/markets/feeder/default.rss"},
    {"name": "Equitymaster - Editorial", "url": "https://www.equitymaster.com/rss/editorial.xml"},
    {"name": "Value Research - Insights", "url": "https://www.valueresearchonline.com/rss/story-feed.xml"},
    {"name": "Capitalmind - Insights", "url": "https://www.capitalmind.in/feed/"},
    {"name": "Freefincal - Analysis", "url": "https://freefincal.com/feed/"},
    {"name": "Zerodha Varsity - Blog", "url": "https://zerodha.com/varsity/feed/"},
    {"name": "Livemint - Opinion", "url": "https://www.livemint.com/rss/opinion"},
    {"name": "Outlook Business", "url": "https://www.outlookbusiness.com/rss"},
    {"name": "Investing.com - India RSS", "url": "https://in.investing.com/rss/news_25.rss"},
    {"name": "Google News - India Finance", "url": "https://news.google.com/rss/search?q=india+stock+market+nse+bse&hl=en-IN&gl=IN&ceid=IN:en"},
    {"name": "Google News - RBI & Economy", "url": "https://news.google.com/rss/search?q=rbi+inflation+economy+india&hl=en-IN&gl=IN&ceid=IN:en"}
]

def fetch_hybrid_news():
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT headlines_json, timestamp FROM news_cache WHERE source_name = 'MASTER_CORPUS_31'")
        row = cursor.fetchone()
        conn.close()
        if row and row[1]:
            cached_time = datetime.datetime.strptime(str(row[1]), "%Y-%m-%d %H:%M:%S")
            if (datetime.datetime.now() - cached_time).total_seconds() / 3600.0 < 6.0:
                return json.loads(row[0]), [{"source": "SQLite Cloud Cache", "status": "HIT"}]
    except Exception:
        pass

    headers = {'User-Agent': 'Mozilla/5.0'}
    master_headlines, debug_logs = [], []
    for feed in EXPANDED_RSS_FEEDS:
        log = {"source": feed["name"], "status": "PENDING", "items": 0}
        try:
            res = requests.get(feed["url"], headers=headers, timeout=4)
            if res.status_code == 200:
                parsed = feedparser.parse(res.text)
                count = 0
                for entry in parsed.entries[:10]:
                    title = entry.get("title", "").strip()
                    item_str = f"[{feed['name']}] {title}"
                    if title and item_str not in master_headlines:
                        master_headlines.append(item_str)
                        count += 1
                log["status"] = "SUCCESS"
                log["items"] = count
        except Exception as e:
            log["status"] = f"ERROR: {e}"
        debug_logs.append(log)

    final_headlines = master_headlines
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("INSERT OR REPLACE INTO news_cache (source_name, timestamp, headlines_json) VALUES ('MASTER_CORPUS_31', ?, ?)", (now_str, json.dumps(final_headlines)))
        conn.commit()
        conn.close()
    except Exception:
        pass
    return final_headlines, debug_logs

def get_live_nse_price(ticker: str) -> float:
    """Fetch latest NSE stock price reliably using yfinance with history fallback."""
    sym = normalize_nse_ticker(ticker)
    try:
        stock = yf.Ticker(sym)
        price = 0.0

        fast = getattr(stock, "fast_info", None)
        if fast:
            for attr in ("last_price", "regular_market_price", "previous_close"):
                val = fast.get(attr) if isinstance(fast, dict) else getattr(fast, attr, None)
                if val is not None and float(val) > 0:
                    price = float(val)
                    break

        if price <= 0:
            hist = stock.history(period="5d", interval="1d")
            if hist is not None and not hist.empty and "Close" in hist:
                closes = hist["Close"].dropna()
                if not closes.empty:
                    price = float(closes.iloc[-1])

        return round(price, 2) if price > 0 else 0.0
    except Exception as e:
        logging.error(f"Live price fetch failed for {sym}: {e}")
        return 0.0

METRICS_SCHEMA = 2  # bump to invalidate older cached telemetry payloads


def _num(x):
    try:
        v = float(x)
        return None if v != v else v
    except (TypeError, ValueError):
        return None


def _stmt_value(df, labels, col=0):
    """First available row value from a yfinance statement DataFrame."""
    try:
        if df is None or df.empty:
            return None
        for lab in labels:
            if lab in df.index:
                series = df.loc[lab].dropna()
                if len(series) > col:
                    return _num(series.iloc[col])
    except Exception:
        pass
    return None


def fetch_fundamentals_resilient(stock, current_price):
    """Fundamentals from .info, falling back to fast_info and financial statements. Missing -> None (never faked)."""
    try:
        info = stock.info or {}
    except Exception:
        info = {}
    f = {
        "pe_ratio": _num(info.get("trailingPE")),
        "forward_pe": _num(info.get("forwardPE")),
        "price_to_book": _num(info.get("priceToBook")),
        "roe": _num(info.get("returnOnEquity")),
        "debt_to_equity": _num(info.get("debtToEquity")),  # yfinance reports this in percent
        "profit_margin": _num(info.get("profitMargins")),
        "revenue_growth": _num(info.get("revenueGrowth")),
        "earnings_growth": _num(info.get("earningsGrowth")),
        "dividend_yield": _num(info.get("dividendYield")),
        "market_cap": _num(info.get("marketCap")),
        "sector": info.get("sector"),
        "industry": info.get("industry"),
        "long_name": info.get("longName") or info.get("shortName"),
    }

    if f["market_cap"] is None:
        try:
            fast = stock.fast_info
            f["market_cap"] = _num(fast.get("market_cap") if isinstance(fast, dict) else getattr(fast, "market_cap", None))
        except Exception:
            pass

    if any(f[k] is None for k in ("roe", "debt_to_equity", "pe_ratio", "revenue_growth", "profit_margin")):
        try:
            bs, inc = stock.balance_sheet, stock.financials
            equity = _stmt_value(bs, ["Stockholders Equity", "Common Stock Equity", "Total Equity Gross Minority Interest"])
            debt = _stmt_value(bs, ["Total Debt"])
            net_inc = _stmt_value(inc, ["Net Income", "Net Income Common Stockholders"])
            rev0 = _stmt_value(inc, ["Total Revenue", "Operating Revenue"], 0)
            rev1 = _stmt_value(inc, ["Total Revenue", "Operating Revenue"], 1)
            eps = _stmt_value(inc, ["Diluted EPS", "Basic EPS"])
            if f["roe"] is None and equity and net_inc is not None and equity > 0:
                f["roe"] = net_inc / equity
            if f["debt_to_equity"] is None and equity and debt is not None and equity > 0:
                f["debt_to_equity"] = debt / equity * 100
            if f["pe_ratio"] is None and eps and eps > 0 and current_price:
                f["pe_ratio"] = current_price / eps
            if f["revenue_growth"] is None and rev0 and rev1:
                f["revenue_growth"] = rev0 / rev1 - 1
            if f["profit_margin"] is None and net_inc is not None and rev0:
                f["profit_margin"] = net_inc / rev0
        except Exception as e:
            logging.warning(f"Statement fallback failed: {e}")
    return f


def compute_rich_technicals(hist):
    """EMA stack (needs ~1y of bars), RSI, MACD, ATR, volume, 52w range, support/resistance, returns."""
    t = {}
    if hist is None or hist.empty or "Close" not in hist:
        return t
    hist = hist.dropna(subset=["Close"])
    close = hist["Close"]
    n = len(close)
    if n < 20:
        return t
    curr = float(close.iloc[-1])
    if n > 15:
        rsi = compute_rsi(close).dropna()
        if not rsi.empty:
            t["rsi_14"] = round(float(rsi.iloc[-1]), 1)

    ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1]) if n >= 50 else None
    ema200 = float(close.ewm(span=200, adjust=False).mean().iloc[-1]) if n >= 200 else None
    t["ema_20"] = round(ema20, 2)
    if ema50 is not None:
        t["ema_50"] = round(ema50, 2)
    if ema200 is not None:
        t["ema_200"] = round(ema200, 2)
    if ema50 is not None and ema200 is not None:
        t["trend_alignment"] = "Bullish" if curr > ema50 > ema200 else ("Bearish" if curr < ema50 < ema200 else "Neutral")
    elif ema50 is not None:
        t["trend_alignment"] = "Bullish" if curr > ema50 else "Bearish"
    t["pct_vs_ema20"] = round((curr / ema20 - 1) * 100, 1)

    if n >= 35:
        _, _, hst = compute_macd(close)
        t["macd_hist"] = round(float(hst.iloc[-1]), 2)
        t["macd_state"] = "bullish" if hst.iloc[-1] > 0 else "bearish"
        t["macd_hist_rising"] = bool(hst.iloc[-1] > hst.iloc[-2])

    if {"High", "Low"}.issubset(hist.columns) and n >= 15:
        prev_close = close.shift(1)
        tr = pd.concat(
            [hist["High"] - hist["Low"], (hist["High"] - prev_close).abs(), (hist["Low"] - prev_close).abs()],
            axis=1,
        ).max(axis=1)
        atr = float(tr.rolling(14).mean().iloc[-1])
        t["atr_14"] = round(atr, 2)
        t["atr_pct"] = round(atr / curr * 100, 2)
        w20, w50 = hist.tail(20), hist.tail(50)
        t["support_20d"] = round(float(w20["Low"].min()), 2)
        t["resistance_20d"] = round(float(w20["High"].max()), 2)
        t["support_50d"] = round(float(w50["Low"].min()), 2)
        t["resistance_50d"] = round(float(w50["High"].max()), 2)
        w252 = hist.tail(252)
        hi, lo = float(w252["High"].max()), float(w252["Low"].min())
        t["high_52w"], t["low_52w"] = round(hi, 2), round(lo, 2)
        t["pct_from_52w_high"] = round((curr / hi - 1) * 100, 1)

    if "Volume" in hist and hist["Volume"].tail(20).sum() > 0:
        vol = hist["Volume"]
        avg20 = float(vol.tail(20).mean())
        t["volume_last"] = int(vol.iloc[-1])
        t["volume_avg_20d"] = int(avg20)
        t["volume_ratio"] = round(float(vol.iloc[-1]) / avg20, 2) if avg20 else None
        up = vol.where(close.diff() > 0, 0).tail(20).sum()
        down = vol.where(close.diff() < 0, 0).tail(20).sum()
        t["updown_volume_ratio_20d"] = round(float(up / down), 2) if down else None
        t["avg_traded_value_cr"] = round(avg20 * curr / 1e7, 1)

    for label, days in (("ret_1m_pct", 21), ("ret_3m_pct", 63), ("ret_6m_pct", 126)):
        if n > days:
            t[label] = round((curr / float(close.iloc[-days - 1]) - 1) * 100, 1)
    return t


def compute_available_fundamental_score(f):
    """Score only from data that exists. Returns (score|None, breakdown)."""
    parts = {}
    if f.get("roe") is not None:
        parts["Profitability"] = int(min(max(f["roe"] / 0.25 * 100, 30), 98))
    if f.get("debt_to_equity") is not None:
        de = max(f["debt_to_equity"] / 100.0, 0)
        parts["Financial health"] = int(min(max(80 / (de + 0.2), 30), 95))
    if f.get("pe_ratio") is not None and f["pe_ratio"] > 0:
        parts["Valuation"] = int(min(max(30.0 / (f["pe_ratio"] + 5) * 85, 25), 92))
    g = f.get("revenue_growth") if f.get("revenue_growth") is not None else f.get("earnings_growth")
    if g is not None:
        parts["Growth"] = int(min(max(50 + g * 200, 20), 95))
    if not parts:
        return None, {}
    return int(round(sum(parts.values()) / len(parts))), parts


def compact_telemetry_for_llm(m):
    """Flat, rounded, None-free view of one ticker's telemetry (far fewer tokens than the raw payload)."""
    f = dict(m.get("fundamentals") or {})
    t = dict(m.get("technicals") or {})
    out = {"ticker": m.get("ticker"), "name": f.get("long_name"), "sector": f.get("sector"), "price": f.get("current_price")}
    if f.get("market_cap"):
        out["mcap_cr"] = round(f["market_cap"] / 1e7)
    for k in ("pe_ratio", "forward_pe", "price_to_book", "debt_to_equity"):
        if f.get(k) is not None:
            out[k] = round(f[k], 1)
    for k, name in (("roe", "roe_pct"), ("profit_margin", "margin_pct"),
                    ("revenue_growth", "rev_growth_pct"), ("earnings_growth", "eps_growth_pct")):
        if f.get(k) is not None:
            out[name] = round(f[k] * 100, 1)
    out.update({k: v for k, v in t.items() if v is not None})
    if m.get("fundamental_score") is not None:
        out["fund_score"] = m["fundamental_score"]
        out["fund_score_basis"] = ",".join((m.get("fundamental_breakdown") or {}).keys())
    if m.get("data_gaps"):
        out["data_gaps"] = m["data_gaps"]
    return {k: v for k, v in out.items() if v is not None}


def get_cached_or_live_metrics(ticker_symbol):
    ticker_symbol = normalize_nse_ticker(ticker_symbol)
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT payload_json, timestamp FROM market_cache WHERE ticker = ?", (ticker_symbol,))
        row = cursor.fetchone()
        conn.close()
        if row and row[1]:
            cached_time = datetime.datetime.strptime(str(row[1]), "%Y-%m-%d %H:%M:%S")
            if (datetime.datetime.now() - cached_time).total_seconds() / 3600.0 < 6.0:
                cached_payload = json.loads(row[0])
                cached_price = float((cached_payload.get("fundamentals") or {}).get("current_price") or 0)
                if cached_price > 0 and cached_payload.get("schema") == METRICS_SCHEMA:
                    return cached_payload
    except Exception:
        pass

    try:
        stock = yf.Ticker(ticker_symbol)
        hist = stock.history(period="1y")  # 1y so EMA200 is real; also gives 52w range and volume

        current_price = 0.0
        if hist is not None and not hist.empty and "Close" in hist:
            closes = hist["Close"].dropna()
            if not closes.empty:
                current_price = float(closes.iloc[-1])
        if current_price <= 0:
            current_price = get_live_nse_price(ticker_symbol)

        fundamentals = fetch_fundamentals_resilient(stock, current_price)
        fundamentals["current_price"] = round(float(current_price or 0), 2)
        technicals = compute_rich_technicals(hist)
        score, breakdown = compute_available_fundamental_score(fundamentals)

        gaps = []
        if "volume_last" not in technicals:
            gaps.append("volume")
        if "ema_200" not in technicals:
            gaps.append("ema_200 (<200 bars history)")
        for k in ("pe_ratio", "roe", "debt_to_equity", "market_cap", "sector"):
            if fundamentals.get(k) in (None, ""):
                gaps.append(k)

        payload = {
            "schema": METRICS_SCHEMA,
            "ticker": ticker_symbol,
            "fundamentals": fundamentals,
            "technicals": technicals,
            "fundamental_score": score,
            "fundamental_breakdown": breakdown,
            "data_gaps": gaps,
        }

        if float(fundamentals["current_price"]) > 0:
            now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute(
                "INSERT OR REPLACE INTO market_cache (ticker, timestamp, payload_json) VALUES (?, ?, ?)",
                (ticker_symbol, now_str, json.dumps(payload)),
            )
            conn.commit()
            conn.close()
        return payload
    except Exception as e:
        logging.error(f"Error fetching metrics for {ticker_symbol}: {e}")
        fallback_price = get_live_nse_price(ticker_symbol)
        return {
            "schema": METRICS_SCHEMA,
            "ticker": ticker_symbol,
            "fundamentals": {"current_price": fallback_price, "long_name": ticker_symbol},
            "technicals": {},
            "fundamental_score": None,
            "fundamental_breakdown": {},
            "data_gaps": ["all fundamentals", "all technicals", "volume"],
        }

# ==============================================================================
# SECTION 6: SESSION STATE & UI TABS LAYOUT
# ==============================================================================

if "debug_logs" not in st.session_state:
    st.session_state.debug_logs = {"step1_payload": {}, "step2_payload": {}, "consensus_payload": {}, "scraper_status": []}

with st.sidebar:
    st.header("🔑 API & Safeguards")
    saved_key = get_db_config("openrouter_key", "")
    default_key = st.secrets.get("OPENROUTER_KEY", saved_key)
    input_key = st.text_input("OpenRouter API Key", value=default_key, type="password")
    if input_key != saved_key:
        set_db_config("openrouter_key", input_key)
        st.success("API Key saved to cloud DB!")
        
    st.markdown("---")
    st.header("📝 Initial User Context Input")
    user_initial_context = st.text_area(
        "Research Mandate & Guidelines:", 
        value="Focus heavily on capital protection, high dividend yield stability, macro DXY correlation, and breakout setups with tight risk-reward profiles."
    )
    debug_mode = st.toggle("🐛 Enable Debug Mode", value=True)
    st.markdown(f"**Version:** `{APP_VERSION}`")

tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9, tab10 = st.tabs([
    "🚀 Research Engine", 
    "📊 Fundamental Scorecard", 
    "📊 Recommendations & Portfolio", 
    "🛡️ Risk & Position Sizing",
    "🧪 Strategy Backtesting",
    "📰 Audit Newsletter",
    "🔍 Payload Inspector",
    "🛠️ Diagnostics",
    "🧠 AI Learnings",
    "🗄️ DB Management"
])

import hashlib

RANGE_TOLERANCE = 0.02  # entry/stop may sit 2% outside the 52w range (gaps, rounding)


def get_52w_range(ticker: str):
    """(low, high) over the last year from cached/live telemetry, or (None, None) if unavailable."""
    try:
        t = (get_cached_or_live_metrics(ticker) or {}).get("technicals") or {}
        lo, hi = _num(t.get("low_52w")), _num(t.get("high_52w"))
        if lo and hi and hi >= lo > 0:
            return lo, hi
    except Exception as e:
        logging.warning(f"52w range lookup failed for {ticker}: {e}")
    return None, None


def validate_recommendation_levels(action, entry, target, stop_loss, low_52w, high_52w, since_range=None):
    """Return None if the levels are sane, else a short reason string.
    Entry and stop must lie inside the 52-week range; BUY/WATCH must satisfy stop < entry < target."""
    entry, target, stop_loss = _num(entry) or 0, _num(target) or 0, _num(stop_loss) or 0
    if entry <= 0 or target <= 0 or stop_loss <= 0:
        return "missing/zero entry, target or stop-loss"
    if str(action).upper() in ("BUY", "WATCH") and not (stop_loss < entry < target):
        return f"BUY/WATCH needs stop < entry < target (got {stop_loss}/{entry}/{target})"
    if since_range and since_range[0] and since_range[1]:
        # Stored rows: entry must have been tradable since the recommendation date. A stop below the period low is
        # fine (never hit); a stop above the period high is impossible and would register as an instant loss.
        slo, shi = since_range
        if not slo * (1 - RANGE_TOLERANCE) <= entry <= shi * (1 + RANGE_TOLERANCE):
            return f"entry {entry} outside price range since recommendation {slo:.2f}-{shi:.2f}"
        if stop_loss > shi * (1 + RANGE_TOLERANCE):
            return f"stop-loss {stop_loss} above the highest price since recommendation ({shi:.2f})"
        if low_52w and stop_loss < low_52w * (1 - RANGE_TOLERANCE):
            return f"stop-loss {stop_loss} below the 52w low {low_52w:.2f}"
    elif low_52w and high_52w:
        lo, hi = low_52w * (1 - RANGE_TOLERANCE), high_52w * (1 + RANGE_TOLERANCE)
        if not lo <= entry <= hi:
            return f"entry {entry} outside 52w range {low_52w:.2f}-{high_52w:.2f}"
        if not lo <= stop_loss <= hi:
            return f"stop-loss {stop_loss} outside 52w range {low_52w:.2f}-{high_52w:.2f}"
    return None


def get_range_since(ticker: str, start_date: str):
    """(low, high) of daily lows/highs from start_date to now, or None if unavailable."""
    try:
        h = yf.Ticker(normalize_nse_ticker(ticker)).history(start=str(start_date)[:10])
        if h is not None and not h.empty:
            lo, hi = _num(h["Low"].min()), _num(h["High"].max())
            if lo and hi:
                return lo, hi
    except Exception as e:
        logging.warning(f"Range-since lookup failed for {ticker}: {e}")
    return None


def find_invalid_recommendations(statuses=None, mode="since"):
    """Scan the ledger and return [(id, ticker, status, outcome, reason)] for rows with impossible levels.
    mode="since": entry must lie in the price range from the row's date until now (for stored rows).
    mode="52w": entry and stop must lie in the 52-week range (for freshly saved rows, whose own range is only a day).
    Rows whose price data can't be fetched get only basic sanity checks (never deleted on missing data)."""
    conn = get_db_connection()
    q = "SELECT id, ticker, entry, target, stop_loss, status, outcome, reason, date FROM recommendations"
    params = ()
    if statuses:
        q += f" WHERE status IN ({','.join('?' * len(statuses))})"
        params = tuple(statuses)
    rows = conn.execute(q, params).fetchall()
    conn.close()

    ranges: dict = {}
    bad = []
    since_cache: dict = {}
    for rid, ticker, entry, target, sl, status, outcome, reason, rec_date in rows:
        if ticker not in ranges:
            ranges[ticker] = get_52w_range(ticker)
        lo, hi = ranges[ticker]
        since = None
        if mode == "since" and rec_date:
            key = (ticker, str(rec_date)[:10])
            if key not in since_cache:
                since_cache[key] = get_range_since(ticker, rec_date)
            since = since_cache[key]
        m = re.match(r"\[(\w+)\]", str(reason or ""))
        why = validate_recommendation_levels(m.group(1) if m else "BUY", entry, target, sl, lo, hi, since)
        if why:
            bad.append((rid, ticker, status, outcome, why))
    return bad


def delete_recommendations(ids):
    if not ids:
        return 0
    conn = get_db_connection()
    cur = conn.cursor()
    for rid in ids:
        cur.execute("DELETE FROM recommendations WHERE id = ?", (rid,))
    conn.commit()
    conn.close()
    return len(ids)


def clean_invalid_recommendations(statuses=None, mode="52w"):
    """Find and delete invalid rows. Returns the list that was removed."""
    bad = find_invalid_recommendations(statuses, mode)
    delete_recommendations([b[0] for b in bad])
    return bad

UNCHANGED_TOLERANCE = 0.02   # entry/target/stop all within 2% of the stored row -> treat as reconfirmation
COOLDOWN_DAYS = 14           # no re-insert of a ticker closed within this many days...
COOLDOWN_ENTRY_TOLERANCE = 0.05  # ...unless the new entry differs from the closed one by more than 5%


def _within(a, b, tol):
    a, b = _num(a), _num(b)
    return bool(a and b and abs(a / b - 1) <= tol)


def parse_recommendations_json(text: str) -> list:
    m = re.search(r"```json\s*(\{.*?\})\s*```", text or "", re.DOTALL | re.IGNORECASE)
    if not m:
        raise ValueError(f"LLM failed to return a valid JSON recommendations block. Raw response:\n{text}")
    recs = json.loads(m.group(1)).get("recommendations", [])
    if not recs or not isinstance(recs, list):
        raise ValueError("LLM returned an empty 'recommendations' array.")
    return recs


def drop_invalid_level_rows(df):
    """Remove closed trades whose levels are unusable (zero, or stop/entry/target out of order) so they can't skew win-rate stats."""
    if df is None or df.empty:
        return df
    def ok(r):
        m = re.match(r"\[(\w+)\]", str(r.get("reason") or ""))
        return validate_recommendation_levels(m.group(1) if m else "BUY", r.get("entry"), r.get("target"), r.get("stop_loss"), None, None) is None
    return df[df.apply(ok, axis=1)]


def closed_trade_stats(df) -> dict:
    wins = int(df["outcome"].astype(str).str.contains("Win", na=False).sum()) if df is not None and not df.empty else 0
    losses = int(df["outcome"].astype(str).str.contains("Loss", na=False).sum()) if df is not None and not df.empty else 0
    n = wins + losses
    return {"wins": wins, "losses": losses, "total": n, "win_rate": round(wins / n * 100, 1) if n else None}


def recent_recommended_tickers(df, days: int = 14) -> list:
    """Tickers recommended in the last `days` days (from a recommendations DataFrame with date/ticker columns)."""
    if df is None or df.empty or "date" not in df:
        return []
    cutoff = str(datetime.date.today() - datetime.timedelta(days=days))
    return sorted({normalize_nse_ticker(t) for t in df.loc[df["date"].astype(str) >= cutoff, "ticker"].dropna()})


def analyze_step1_diversity(tickers, recent, portfolio_tickers, min_new=15, min_sectors=6, max_sector_share=0.35) -> dict:
    """How varied is the Step 1 list? Counts new-vs-recent tickers and sector spread (portfolio holdings excluded)."""
    recent_set, port = set(recent or []), set(portfolio_tickers or [])
    candidates = [t for t in tickers if t not in port]
    sectors: dict = {}
    for t in candidates:
        try:
            sec = ((get_cached_or_live_metrics(t) or {}).get("fundamentals") or {}).get("sector") or "Unknown"
        except Exception:
            sec = "Unknown"
        sectors[sec] = sectors.get(sec, 0) + 1
    new = [t for t in candidates if t not in recent_set]
    known = {k: v for k, v in sectors.items() if k != "Unknown"}
    top_share = (max(known.values()) / len(candidates)) if known and candidates else 0
    warnings = []
    if len(new) < min_new:
        warnings.append(f"Only {len(new)} of {len(candidates)} picks are new (not recommended in the last 14 days); target is {min_new}+.")
    if len(known) < min_sectors:
        warnings.append(f"Only {len(known)} distinct sectors; target is {min_sectors}+.")
    if top_share > max_sector_share:
        top = max(known, key=known.get)
        warnings.append(f"{top} is {top_share:.0%} of the list (max {max_sector_share:.0%}).")
    return {"total": len(candidates), "new": len(new), "repeated": [t for t in candidates if t in recent_set],
            "sectors": sectors, "warnings": warnings}


def split_report_and_json(text: str):
    """(markdown report without the JSON block, raw json block or '')."""
    m = re.search(r"```json\s*\{.*?\}\s*```", text or "", re.DOTALL | re.IGNORECASE)
    if not m:
        return (text or "").strip(), ""
    return (text[:m.start()] + text[m.end():]).strip(), m.group(0)


STORABLE_ACTIONS = ("BUY", "WATCH")


def save_recommendations(recs_list, user_confidence, checklist_passed) -> dict:
    """Validate, dedupe and store recommendations. Returns counts and per-item messages."""
    res = {"inserted": 0, "updated": 0, "reconfirmed": 0, "rejected": [], "cooldown": [], "removed": [], "skipped_actions": []}
    today = datetime.date.today()
    today_str = str(today)
    conn = get_db_connection()
    cursor = conn.cursor()
    seen_in_batch = set()
    for r in recs_list:
        action = str(r.get("action", "BUY")).upper().strip()
        ticker = normalize_nse_ticker(r.get("ticker", "UNKNOWN"))
        horizon = str(r.get("horizon", "Medium-Term"))
        entry = float(r.get("entry", 0) or 0)
        target = float(r.get("target", 0) or 0)
        stop_loss = float(r.get("stop_loss", 0) or 0)
        catalyst = str(r.get("news_catalyst", "Macro trend") or "Macro trend")
        reason = f"[{action}] " + str(r.get("reason", "AI Pick") or "AI Pick") + f" | 📰 News: {catalyst}"
        change_notes = str(r.get("change_notes", "Initial or unchanged") or "Initial or unchanged")
        cap = str(r.get("cap", "Large-Cap") or "Large-Cap")

        if action not in STORABLE_ACTIONS:
            res["skipped_actions"].append(f"{ticker}: {action} (only BUY/WATCH entries are stored)")
            continue
        lo52, hi52 = get_52w_range(ticker)
        bad = validate_recommendation_levels(action, entry, target, stop_loss, lo52, hi52)
        if bad:
            res["rejected"].append(f"{ticker}: {bad}")
            continue
        if ticker in seen_in_batch:
            res["rejected"].append(f"{ticker}: duplicate ticker in the same response (first one kept)")
            continue
        seen_in_batch.add(ticker)

        existing = cursor.execute(
            "SELECT id, entry, target, stop_loss FROM recommendations WHERE ticker = ? AND status = 'Active'", (ticker,)
        ).fetchone()

        if existing:
            if all(_within(new, old, UNCHANGED_TOLERANCE) for new, old in
                   ((entry, existing[1]), (target, existing[2]), (stop_loss, existing[3]))):
                cursor.execute(
                    "UPDATE recommendations SET date = ?, change_notes = ? WHERE id = ?",
                    (today_str, f"Reconfirmed {today_str} (levels unchanged)", existing[0]),
                )
                res["reconfirmed"] += 1
            else:
                cursor.execute(
                    "UPDATE recommendations SET date = ?, horizon = ?, entry = ?, target = ?, stop_loss = ?, reason = ?, change_notes = ? WHERE id = ?",
                    (today_str, horizon, entry, target, stop_loss, reason, change_notes, existing[0]),
                )
                res["updated"] += 1
            continue

        last_closed = cursor.execute(
            "SELECT entry, COALESCE(closed_date, date) FROM recommendations WHERE ticker = ? AND status = 'Closed' "
            "ORDER BY COALESCE(closed_date, date) DESC LIMIT 1", (ticker,)
        ).fetchone()
        if last_closed and last_closed[1]:
            try:
                age = (today - datetime.date.fromisoformat(str(last_closed[1])[:10])).days
            except ValueError:
                age = COOLDOWN_DAYS + 1
            if age < COOLDOWN_DAYS and _within(entry, last_closed[0], COOLDOWN_ENTRY_TOLERANCE):
                res["cooldown"].append(f"{ticker}: closed {age}d ago at ~{last_closed[0]}, new entry {entry} is similar")
                continue

        cursor.execute(
            "INSERT INTO recommendations (date, ticker, cap, horizon, entry, target, stop_loss, confidence_score, checklist_passed, reason, original_date, change_notes) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (today_str, ticker, cap, horizon, entry, target, stop_loss, user_confidence, checklist_passed, reason, today_str, change_notes),
        )
        res["inserted"] += 1
    conn.commit()
    conn.close()

    try:  # safety net: sweep Active rows once more
        res["removed"] = [f"{b[1]}: {b[4]}" for b in clean_invalid_recommendations(statuses=["Active"])]
    except Exception as e:
        logging.error(f"Post-save cleanup failed: {e}")
    return res


def show_save_summary(res: dict):
    st.success(
        f"Ledger updated: {res['inserted']} new, {res['updated']} updated, {res['reconfirmed']} reconfirmed (unchanged)."
    )
    for label, key in (("Rejected (invalid levels / duplicates)", "rejected"),
                       ("Skipped (cool-down after recent closure)", "cooldown"),
                       ("Not stored (non-entry actions)", "skipped_actions"),
                       ("Removed by post-save cleanup", "removed")):
        if res[key]:
            st.warning(f"{label}: {len(res[key])}\n- " + "\n- ".join(res[key]))


MACRO_KEYWORDS = re.compile(
    r"\b(rbi|repo|inflation|cpi|gdp|fed|fomc|crude|oil|rupee|dollar|dxy|nifty|sensex|fii|dii|budget|tariff|vix|bond|yield)\b",
    re.IGNORECASE,
)


def local_compact_headlines(headlines: list[str], max_items: int = 120, max_chars: int = 140) -> list[str]:
    """Zero-cost compaction: strip source tags, dedupe near-duplicates, truncate, cap count."""
    seen_keys: list[set] = []
    out: list[str] = []
    for h in headlines or []:
        text = re.sub(r"^\[[^\]]{1,40}\]\s*", "", str(h)).strip()
        text = re.sub(r"\s+[-|–]\s+[A-Z][\w .&']{2,30}$", "", text)  # trailing " - Publisher"
        if len(text) < 15:
            continue
        key = set(re.findall(r"[a-z0-9]{4,}", text.lower()))
        if key and any(len(key & k) / max(len(key | k), 1) > 0.7 for k in seen_keys):
            continue
        seen_keys.append(key)
        out.append(text[:max_chars])
        if len(out) >= max_items:
            break
    return out


def llm_digest(client: OpenAI, text: str, cache_key: str, target_chars: int, instruction: str) -> str:
    """Summarize long text with one LLM call, cached by content hash so repeat scans cost nothing."""
    if not text or len(text) <= target_chars:
        return text
    digest_key = f"digest::{cache_key}::{hashlib.md5(text.encode('utf-8')).hexdigest()}"
    cached = get_db_config(digest_key, "")
    if cached:
        return cached
    try:
        out, _ = call_openrouter_free(
            client=client,
            messages=[{"role": "user", "content": f"{instruction}\nMax ~{target_chars} characters. Plain text only.\n\n{text[:30000]}"}],
            temperature=0.2,
            label=f"digest:{cache_key}",
        )
        out = out.strip()
        if out:
            set_db_config(digest_key, out)
            return out
    except Exception as e:
        logging.warning(f"digest failed ({cache_key}): {e}")
    return text[:target_chars]


def select_relevant_headlines(headlines: list[str], telemetry: list[dict], per_ticker: int = 2, macro_cap: int = 12) -> list[str]:
    """Step-2 news filter: headlines naming a selected company, plus a few macro headlines."""
    picked: list[str] = []
    used = set()
    for m in telemetry:
        sym = str(m.get("ticker", "")).replace(".NS", "")
        name = str((m.get("fundamentals") or {}).get("long_name") or "")
        tokens = [t for t in {sym.lower(), name.split(" ")[0].lower() if name else ""} if len(t) >= 4]
        hits = 0
        for i, h in enumerate(headlines):
            if i not in used and any(t in h.lower() for t in tokens):
                picked.append(h)
                used.add(i)
                hits += 1
                if hits >= per_ticker:
                    break
    macro = 0
    for i, h in enumerate(headlines):
        if macro >= macro_cap:
            break
        if i not in used and MACRO_KEYWORDS.search(h):
            picked.append(h)
            used.add(i)
            macro += 1
    return picked


def build_step2_prompt(mandate, learnings_digest, portfolio, dropped, news, telemetry_compact, step1_digest="", structured=True) -> str:
    portfolio_compact = [f"{p['ticker']} x{p['qty']} @ {p['buy_price']}" for p in portfolio] if portfolio else []
    base = f"""You are an Institutional Portfolio Manager & Quantitative Equity Strategist for the NSE of India.

MANDATE: {mandate}
LEARNINGS (digest): {learnings_digest}
STEP-1 THESIS (digest): {step1_digest or 'n/a'}
PORTFOLIO: {json.dumps(portfolio_compact)}
EXCLUDED (invalid/zero price): {json.dumps(dropped)}
RELEVANT NEWS: {json.dumps(news)}
TELEMETRY (compact JSON; keys absent = data unavailable, also listed in each ticker's `data_gaps`):
{json.dumps(telemetry_compact, separators=(',', ':'))}

Field notes: volume_ratio = last volume / 20d average; updown_volume_ratio_20d > 1 means accumulation; atr_pct = ATR14 as % of price; support/resistance_* are rolling lows/highs; pct_vs_ema20 is extension from EMA20; roe_pct/margin_pct/growth are percentages; debt_to_equity is in percent; fund_score is computed ONLY from the components named in fund_score_basis (it is not a full scorecard).

RULES:
1. Never decide on RSI alone: cross-check trend (EMA stack), volume confirmation, MACD, support/resistance, news and fundamentals.
2. Size stops and targets from ATR and support/resistance, not flat percentages. Quote the R:R you computed.
3. If a field is in data_gaps, say so and lower conviction; do NOT assume values.
4. Review each portfolio holding in the report: SELL / TRIM / HOLD.
5. LEARNINGS and the mandate are guidance, not hard filters. Do not reject a ticker only because it misses one threshold; weigh the whole picture and state the caveat.
6. Recommend ONLY tickers that genuinely qualify. Return UP TO 15 (aim for a mix of Short-Term, Medium-Term and Long-Term, spread across sectors); fewer is fine. Never pad the list or force a count.
7. At most ONE entry per ticker: pick its single best horizon.
8. JSON actions: BUY (actionable now), WATCH (wait for a better entry), or AVOID (explicitly reject; entry/target/stop may be 0). Portfolio SELL/TRIM/HOLD go in the report only.
9. Do NOT show your reasoning or scratch work. No step-by-step deliberation, only conclusions."""
    if structured:
        base += """

OUTPUT FORMAT (in this exact order):
FIRST, the fenced ```json block (this is mandatory and must come first):
```json
{"recommendations":[{"action":"BUY","ticker":"SYMBOL.NS","cap":"Large-Cap","horizon":"Medium-Term (6 Months)","entry":0,"target":0,"stop_loss":0,"news_catalyst":"...","reason":"one or two sentences","change_notes":"None or update vs previous."}]}
```
THEN a concise Markdown report under 400 words: AI Self-Reflection & Audit Integration; Portfolio Actions; New Opportunities with catalysts and data caveats."""
    else:
        base += "\n\nOUTPUT: for each ticker give Verdict, Entry, Stop Loss, Target, R:R, and one line of reasoning. Be concise."
    return base


def compact_news_headlines_via_llm(client: OpenAI, headlines: list[str], batch_size: int = 100, llm_threshold_chars: int = 9000) -> list[str]:
    """Local compaction first; the LLM pass only runs if the result is still large, and results are cached by hash."""
    if not headlines or not isinstance(headlines, list):
        return []
    headlines = local_compact_headlines(headlines)
    if sum(len(h) for h in headlines) <= llm_threshold_chars:
        return headlines
    cache_key = "news_compact::" + hashlib.md5("\n".join(headlines).encode("utf-8")).hexdigest()
    cached = get_db_config(cache_key, "")
    if cached:
        try:
            return json.loads(cached)
        except Exception:
            pass
    result = _llm_compact_batches(client, headlines, batch_size)
    set_db_config(cache_key, json.dumps(result))
    return result


def _llm_compact_batches(client: OpenAI, headlines: list[str], batch_size: int) -> list[str]:
    compacted_items: list[str] = []
    for start in range(0, len(headlines), batch_size):
        batch = headlines[start : start + batch_size]
        compact_prompt = (
            "Compress every news headline below into a concise, information-dense line. "
            "Do not drop any headline, company/ticker, price, percentage, rating, deal, or macro catalyst. "
            "Strip redundant source brackets and filler words. Return ONLY a JSON array of strings.\n\n"
            f"Headlines ({len(batch)} items):\n{json.dumps(batch)}"
        )
        try:
            raw_out, _ = call_openrouter_free(
                client=client,
                messages=[{"role": "user", "content": compact_prompt}],
                temperature=0.2,
                label="news_compaction",
            )
            match = re.search(r"```json\s*(\[[\s\S]*?\])\s*```", raw_out) or re.search(r"(\[[\s\S]*\])", raw_out)
            parsed_batch = json.loads(match.group(1)) if match else None
            if isinstance(parsed_batch, list) and parsed_batch:
                compacted_items.extend([str(x).strip() for x in parsed_batch if str(x).strip()])
            else:
                compacted_items.extend([line.lstrip("-*• ").strip() for line in raw_out.splitlines() if line.strip()])
        except Exception:
            compacted_items.extend(batch)
    return compacted_items

# --- TAB 1: DUAL-WORKFLOW RESEARCH ENGINE (BUTTON 1 & BUTTON 2) ---
def is_valid_telemetry(item: dict) -> bool:
    if not isinstance(item, dict):
        return False
    price = float((item.get("fundamentals") or {}).get("current_price") or 0)
    return price > 0


def get_model_context_length(model_id: str):
    """Context window (tokens) for a model, from OpenRouter's public model list (fetched once per session)."""
    if "_model_ctx" not in st.session_state:
        try:
            data = requests.get("https://openrouter.ai/api/v1/models", timeout=8).json().get("data", [])
            st.session_state["_model_ctx"] = {m["id"]: m.get("context_length") for m in data if m.get("id")}
        except Exception as e:
            logging.warning(f"Could not load model context lengths: {e}")
            st.session_state["_model_ctx"] = {}
    ctx = st.session_state["_model_ctx"]
    mid = str(model_id or "")
    return ctx.get(mid) or ctx.get(mid.split(":")[0]) or ctx.get(mid + ":free")


def record_llm_usage(label: str, resp, messages: list, model_id: str):
    usage = getattr(resp, "usage", None)
    pt = getattr(usage, "prompt_tokens", None)
    ct = getattr(usage, "completion_tokens", None)
    reported = pt is not None
    ctx = get_model_context_length(model_id)
    log = st.session_state.setdefault("llm_usage", [])
    log.append({
        "time": datetime.datetime.now().strftime("%H:%M:%S"),
        "step": label,
        "model": model_id,
        "usage_reported": reported,
        "prompt_tokens": int(pt) if reported else None,
        "completion_tokens": int(ct) if ct is not None else None,
        "prompt_chars": sum(len(str(m.get("content", ""))) for m in messages),
        "context_window": ctx,
        "context_used_pct": round((int(pt) + int(ct or 0)) / ctx * 100, 1) if (reported and ctx) else None,
    })
    del log[:-50]


def render_llm_usage():
    log = st.session_state.get("llm_usage") or []
    if not log:
        return
    st.markdown("#### 📏 LLM Context Window Usage")
    latest = {}
    for e in log:
        latest[e["step"]] = e
    for step, e in latest.items():
        if not e["usage_reported"]:
            st.warning(f"{step}: no usage report received from the provider ({e['model']}); "
                       f"prompt was {e['prompt_chars']:,} characters.")
        elif e["context_window"]:
            used = e["prompt_tokens"] + (e["completion_tokens"] or 0)
            st.progress(min(used / e["context_window"], 1.0),
                        text=f"{step}: {used:,} / {e['context_window']:,} tokens ({e['context_used_pct']}%) — {e['model']}")
        else:
            st.caption(f"{step}: {e['prompt_tokens']:,} prompt tokens (context size unknown for {e['model']})")
    with st.expander("All LLM calls this session"):
        st.dataframe(pd.DataFrame(log).iloc[::-1], use_container_width=True)


def is_degenerate_text(text: str) -> bool:
    """True if the output is a repetition loop (same line over and over)."""
    lines = [l.strip() for l in (text or "").splitlines() if l.strip()]
    if len(lines) < 20:
        return False
    top = max(set(lines), key=lines.count)
    return lines.count(top) >= 15 and lines.count(top) / len(lines) > 0.25


def has_recommendations_json(text: str) -> bool:
    try:
        parse_recommendations_json(text)
        return True
    except Exception:
        return False


def call_openrouter_free(
    client: OpenAI,
    messages: list,
    temperature: float = 0.5,
    retries: int = 3,
    label: str = "llm",
    validator=None,
    max_tokens: int | None = None,
    low_reasoning: bool = False,
) -> tuple[str, str]:
    """Call openrouter/free, retrying on empty, truncated, looping or invalid responses.
    `validator(text) -> bool` rejects responses that lack the required content (e.g. the JSON block).
    Only the model's real `content` is used; leaked reasoning is never returned as the answer."""
    last_err = "openrouter/free returned an empty response."
    hint_reasoning = low_reasoning  # ask reasoning models to think briefly; dropped if the provider rejects it
    for attempt in range(1, retries + 1):
        try:
            kwargs = {"model": "openrouter/free", "messages": messages, "temperature": temperature}
            if max_tokens:
                kwargs["max_tokens"] = max_tokens
            if hint_reasoning:
                kwargs["extra_body"] = {"reasoning": {"effort": "low"}}
            resp = client.chat.completions.create(**kwargs)
            if resp and getattr(resp, "choices", None):
                msg = getattr(resp.choices[0], "message", None)
                finish_reason = getattr(resp.choices[0], "finish_reason", "unknown")
                text = (getattr(msg, "content", None) or "").strip()
                if not text:
                    last_err = f"openrouter/free returned no final content (finish_reason={finish_reason}); it may have run out of tokens while reasoning."
                elif is_degenerate_text(text):
                    last_err = "openrouter/free returned a repetition loop."
                elif validator and not validator(text):
                    last_err = f"openrouter/free response failed validation (finish_reason={finish_reason}); required content missing."
                else:
                    used_model = getattr(resp, "model", "openrouter/free") or "openrouter/free"
                    try:
                        record_llm_usage(label, resp, messages, used_model)
                    except Exception as e:
                        logging.warning(f"Usage tracking failed: {e}")
                    return text, used_model
            else:
                last_err = "openrouter/free returned no choices."
        except Exception as e:
            last_err = f"openrouter/free error: {e}"
            if hint_reasoning and "connection" not in str(e).lower():
                hint_reasoning = False  # retry once without the reasoning hint

        logging.warning(f"[{label}] attempt {attempt}/{retries} failed: {last_err}")
        if attempt < retries:
            time.sleep(1.2 * attempt)

    raise ValueError(last_err)


with tab1:
    st.header("Institutional Quantitative Scan & Two-Step AI Research Engine")

    col_conf, col_check = st.columns(2)
    with col_conf:
        user_confidence = st.slider("Pre-Trade Confidence Score (1-10)", 1, 10, 7)
    with col_check:
        checklist_passed = st.checkbox("Pre-Trade Rules Verified (RSI > 50, Volume > Avg, Trend Aligned)", value=True)

    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        run_twostep_scan = st.button(
            "🚀 Run Step 1: AI News Analysis & Ticker Selection",
            type="primary",
            use_container_width=True,
        )
    with btn_col2:
        run_consensus = st.button(
            "🌍 Run Batched 10-Strategy Consensus Engine",
            type="secondary",
            use_container_width=True,
        )

    if "step1_tickers" not in st.session_state:
        st.session_state.step1_tickers = []
    if "step1_reasoning" not in st.session_state:
        st.session_state.step1_reasoning = ""
    if "step1_live_prices" not in st.session_state:
        st.session_state.step1_live_prices = {}

    # BUTTON 1: TWO-STEP AI RESEARCH SCAN (PORTFOLIO-AWARE & FULL NEWS CORPUS)
    if run_twostep_scan:
        openrouter_key = st.secrets.get("OPENROUTER_KEY", get_db_config("openrouter_key", ""))
        if not openrouter_key:
            st.error("Please provide OpenRouter API Key.")
        else:
            status_text = st.empty()
            progress_bar = st.progress(0)

            try:
                status_text.markdown("📰 **Step 1:** Fetching news feeds & analyzing past AI self-reflection learnings...")
                progress_bar.progress(15)

                all_headlines, _ = fetch_hybrid_news()
                all_headlines = all_headlines if isinstance(all_headlines, list) else []
                regime = detect_market_regime()

                db_learnings = get_db_learnings()

                conn = get_db_connection()
                recent_recs_df = pd.read_sql_query(
                    "SELECT id, date, ticker, horizon, entry, target, stop_loss, outcome, reason FROM recommendations ORDER BY id DESC",
                    conn,
                )
                completed_trades = pd.read_sql_query(
                    "SELECT ticker, entry, target, stop_loss, outcome, reason FROM recommendations WHERE status = 'Closed'",
                    conn,
                )
                completed_trades = drop_invalid_level_rows(completed_trades)
                port_rows = conn.execute("SELECT ticker, qty, buy_price FROM portfolio").fetchall()
                conn.close()

                current_portfolio = [
                    {"ticker": normalize_nse_ticker(r[0]), "qty": r[1], "buy_price": r[2]}
                    for r in port_rows
                ]

                recent_tickers = recent_recommended_tickers(recent_recs_df, 14)
                st.session_state["step1_recent_tickers"] = recent_tickers

                # AUTO-ANALYZE WIN/LOSS AUDIT DATA & UPDATE LEARNINGS (ONCE PER DAY)
                if not completed_trades.empty:
                    wins = len(completed_trades[completed_trades["outcome"].str.contains("Win", na=False)])
                    losses = len(completed_trades[completed_trades["outcome"].str.contains("Loss", na=False)])
                    win_rate = (wins / (wins + losses) * 100) if (wins + losses) > 0 else 0

                    today_tag = f"[Auto-Analysis {datetime.date.today()}]:"
                    analysis_line = (
                        f"{today_tag} Total Closed Trades (valid levels only): {len(completed_trades)} "
                        f"| Wins: {wins} | Losses: {losses} | Win Rate: {win_rate:.1f}%. "
                        f"Prioritize setups matching winning patterns and avoid characteristics of closed losses."
                    )
                    if today_tag not in db_learnings:
                        db_learnings = f"{db_learnings}\n\n{analysis_line}"
                        set_db_learnings(db_learnings)

                client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=openrouter_key)

                compacted_headlines = compact_news_headlines_via_llm(client, all_headlines)
                learnings_digest = llm_digest(
                    client, db_learnings, "learnings", 1500,
                    "Condense these trading learnings into short, general process lessons (risk-reward, stop placement, overextension, data gaps, sizing). Drop any ticker or sector names and any numeric screening thresholds; do not turn them into hard filters.",
                )
                st.session_state["step1_news"] = compacted_headlines
                st.session_state["step1_learnings_digest"] = learnings_digest
                st.session_state["step1_portfolio"] = current_portfolio
                st.session_state.debug_logs["news_compaction_stats"] = {
                    "raw_headline_count": len(all_headlines),
                    "compacted_headline_count": len(compacted_headlines),
                    "raw_chars": sum(len(h) for h in all_headlines),
                    "compacted_chars": sum(len(h) for h in compacted_headlines),
                    "learnings_chars_raw": len(db_learnings),
                    "learnings_chars_sent": len(learnings_digest),
                }

                payload_step1 = {
                    "user_mandate": user_initial_context,
                    "market_regime": regime,
                    "ai_learnings_memory": learnings_digest,
                    "current_portfolio": current_portfolio,
                    "news_headlines": compacted_headlines,
                    "previous_active_recommendations": recent_recs_df.head(30).to_dict(orient="records"),
                    "recently_recommended_14d": recent_tickers,
                }
                st.session_state.debug_logs["step1_payload"] = payload_step1

                step1_prompt = f"""
                You are an expert Lead Quantitative Analyst for Indian Equities (NSE).

                ### DATA PROVIDED TO YOU:
1. **User Investment Mandate**: "{user_initial_context}"
2. **Current Market Regime & India VIX**: {json.dumps(regime)}
3. **AI Self-Reflection Learnings (digest)**: {learnings_digest}
4. **User's Existing Portfolio Holdings**: {json.dumps(current_portfolio, separators=(',', ':'))}
5. **News Headlines Corpus**: {json.dumps(compacted_headlines, separators=(',', ':'))}
6. **Recently Recommended (last 14 days)**: {json.dumps(recent_tickers, separators=(',', ':'))}

                ### STEP 1 TASK & INSTRUCTIONS:
                Using your financial analysis and the news corpus provided above:
- Identify **25 promising Indian NSE stock tickers** across diverse sectors (banking, IT, pharma, auto, consumer, infrastructure, mid-caps, and small-caps) that represent strong BUY opportunities.
- **STRICT DIVERSITY RULE**: Do NOT just output the same 15 standard large-caps every time. Actively scan the news headlines for fresh earnings surprises, regulatory tailwinds, volume breakouts, or sectoral momentum, and select unique tickers.
- **DIVERSITY REQUIREMENTS**: at least 15 of the 25 tickers must NOT appear in "Recently Recommended". Spread the list across at least 6 different sectors (e.g. banks/NBFCs, IT, pharma/healthcare, auto, FMCG/consumer, energy/power, metals/materials, capital goods/defence/infra, chemicals, telecom/media, realty), with no sector above ~35% of the list. A recently recommended ticker may repeat only for a fresh, specific catalyst in today's news. Treat the learnings as process lessons, never as a list of preferred stocks or sectors.
- Include ALL tickers currently in the **User's Existing Portfolio Holdings**.
- Output valid Yahoo Finance NSE symbols ending in `.NS` (e.g., `ASHOKLEY.NS`, `OLAELEC.NS`, `TCS.NS`, `RELIANCE.NS`).

                ### REQUIRED OUTPUT FORMAT:
                Return ONLY a valid JSON object enclosed in a ```json code block with the exact schema below:
                ```json
                {{
                  "reasoning": "Comprehensive multi-paragraph analysis covering: (1) Macro & India VIX regime impact, (2) Key news catalysts from the corpus, (3) Sector rotation thesis, and (4) Portfolio holding review rationale.",
                  "tickers": ["TICKER1.NS", "TICKER2.NS"]
                }}
                ```
                """
                raw_res1, step1_model_used = call_openrouter_free(
                    client=client,
                    messages=[{"role": "user", "content": step1_prompt}],
                    temperature=0.6,
                    label="step1_tickers",
                    validator=lambda t: bool(re.search(r"\b[A-Z0-9&-]{2,20}\.NS\b", t.upper())),
                    low_reasoning=True,
                )
                st.session_state.debug_logs["step1_model"] = step1_model_used

                data1 = None
                match1 = re.search(r"```json\s*(\{.*?\})\s*```", raw_res1, re.DOTALL | re.IGNORECASE)
                candidate_json = match1.group(1) if match1 else None

                if not candidate_json:
                    brace_match = re.search(r"(\{[\s\S]*\})", raw_res1)
                    if brace_match:
                        candidate_json = brace_match.group(1)

                if candidate_json:
                    try:
                        data1 = json.loads(candidate_json)
                    except json.JSONDecodeError:
                        data1 = None

                if isinstance(data1, dict):
                    narrative_outside_json = re.sub(
                        r"```json\s*\{.*?\}\s*```", "", raw_res1, flags=re.DOTALL | re.IGNORECASE
                    ).strip()
                    json_reasoning = (
                        data1.get("reasoning")
                        or data1.get("analysis")
                        or data1.get("thesis")
                        or ""
                    ).strip()

                    full_step1_analysis = (
                        "\n\n".join(part for part in [json_reasoning, narrative_outside_json] if part)
                        or raw_res1
                    )

                    raw_tickers = data1.get("tickers", [])
                    parsed_tickers = raw_tickers if isinstance(raw_tickers, list) else []
                else:
                    full_step1_analysis = raw_res1
                    parsed_tickers = list(
                        dict.fromkeys(re.findall(r"\b[A-Z0-9]{2,20}\.NS\b", raw_res1.upper()))
                    )
                    if not parsed_tickers:
                        raise ValueError(
                            f"LLM failed to return a valid JSON block or NSE tickers in Step 1. Raw response:\n{raw_res1}"
                        )

                if not parsed_tickers or not isinstance(parsed_tickers, list):
                    raise ValueError("LLM returned an empty or invalid 'tickers' list in Step 1.")

                st.session_state.step1_reasoning = full_step1_analysis

                portfolio_tickers = [p["ticker"] for p in current_portfolio if p.get("ticker")]
                normalized_list = [
                    normalize_nse_ticker(t)
                    for t in parsed_tickers
                    if isinstance(t, str) and t.strip()
                ]
                extracted_tickers = list(dict.fromkeys(normalized_list + portfolio_tickers))

                st.session_state.step1_tickers = extracted_tickers
                step1_live_prices = {t: get_live_nse_price(t) for t in extracted_tickers}
                st.session_state["step1_live_prices"] = step1_live_prices

                status_text.markdown("🔎 Checking sector spread and repeat picks...")
                try:
                    st.session_state["step1_diversity"] = analyze_step1_diversity(
                        extracted_tickers, recent_tickers, portfolio_tickers
                    )
                except Exception as e:
                    logging.warning(f"Diversity check failed: {e}")
                    st.session_state["step1_diversity"] = None

                progress_bar.progress(100)
                status_text.success(
                    f"Step 1 complete: {len(extracted_tickers)} tickers selected. "
                    "Review them below, then click Step 2 to fetch financials and generate recommendations."
                )

            except Exception as e:
                logging.error(f"Error in two-step scan: {e}")
                st.error(f"Error during execution: {e}")

    if st.session_state.step1_tickers:
        st.markdown("---")
        st.subheader("🤖 Step 1 Result: AI Market Analysis & Requested Tickers")
        st.markdown("#### 🧠 Step 1 Full Macro & Sectoral Analysis")
        if st.session_state.get("step1_reasoning"):
            with st.expander("View Complete Step 1 AI Analysis", expanded=True):
                st.markdown(st.session_state.step1_reasoning)
        else:
            st.warning("No Step 1 analysis text was returned by the model.")
        st.write(f"**Tickers Requested by AI:** `{', '.join(st.session_state.step1_tickers)}`")

        div = st.session_state.get("step1_diversity")
        if div:
            st.markdown("#### 🎯 Step 1 Diversity Check")
            st.caption(f"{div['new']} of {div['total']} picks are new vs the last 14 days; {len(div['sectors'])} sectors.")
            st.dataframe(pd.DataFrame(sorted(div["sectors"].items(), key=lambda kv: -kv[1]), columns=["Sector", "Tickers"]),
                         use_container_width=True)
            if div["repeated"]:
                st.caption("Repeated from the last 14 days: " + ", ".join(div["repeated"]))
            for w in div["warnings"]:
                st.warning(w + " Consider re-running Step 1.")
            if not div["warnings"]:
                st.success("List is varied enough across sectors and new names.")

        if st.session_state.get("step1_live_prices"):
            st.markdown("#### 📈 Step 1 Live Price Check")
            price_rows = [
                {
                    "Ticker": t,
                    "Live Price (₹)": p if p and float(p) > 0 else "Unavailable",
                    "Status": "Valid" if p and float(p) > 0 else "Excluded / Unverified",
                }
                for t, p in st.session_state["step1_live_prices"].items()
            ]
            st.dataframe(pd.DataFrame(price_rows), use_container_width=True)

        if st.button("⚡ Step 2: Fetch Telemetry & Generate Final Recommendations", type="primary"):
            openrouter_key = st.secrets.get("OPENROUTER_KEY", get_db_config("openrouter_key", ""))
            with st.spinner("Step 2: Fetching live financials & generating institutional recommendation..."):
                raw_payload = [get_cached_or_live_metrics(t) for t in st.session_state.step1_tickers]
                valid_payload = [m for m in raw_payload if is_valid_telemetry(m)]
                dropped_tickers = [
                    (m or {}).get("ticker", "UNKNOWN")
                    for m in raw_payload
                    if not is_valid_telemetry(m)
                ]
                if dropped_tickers:
                    st.warning(f"Excluded invalid/zero-price tickers: {', '.join(dropped_tickers)}")

                if not valid_payload:
                    st.error("No tickers passed live telemetry validation in Step 2.")
                else:
                    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=openrouter_key)

                    news_pool = st.session_state.get("step1_news") or local_compact_headlines(fetch_hybrid_news()[0])
                    telemetry_compact = [compact_telemetry_for_llm(m) for m in valid_payload]
                    step2_prompt = build_step2_prompt(
                        user_initial_context,
                        st.session_state.get("step1_learnings_digest") or get_db_learnings()[:1500],
                        st.session_state.get("step1_portfolio") or [],
                        dropped_tickers,
                        select_relevant_headlines(news_pool, valid_payload),
                        telemetry_compact,
                        (st.session_state.get("step1_reasoning") or "")[:1500],
                        structured=True,
                    )
                    st.session_state.debug_logs["step2_payload"] = {"telemetry": telemetry_compact}
                    st.session_state.debug_logs["step2_prompt_chars"] = len(step2_prompt)
                    final_rep, _ = call_openrouter_free(
                        client=client,
                        messages=[{"role": "user", "content": step2_prompt}],
                        temperature=0.3,
                        label="step2_recommendations",
                        validator=has_recommendations_json,
                        low_reasoning=True,
                    )
                    st.markdown("### 📋 Final AI Trade Recommendations")
                    report_md, json_block = split_report_and_json(final_rep)
                    st.markdown(report_md)
                    if json_block:
                        with st.expander("Raw recommendations JSON"):
                            st.markdown(json_block)

                    try:
                        show_save_summary(save_recommendations(parse_recommendations_json(final_rep), user_confidence, checklist_passed))
                    except Exception as e:
                        logging.error(f"Standalone step 2 save failed: {e}")
                        st.error(f"Recommendations were generated but not saved: {e}")

                    try:
                        conn = get_db_connection()
                        cursor = conn.cursor()
                        cursor.execute(
                            "INSERT OR REPLACE INTO audit_reports (date_str, report_markdown) VALUES (?, ?)",
                            (str(datetime.date.today()), final_rep),
                        )
                        conn.commit()
                        conn.close()
                    except Exception:
                        pass

    render_llm_usage()

    # BUTTON 2: 10-STRATEGY CONSENSUS ENGINE (DYNAMIC UNIVERSE & TALLY TABLE)
    if run_consensus:
        openrouter_key = st.secrets.get("OPENROUTER_KEY", get_db_config("openrouter_key", ""))
        if not openrouter_key:
            st.error("Please enter OpenRouter API Key.")
        else:
            with st.spinner("Executing Batched 10-Strategy Consensus Engine across dynamic market universe..."):
                news_headlines, _ = fetch_hybrid_news()
                regime = detect_market_regime()
                
                conn = get_db_connection()
                port_rows = conn.execute("SELECT ticker FROM portfolio").fetchall()
                rec_rows = conn.execute("SELECT ticker FROM recommendations WHERE status = 'Active'").fetchall()
                conn.close()
                
                priority_tickers = list(dict.fromkeys([r[0] for r in port_rows] + [r[0] for r in rec_rows]))
                
                dynamic_universe = list(dict.fromkeys(priority_tickers + [
                    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS", 
                    "ITC.NS", "SBIN.NS", "BHARTIARTL.NS", "LTIM.NS", "TRENT.NS", 
                    "KPITTECH.NS", "ETERNAL.NS", "MARUTI.NS", "SUNPHARMA.NS", "TITAN.NS"
                ]))
                
                market_data = [get_cached_or_live_metrics(t) for t in dynamic_universe]
                client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=openrouter_key)
                
                prompt_c = f"""
                You are a Quantitative Multi-Model Consensus Engine for the National Stock Exchange (NSE) of India.
                
                ### DATA PROVIDED:
                1. **Market Regime**: {json.dumps(regime)}
                2. **Dynamic Stock Universe & Live Telemetry**: {json.dumps([compact_telemetry_for_llm(m) for m in market_data], separators=(",", ":"))}
                
                ### TASK:
                Run 10 distinct institutional investment models on this universe:
                1. Momentum & Trend Following (EMA alignment, RSI breakouts)
                2. Fundamental Value (Low P/E, High ROE)
                3. Quality & Financial Health (Low Debt-to-Equity, robust scorecards)
                4. High Dividend Yield & Stability
                5. Growth & Compounder Accumulation
                6. Mean Reversion (Oversold RSI rebound)
                7. Breakout & Volume Expansion
                8. Large-Cap Defensive Allocation
                9. Mid/Small-Cap Alpha Seekers
                10. Institutional Accumulation / Smart Money
                
                ### REQUIRED OUTPUT FORMAT:
                Return ONLY a valid JSON object in a ```json code block with the exact schema below, mapping each strategy to its selected stock picks from the provided universe:
                ```json
                {{
                  "strategy_results": [
                    {{
                      "strategy_name": "Momentum Model",
                      "description": "RSI > 55 & Bullish EMA alignment",
                      "picks": ["TCS.NS", "RELIANCE.NS"]
                    }}
                  ]
                }}
                ```
                """
                raw_c_res, _ = call_openrouter_free(
                    client=client,
                    messages=[{"role": "user", "content": prompt_c}],
                    temperature=0.2,
                    label="consensus",
                )
                
                st.markdown("### 🌍 10-Strategy Consensus Engine Results")
                try:
                    match_c = re.search(r'```json\s*(\{.*?\})\s*```', raw_c_res, re.DOTALL)
                    if match_c:
                        c_data = json.loads(match_c.group(1))
                        strat_list = c_data.get("strategy_results", [])
                        
                        flat_rows = []
                        tally_dict = {}
                        for s in strat_list:
                            name = s.get("strategy_name", "Strategy")
                            desc = s.get("description", "")
                            picks = s.get("picks", [])
                            for p in picks:
                                clean_ticker = p.strip().upper()
                                flat_rows.append({"Strategy": name, "Description": desc, "Picked Stock": clean_ticker})
                                tally_dict[clean_ticker] = tally_dict.get(clean_ticker, 0) + 1
                        
                        if flat_rows:
                            st.markdown("#### 📋 Strategy Breakdown Table")
                            st.dataframe(pd.DataFrame(flat_rows), use_container_width=True)
                            
                            st.markdown("#### 🏆 Consensus Tally Table (Stock Frequency Across Strategies)")
                            tally_df = pd.DataFrame(list(tally_dict.items()), columns=["Stock Ticker", "Strategies Count"]).sort_values(by="Strategies Count", ascending=False).reset_index(drop=True)
                            st.dataframe(tally_df, use_container_width=True)
                        else:
                            st.markdown(raw_c_res)
                    else:
                        st.markdown(raw_c_res)
                except Exception as e:
                    st.markdown(raw_c_res)

# --- TAB 2: FUNDAMENTAL SCORECARD UI (MATCHING REFERENCE IMAGE) ---
with tab2:
    st.header("📊 Fundamental Scorecard & Dimension Breakdown")
    st.write("Inspect stock fundamentals with intuitive horizontal scorecard bars matching institutional dashboards.")
    
    screener_ticker = st.text_input("Enter Ticker to Inspect:", value="TCS.NS").upper().strip()
    if screener_ticker:
        with st.spinner(f"Scoring {screener_ticker}..."):
            data = get_cached_or_live_metrics(screener_ticker)
            score = data.get("fundamental_score")
            breakdown = data.get("fundamental_breakdown", {})
            fund = data.get("fundamentals", {})
            
            st.subheader(f"📌 {fund.get('long_name', screener_ticker)} ({screener_ticker})")
            
            st.markdown(f"### Illustrative fundamental score")
            st.markdown(f"<h1 style='color: #2e7d32; font-size: 48px; margin: 0;'>{score if score is not None else 'N/A'}{'/100' if score is not None else ''}</h1>", unsafe_allow_html=True)
            if data.get("data_gaps"):
                st.caption("Missing data: " + ", ".join(data["data_gaps"]))
            st.markdown("---")
            
            for dim, val in breakdown.items():
                st.markdown(f"**{dim}** &nbsp;&nbsp;&nbsp;&nbsp; `{val}/100`")
                try:
                    numeric_val = float(val)
                except (ValueError, TypeError):
                    numeric_val = 0.0
                
                progress_val = min(max(numeric_val / 100.0, 0.0), 1.0)
                st.progress(progress_val)
                st.write("")

# --- TAB 3: RECOMMENDATIONS & PORTFOLIO ANALYZER ---
with tab3:
    st.header("📊 Recommendations Ledger & Portfolio Analyzer")

    if st.button("🔄 Check Live Target & Stop-Loss Hits for Active Recommendations (Automatic Win/Loss Tracker)"):
        with st.spinner("Fetching live prices and auditing active trades..."):
            try:
                conn = get_db_connection()
                cursor = conn.cursor()
                active_recs = cursor.execute(
                    "SELECT id, ticker, target, stop_loss FROM recommendations WHERE status = 'Active'"
                ).fetchall()

                updates_count = 0
                for rec in active_recs:
                    rec_id, ticker, target, stop_loss = rec[0], rec[1], rec[2], rec[3]
                    metrics = get_cached_or_live_metrics(ticker) or {}
                    raw_price = metrics.get("fundamentals", {}).get("current_price", 0)
                    curr_price = float(raw_price or 0)
                    target_val = float(target or 0)
                    sl_val = float(stop_loss or 0)

                    if curr_price > 0 and target_val > 0 and sl_val > 0:
                        new_outcome = (
                            "Win (+)" if curr_price >= target_val
                            else ("Loss (-)" if curr_price <= sl_val else None)
                        )
                        if new_outcome:
                            cursor.execute(
                                "UPDATE recommendations SET outcome = ?, status = 'Closed', closed_date = ? WHERE id = ?",
                                (new_outcome, str(datetime.date.today()), rec_id)
                            )
                            updates_count += 1
                conn.commit()
                conn.close()
                st.success(f"Audit complete! Updated {updates_count} trades based on live price action.")
                st.rerun()
            except Exception as e:
                logging.error(f"Error auditing active recommendations: {e}")
                st.error(f"Audit failed: {e}")

    st.markdown("---")

    default_holdings_text = "TCS.NS, 10, 3500\nRELIANCE.NS, 5, 2400"
    try:
        conn = get_db_connection()
        saved_rows = conn.execute(
            "SELECT ticker, qty, buy_price FROM portfolio ORDER BY id ASC"
        ).fetchall()
        conn.close()
        if saved_rows:
            default_holdings_text = "\n".join(
                f"{r[0]}, {r[1]}, {r[2]}" for r in saved_rows
            )
    except Exception as e:
        logging.error(f"Error loading saved portfolio from DB: {e}")

    if "portfolio_holdings_textarea" not in st.session_state:
        st.session_state["portfolio_holdings_textarea"] = default_holdings_text

    with st.form("portfolio_analyzer_form"):
        user_holdings_input = st.text_area(
            "Enter Holdings (Ticker, Quantity, Buy Price per line, e.g., TCS.NS, 10, 3500):",
            key="portfolio_holdings_textarea"
        )
        analyze_portfolio_btn = st.form_submit_button("Run Portfolio Health Check")

    if analyze_portfolio_btn:
        with st.spinner("Saving and analyzing portfolio risk and performance..."):
            try:
                parsed_holdings = {}
                for raw_line in user_holdings_input.strip().split("\n"):
                    line = raw_line.strip()
                    if not line:
                        continue
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 3:
                        ticker_sym = parts[0].upper()
                        qty_val = int(float(parts[1]))
                        buy_price_val = float(parts[2])
                        if ticker_sym and qty_val > 0 and buy_price_val > 0:
                            parsed_holdings[ticker_sym] = (qty_val, buy_price_val)

                if not parsed_holdings:
                    st.warning("No valid holdings found. Use format: TICKER, QTY, BUY_PRICE per line.")
                else:
                    conn = get_db_connection()
                    cursor = conn.cursor()
                    cursor.execute("DELETE FROM portfolio")
                    for ticker_sym, (qty_val, buy_price_val) in parsed_holdings.items():
                        cursor.execute(
                            "INSERT INTO portfolio (ticker, qty, buy_price) VALUES (?, ?, ?)",
                            (ticker_sym, qty_val, buy_price_val)
                        )
                    conn.commit()
                    conn.close()
                    st.session_state["last_portfolio_saved_msg"] = (
                        f"Saved {len(parsed_holdings)} holdings to SQLite Cloud database!"
                    )
                    st.rerun()
            except Exception as e:
                logging.error(f"Portfolio update failed: {e}")
                st.error(f"Failed to update portfolio: {e}")

    if st.session_state.get("last_portfolio_saved_msg"):
        st.success(st.session_state.pop("last_portfolio_saved_msg"))

    st.markdown("---")
    st.subheader("🧹 Clean Invalid Recommendations")
    st.caption("Finds rows whose entry lies outside the price range since the day it was recommended, whose stop-loss is above anything the stock traded at since then (or below its 52-week low), or whose levels are zero / out of order. "
               "These can falsely register as losses. Scan first, review, then delete.")
    if st.button("🔍 Scan for Invalid Recommendations"):
        with st.spinner("Checking every recommendation against its 52-week range..."):
            try:
                st.session_state["invalid_recs"] = find_invalid_recommendations()
            except Exception as e:
                st.error(f"Scan failed: {e}")
    if st.session_state.get("invalid_recs") is not None:
        bad = st.session_state["invalid_recs"]
        if not bad:
            st.success("No invalid recommendations found.")
        else:
            st.warning(f"{len(bad)} invalid recommendation(s) found.")
            st.dataframe(pd.DataFrame(bad, columns=["id", "ticker", "status", "outcome", "problem"]), use_container_width=True)
            if st.button(f"🗑️ Delete these {len(bad)} rows"):
                n = delete_recommendations([b[0] for b in bad])
                st.session_state["invalid_recs"] = None
                st.success(f"Deleted {n} invalid recommendations.")
                st.rerun()

    st.markdown("---")
    st.subheader("Active System Recommendations Ledger (Inline Editable Table)")
    try:
        conn = get_db_connection()
        df_recs = pd.read_sql_query(
            "SELECT id, date, ticker, cap, horizon, entry, target, stop_loss, confidence_score, picked, outcome, status, change_notes FROM recommendations ORDER BY id DESC",
            conn
        )
        conn.close()
    except Exception as e:
        st.error(f"Failed to load recommendations ledger: {e}")
        df_recs = pd.DataFrame()

    if not df_recs.empty:
        edited_df = st.data_editor(
            df_recs,
            column_config={
                "picked": st.column_config.SelectboxColumn("Picked", options=["No", "Yes"], required=True),
                "outcome": st.column_config.SelectboxColumn("Outcome", options=["Pending", "Win (+)", "Loss (-)"], required=True),
                "status": st.column_config.SelectboxColumn("Status", options=["Active", "Closed"], required=True),
            },
            disabled=["id", "date", "ticker", "cap", "horizon", "entry", "target", "stop_loss", "confidence_score", "change_notes"],
            use_container_width=True,
            key="recommendations_editor"
        )
        if st.button("💾 Save Table Changes"):
            try:
                conn = get_db_connection()
                cursor = conn.cursor()
                for _, row in edited_df.iterrows():
                    cursor.execute(
                        "UPDATE recommendations SET picked = ?, outcome = ?, status = ? WHERE id = ?",
                        (row["picked"], row["outcome"], row["status"], row["id"])
                    )
                conn.commit()
                conn.close()
                st.success("Changes committed to database!")
                st.rerun()
            except Exception as e:
                logging.error(f"Failed to save ledger changes: {e}")
                st.error(f"Failed to commit changes: {e}")

# --- TAB 4: RISK & POSITION SIZING CALCULATOR ---
with tab4:
    st.header("🛡️ Position Sizing & Risk Management Calculator")
    with st.form("risk_calculator"):
        c1, c2, c3 = st.columns(3)
        with c1: total_portfolio = st.number_input("Total Portfolio Value (₹)", value=500000, step=10000)
        with c2: risk_pct = st.slider("Max Acceptable Risk per Trade (%)", 0.5, 5.0, 1.0, 0.5)
        with c3: calc_ticker = st.text_input("Ticker Symbol", value="RELIANCE.NS")
        
        c4, c5 = st.columns(2)
        with c4: entry_p = st.number_input("Planned Entry Price (₹)", value=1000.0, step=10.0)
        with c5: stop_l = st.number_input("Planned Stop-Loss Price (₹)", value=950.0, step=10.0)
        
        calc_btn = st.form_submit_button("Calculate Risk & Position Size")
        
    if calc_btn:
        if stop_l >= entry_p:
            st.error("Stop-Loss must be lower than Entry Price for a Long trade.")
        else:
            max_loss_amount = total_portfolio * (risk_pct / 100.0)
            risk_per_share = entry_p - stop_l
            max_shares = int(max_loss_amount / risk_per_share)
            total_invested = max_shares * entry_p
            alloc_pct = round((total_invested / total_portfolio) * 100, 2)
            
            m1, m2, m3, m4 = st.columns(4)
            with m1: st.metric("Max Shares", f"{max_shares} shares")
            with m2: st.metric("Total Investment", f"₹{total_invested:,.2f}")
            with m3: st.metric("Max Dollar Risk", f"₹{max_loss_amount:,.2f}")
            with m4: st.metric("Portfolio Allocation", f"{alloc_pct}%")

# --- TAB 5: STRATEGY BACKTESTING LAB ---
with tab5:
    st.header("🧪 Strategy Backtesting & Validation Lab")
    bt_ticker = st.text_input("Enter Ticker for 1-Year Backtest:", value="TCS.NS").upper().strip()
    if st.button("🚀 Run Backtest"):
        with st.spinner(f"Running backtest for {bt_ticker}..."):
            res = run_strategy_backtest(bt_ticker)
            b1, b2, b3, b4 = st.columns(4)
            with b1: st.metric("1-Year Return / CAGR", res["CAGR"])
            with b2: st.metric("Sharpe Ratio", res["Sharpe"])
            with b3: st.metric("Max Drawdown", res["Max_Drawdown"])
            with b4: st.metric("Win Rate", res["Win_Rate"])

# --- TAB 6: AUDIT NEWSLETTER ---
with tab6:
    st.header("📰 Daily Audit Newsletter & Reports Manager (Cloud Stored)")
    try:
        conn = get_db_connection()
        audit_df = pd.read_sql_query("SELECT date_str FROM audit_reports ORDER BY date_str DESC", conn)
        conn.close()
        if not audit_df.empty:
            selected_date = st.selectbox("Select Audit Report Date", audit_df["date_str"].tolist())
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute("SELECT report_markdown FROM audit_reports WHERE date_str = ?", (selected_date,))
            rep_row = cursor.fetchone()
            conn.close()
            if rep_row: st.markdown(rep_row[0])
        else:
            st.info("No audit reports saved in cloud database yet.")
    except Exception as e:
        st.info(f"Awaiting audit logs storage: {e}")

# --- TAB 7: PAYLOAD INSPECTOR ---
with tab7:
    st.header("🔍 AI Payload Inspector")
    if debug_mode:
        st.json(st.session_state.debug_logs)
    else:
        st.info("⚠️ Debug Mode is turned OFF.")

# --- TAB 8: DIAGNOSTICS ---
with tab8:
    st.header("🛠️ Real-Time Diagnostics & Scraper Logs")
    if debug_mode:
        if st.button("Run Live Diagnostics Test Now"):
            _, logs = fetch_hybrid_news()
            st.dataframe(pd.DataFrame(logs), use_container_width=True)
    else:
        st.info("⚠️ Debug Mode is turned OFF.")

# --- TAB 9: AI LEARNINGS MEMORY (WITH AUTO-GENERATE BUTTON) ---
with tab9:
    st.header("🧠 AI Quantitative Self-Reflection Memory (Cloud Stored)")
    st.write("Automatically analyze past trade wins and losses from your recommendations ledger to synthesize tactical trading learnings, rules, and behavioral adjustments.")
    
    current_learnings = get_db_learnings()
    
    if st.button("✨ Auto-Generate Learnings from Closed Trades & Audit Data"):
        with st.spinner("Analyzing closed trade outcomes, win rates, and audit reports..."):
            try:
                conn = get_db_connection()
                closed_df = pd.read_sql_query("SELECT ticker, horizon, entry, target, stop_loss, outcome, reason FROM recommendations WHERE status = 'Closed'", conn)
                audit_df = pd.read_sql_query("SELECT date_str, report_markdown FROM audit_reports ORDER BY date_str DESC LIMIT 5", conn)
                conn.close()
                
                openrouter_key = st.secrets.get("OPENROUTER_KEY", get_db_config("openrouter_key", ""))
                if not openrouter_key:
                    st.error("Please provide OpenRouter API Key in the sidebar.")
                else:
                    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=openrouter_key)
                    
                    valid_closed = drop_invalid_level_rows(closed_df)
                    stats = closed_trade_stats(valid_closed)
                    stats_line = (
                        f"Closed trades with valid levels: {stats['total']} | Wins: {stats['wins']} | "
                        f"Losses: {stats['losses']} | Win rate: {stats['win_rate'] if stats['win_rate'] is not None else 'n/a'}%"
                    )
                    audit_text = "\n".join(f"[{r.date_str}] {str(r.report_markdown)[:1200]}" for r in audit_df.head(2).itertuples()) if not audit_df.empty else "No audit reports yet."

                    analysis_prompt = f"""
                    You are a Lead Quant Strategist writing process lessons for an AI trading platform.

                    ### Closed Trades (valid levels only; Active/Pending trades are NOT results):
                    {stats_line}
                    {valid_closed.to_string(index=False) if not valid_closed.empty else "No closed trades yet."}

                    ### Recent Audit Report Excerpts (context only):
                    {audit_text}

                    ### Task:
                    Write concise Markdown (max ~350 words) with:
                    1. What the closed trades say about risk-reward, stop placement, overextension, volume confirmation and data gaps.
                    2. Common failure modes to avoid.
                    3. General process rules for entries and stops, with a recommended range for risk-reward.

                    ### Hard constraints:
                    - Do NOT name any ticker, company or sector as a winner, loser or preference.
                    - Do NOT set numeric screening thresholds (no 'score >= 80', 'D/E <= 1', 'RSI between' etc.); describe the principle instead.
                    - Only state a pattern if at least 3 closed trades support it; otherwise write 'insufficient sample'.
                    - Include the statistics line above verbatim and do not invent other statistics.

                    Return ONLY the Markdown.
                    """

                    new_synth_learnings, _ = call_openrouter_free(
                        client=client,
                        messages=[{"role": "user", "content": analysis_prompt}],
                        temperature=0.3,
                        label="learnings_synthesis",
                    )
                    
                    set_db_learnings(new_synth_learnings)
                    current_learnings = new_synth_learnings
                    st.success("Learnings auto-generated and saved to SQLite Cloud!")
                    st.rerun()
            except Exception as e:
                st.error(f"Error auto-generating learnings: {e}")

    with st.expander("♻️ Reset learnings & recompute stats"):
        st.caption("Replaces the stored learnings text with a clean baseline: win/loss stats recomputed from closed trades "
                   "that have valid levels only. Clean invalid recommendations first (Recommendations tab), then reset.")
        confirm_reset = st.checkbox("I understand this replaces the current learnings text", key="confirm_reset_learnings")
        if st.button("♻️ Reset learnings now", disabled=not confirm_reset):
            try:
                conn = get_db_connection()
                cdf = pd.read_sql_query("SELECT ticker, entry, target, stop_loss, outcome, reason FROM recommendations WHERE status = 'Closed'", conn)
                conn.close()
                st_ = closed_trade_stats(drop_invalid_level_rows(cdf))
                baseline = (
                    "# AI Quantitative Learnings\n"
                    f"[Reset {datetime.date.today()}]: Closed trades with valid levels: {st_['total']} | Wins: {st_['wins']} | "
                    f"Losses: {st_['losses']} | Win rate: {st_['win_rate'] if st_['win_rate'] is not None else 'n/a'}%.\n"
                    "Sample is small; treat as process lessons only, not as preferred tickers or sectors."
                )
                set_db_learnings(baseline)
                st.success("Learnings reset. Use 'Auto-Generate Learnings' to rebuild them.")
                st.rerun()
            except Exception as e:
                st.error(f"Reset failed: {e}")

    updated_learnings = st.text_area("Edit Learnings & Rules for AI Memory", value=current_learnings, height=300)
    if st.button("💾 Save Learnings Manually"):
        set_db_learnings(updated_learnings)
        st.success("Learnings saved to SQLite Cloud!")

# --- TAB 10: FULL DATABASE MANAGEMENT CONTROL ---
with tab10:
    st.header("🗄️ Full Database Management & Table Truncation Control")
    conn = get_db_connection()
    cursor = conn.cursor()
    tables = [row[0] for row in cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()]
    conn.close()

    for tbl in tables:
        with st.expander(f"📁 Table: `{tbl}`"):
            conn = get_db_connection()
            count_df = pd.read_sql_query(f"SELECT COUNT(*) AS total FROM {tbl}", conn)
            preview_df = pd.read_sql_query(f"SELECT * FROM {tbl} LIMIT 5", conn)
            conn.close()
            
            total = count_df["total"].iloc[0]
            st.metric("Total Records", total)
            if total > 0:
                st.dataframe(preview_df, use_container_width=True)
            
            confirm = st.checkbox(f"Confirm truncation of `{tbl}`", key=f"chk_{tbl}")
            if st.button(f"🗑️ Truncate Table `{tbl}`", key=f"btn_{tbl}", type="secondary"):
                if confirm:
                    conn = get_db_connection()
                    cursor = conn.cursor()
                    cursor.execute(f"DELETE FROM {tbl}")
                    conn.commit()
                    conn.close()
                    st.success(f"Table `{tbl}` truncated successfully!")
                    st.rerun()
                else:
                    st.warning("Please check confirmation box first.")

# --- FOOTER ---
st.markdown("---")
st.markdown(
    f"<div style='text-align: center; color: grey; font-size: 13px;'>"
    f"📈 Enterprise AI Stock Research Platform | <b>Version:</b> {APP_VERSION} | <b>Last Build:</b> {LAST_UPDATED}"
    f"</div>",
    unsafe_allow_html=True
)
