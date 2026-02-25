#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════╗
║        🤖 CRYPTO MULTI-TIMEFRAME TRADING BOT  v2               ║
║        Alertas Telegram con Price Action + Filtros avanzados    ║
╚══════════════════════════════════════════════════════════════════╝
"""

import requests
import pandas as pd
import numpy as np
import schedule
import time
import logging
from datetime import datetime, timezone, timedelta
from dataclasses import dataclass, field
from typing import Optional

# ════════════════════════════════════════════════
#  ⚙️  CONFIGURACIÓN
# ════════════════════════════════════════════════

BOT_TOKEN = "8224803417:AAEOnuSm4JFjXUDyWVUh5tyl6Pb7_n9--FQ"
CHAT_ID   = "581768343"

SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "ADAUSDT",
    "LINKUSDT", "XMRUSDT", "HBARUSDT"
]



# Factor de corrección Binance Futures → Margex (ajustar según diferencias observadas)
PRICE_CORRECTION = {
    "BTCUSDT":  1.001,
    "ETHUSDT":  1.013,
    "BNBUSDT":  1.026,
    "SOLUSDT":  1.017,
    "ADAUSDT":  1.023,
    "LINKUSDT": 1.020,
    "XMRUSDT":  1.010,
    "HBARUSDT": 1.005,
}

COINGECKO_IDS = {
    "BTCUSDT":  "bitcoin",
    "ETHUSDT":  "ethereum",
    "BNBUSDT":  "binancecoin",
    "SOLUSDT":  "solana",
    "ADAUSDT":  "cardano",
    "LINKUSDT": "chainlink",
    "XMRUSDT":  "monero",
    "HBARUSDT": "hedera-hashgraph",
}

TIMEFRAMES = {
    "1d":  {"label": "Diario",  "weight": 0.30},
    "4h":  {"label": "4 Horas", "weight": 0.25},
    "1h":  {"label": "1 Hora",  "weight": 0.20},
    "15m": {"label": "15 Min",  "weight": 0.15},
    "5m":  {"label": "5 Min",   "weight": 0.10},
}

MIN_PROBABILITY        = 80     # Mínimo % para enviar alerta
MIN_RR                 = 1.2    # Risk/Reward mínimo
SCAN_INTERVAL_MINUTES  = 5      # Frecuencia de escaneo en minutos
SL_ATR_MULT            = 1.5    # Multiplicador ATR para SL
TP_ATR_MULT            = 2.5    # Multiplicador ATR para TP
MIN_SL_PCT             = 0.01   # SL mínimo 1% del precio
MAX_ENTRY_DRIFT_PCT    = 0.5    # % máx entre precio real y entrada calculada
COOLDOWN_SECONDS       = 7200   # 2 horas cooldown por símbolo/dirección
PROB_UPGRADE_THRESHOLD = 10     # Puntos extra mínimos para actualizar señal
DEBUG                  = True   # Mostrar puntuaciones en terminal
TZ_OFFSET              = 1      # UTC+1 hora española

# ════════════════════════════════════════════════

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)
sent_alerts: dict = {}
ES_TZ = timezone(timedelta(hours=TZ_OFFSET))


@dataclass
class Signal:
    symbol:      str
    direction:   str
    pattern:     str
    entry:       float
    sl:          float
    tp:          float
    probability: float
    rr:          float
    timeframe:   str
    confluences: list = field(default_factory=list)
    trend_bias:  str = "NEUTRAL"
    timestamp:   str = ""

    def __post_init__(self):
        self.timestamp = datetime.now(ES_TZ).strftime("%Y-%m-%d %H:%M (ES)")


class BinanceClient:
    BASE = "https://fapi.binance.com/fapi/v1"

    @staticmethod
    def klines(symbol, interval, limit=200):
        try:
            r = requests.get(
                f"{BinanceClient.BASE}/klines",
                params={"symbol": symbol, "interval": interval, "limit": limit},
                timeout=10
            )
            r.raise_for_status()
            cols = ["open_time","open","high","low","close","volume",
                    "close_time","quote_vol","trades","tbbase","tbquote","ignore"]
            df = pd.DataFrame(r.json(), columns=cols)
            for c in ["open","high","low","close","volume"]:
                df[c] = df[c].astype(float)
            df["dt"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
            return df.reset_index(drop=True)
        except Exception as e:
            log.warning(f"[Binance] {symbol} {interval}: {e}")
            return None

    @staticmethod
    def live_price(symbol: str) -> Optional[float]:
        """Precio real desde CoinGecko (más cercano a Margex)."""
        cg_id = COINGECKO_IDS.get(symbol)
        if not cg_id:
            return None
        try:
            r = requests.get(
                f"https://api.coingecko.com/api/v3/simple/price",
                params={"ids": cg_id, "vs_currencies": "usd"},
                timeout=5
            )
            r.raise_for_status()
            return float(r.json()[cg_id]["usd"])
        except Exception as e:
            log.warning(f"[CoinGecko] Precio live {symbol}: {e}")
            return None


class Indicators:

    @staticmethod
    def ema(s, n):
        return s.ewm(span=n, adjust=False).mean()

    @staticmethod
    def rsi(s, n=14):
        d = s.diff()
        g = d.clip(lower=0).rolling(n).mean()
        l = (-d.clip(upper=0)).rolling(n).mean()
        return 100 - 100 / (1 + g / l)

    @staticmethod
    def atr(df, n=14):
        hl = df["high"] - df["low"]
        hc = (df["high"] - df["close"].shift()).abs()
        lc = (df["low"]  - df["close"].shift()).abs()
        tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
        return tr.rolling(n).mean()

    @staticmethod
    def macd(s, fast=12, slow=26, sig=9):
        m = Indicators.ema(s, fast) - Indicators.ema(s, slow)
        signal = Indicators.ema(m, sig)
        return m, signal, m - signal


class PatternDetector:

    @staticmethod
    def _swings(df, n=5):
        highs, lows = [], []
        for i in range(n, len(df) - n):
            if df["high"].iloc[i] == df["high"].iloc[i-n:i+n+1].max():
                highs.append((i, df["high"].iloc[i]))
            if df["low"].iloc[i] == df["low"].iloc[i-n:i+n+1].min():
                lows.append((i, df["low"].iloc[i]))
        return highs, lows

    @staticmethod
    def double_top(df):
        highs, lows = PatternDetector._swings(df)
        if len(highs) < 2 or len(lows) < 1:
            return None
        h1_i, h1 = highs[-2]
        h2_i, h2 = highs[-1]
        if abs(h1 - h2) / h1 > 0.015:
            return None
        valley_lows = [l for l in lows if h1_i < l[0] < h2_i]
        if not valley_lows:
            return None
        neckline = min(v[1] for v in valley_lows)
        if df["close"].iloc[-1] < neckline:
            return {"pattern": "Doble Techo 🔴", "direction": "SELL", "score": 75}
        return None

    @staticmethod
    def double_bottom(df):
        highs, lows = PatternDetector._swings(df)
        if len(lows) < 2 or len(highs) < 1:
            return None
        l1_i, l1 = lows[-2]
        l2_i, l2 = lows[-1]
        if abs(l1 - l2) / l1 > 0.015:
            return None
        peak_highs = [h for h in highs if l1_i < h[0] < l2_i]
        if not peak_highs:
            return None
        neckline = max(h[1] for h in peak_highs)
        if df["close"].iloc[-1] > neckline:
            return {"pattern": "Doble Suelo 🟢", "direction": "BUY", "score": 75}
        return None

    @staticmethod
    def bull_flag(df):
        if len(df) < 30:
            return None
        impulse = df.iloc[-25:-10]
        flag    = df.iloc[-10:]
        imp_ret  = (impulse["close"].iloc[-1] - impulse["close"].iloc[0]) / impulse["close"].iloc[0]
        flag_ret = (flag["close"].iloc[-1] - flag["close"].iloc[0]) / flag["close"].iloc[0]
        if imp_ret < 0.02:
            return None
        if not (-0.01 > flag_ret > -0.05):
            return None
        if flag["volume"].mean() > impulse["volume"].mean() * 0.8:
            return None
        return {"pattern": "Bandera Alcista 🚩🟢", "direction": "BUY", "score": 70}

    @staticmethod
    def bear_flag(df):
        if len(df) < 30:
            return None
        impulse = df.iloc[-25:-10]
        flag    = df.iloc[-10:]
        imp_ret  = (impulse["close"].iloc[-1] - impulse["close"].iloc[0]) / impulse["close"].iloc[0]
        flag_ret = (flag["close"].iloc[-1] - flag["close"].iloc[0]) / flag["close"].iloc[0]
        if imp_ret > -0.02:
            return None
        if not (0.01 < flag_ret < 0.05):
            return None
        if flag["volume"].mean() > impulse["volume"].mean() * 0.8:
            return None
        return {"pattern": "Bandera Bajista 🚩🔴", "direction": "SELL", "score": 70}

    @staticmethod
    def hch(df):
        highs, lows = PatternDetector._swings(df, n=4)
        if len(highs) < 3 or len(lows) < 2:
            return None
        h_l, h_c, h_r = highs[-3], highs[-2], highs[-1]
        if not (h_c[1] > h_l[1] and h_c[1] > h_r[1]):
            return None
        if abs(h_l[1] - h_r[1]) / h_l[1] > 0.03:
            return None
        v_lows = [l for l in lows if h_l[0] < l[0] < h_r[0]]
        if len(v_lows) < 2:
            return None
        neckline = np.mean([l[1] for l in v_lows])
        if df["close"].iloc[-1] < neckline:
            return {"pattern": "HCH (Techo) 🔴", "direction": "SELL", "score": 80}
        return None

    @staticmethod
    def hch_inv(df):
        highs, lows = PatternDetector._swings(df, n=4)
        if len(lows) < 3 or len(highs) < 2:
            return None
        l_l, l_c, l_r = lows[-3], lows[-2], lows[-1]
        if not (l_c[1] < l_l[1] and l_c[1] < l_r[1]):
            return None
        if abs(l_l[1] - l_r[1]) / l_l[1] > 0.03:
            return None
        v_highs = [h for h in highs if l_l[0] < h[0] < l_r[0]]
        if len(v_highs) < 2:
            return None
        neckline = np.mean([h[1] for h in v_highs])
        if df["close"].iloc[-1] > neckline:
            return {"pattern": "HCH Invertido 🟢", "direction": "BUY", "score": 80}
        return None

    @staticmethod
    def ascending_triangle(df):
        if len(df) < 30:
            return None
        recent = df.iloc[-30:]
        resistance = recent["high"].max()
        lows_s = recent["low"].rolling(5).min().dropna()
        slope = np.polyfit(range(len(lows_s)), lows_s.values, 1)[0]
        if slope <= 0:
            return None
        if recent["close"].iloc[-1] > resistance * 0.98:
            return {"pattern": "Triángulo Ascendente 📐🟢", "direction": "BUY", "score": 68}
        return None

    @staticmethod
    def descending_triangle(df):
        if len(df) < 30:
            return None
        recent = df.iloc[-30:]
        support = recent["low"].min()
        highs_s = recent["high"].rolling(5).max().dropna()
        slope = np.polyfit(range(len(highs_s)), highs_s.values, 1)[0]
        if slope >= 0:
            return None
        if recent["close"].iloc[-1] < support * 1.02:
            return {"pattern": "Triángulo Descendente 📐🔴", "direction": "SELL", "score": 68}
        return None

    @staticmethod
    def breakout(df):
        if len(df) < 20:
            return None
        cons = df.iloc[-20:-1]
        rng_high = cons["high"].max()
        rng_low  = cons["low"].min()
        close    = df["close"].iloc[-1]
        vol_avg  = cons["volume"].mean()
        vol_now  = df["volume"].iloc[-1]
        if close > rng_high * 1.002 and vol_now > vol_avg * 1.3:
            return {"pattern": "Breakout Alcista ⚡🟢", "direction": "BUY", "score": 72}
        if close < rng_low * 0.998 and vol_now > vol_avg * 1.3:
            return {"pattern": "Breakout Bajista ⚡🔴", "direction": "SELL", "score": 72}
        return None

    @staticmethod
    def rsi_divergence(df):
        if len(df) < 30:
            return None
        close = df["close"]
        rsi_s = Indicators.rsi(close)
        p_min1 = close.iloc[-20:-10].min()
        p_min2 = close.iloc[-10:].min()
        r_min1 = rsi_s.iloc[-20:-10].min()
        r_min2 = rsi_s.iloc[-10:].min()
        if p_min2 < p_min1 and r_min2 > r_min1 and r_min2 < 45:
            return {"pattern": "Divergencia RSI Alcista 📈", "direction": "BUY", "score": 73}
        p_max1 = close.iloc[-20:-10].max()
        p_max2 = close.iloc[-10:].max()
        r_max1 = rsi_s.iloc[-20:-10].max()
        r_max2 = rsi_s.iloc[-10:].max()
        if p_max2 > p_max1 and r_max2 < r_max1 and r_max2 > 55:
            return {"pattern": "Divergencia RSI Bajista 📉", "direction": "SELL", "score": 73}
        return None

    @staticmethod
    def ema_crossover(df):
        if len(df) < 55:
            return None
        close = df["close"]
        e20 = Indicators.ema(close, 20)
        e50 = Indicators.ema(close, 50)
        if e20.iloc[-2] < e50.iloc[-2] and e20.iloc[-1] > e50.iloc[-1]:
            return {"pattern": "Cruce EMA 20/50 Alcista ✨🟢", "direction": "BUY", "score": 65}
        if e20.iloc[-2] > e50.iloc[-2] and e20.iloc[-1] < e50.iloc[-1]:
            return {"pattern": "Cruce EMA 20/50 Bajista ✨🔴", "direction": "SELL", "score": 65}
        return None

    @staticmethod
    def run_all(df):
        found = []
        for fn in [
            PatternDetector.double_top,
            PatternDetector.double_bottom,
            PatternDetector.bull_flag,
            PatternDetector.bear_flag,
            PatternDetector.hch,
            PatternDetector.hch_inv,
            PatternDetector.ascending_triangle,
            PatternDetector.descending_triangle,
            PatternDetector.breakout,
            PatternDetector.rsi_divergence,
            PatternDetector.ema_crossover,
        ]:
            result = fn(df)
            if result:
                found.append(result)
        return found


class MultiTimeframeAnalyzer:

    def __init__(self, symbol):
        self.symbol = symbol
        self.data   = {}

    def load_all(self):
        for tf in TIMEFRAMES:
            df = BinanceClient.klines(self.symbol, tf, limit=200)
            if df is not None:
                self.data[tf] = df

    def trend_bias(self, df):
        close = df["close"]
        e20   = Indicators.ema(close, 20).iloc[-1]
        e50   = Indicators.ema(close, 50).iloc[-1]
        e200  = Indicators.ema(close, 200).iloc[-1] if len(close) >= 200 else e50
        price = close.iloc[-1]
        bull  = sum([price > e20, e20 > e50, e50 > e200])
        if bull >= 3:
            return "BULLISH"
        if bull <= 1:
            return "BEARISH"
        return "NEUTRAL"

    def htf_score(self, direction):
        score = 0
        confluences = []
        for tf in ["1d", "4h", "1h", "15m"]:
            if tf not in self.data:
                continue
            df    = self.data[tf]
            bias  = self.trend_bias(df)
            rsi_v = Indicators.rsi(df["close"]).iloc[-1]
            ml, ms, _ = Indicators.macd(df["close"])
            macd_bull = ml.iloc[-1] > ms.iloc[-1]
            w = TIMEFRAMES[tf]["weight"]

            if direction == "BUY":
                if bias == "BULLISH":
                    score += w * 100
                    confluences.append(f"✅ {TIMEFRAMES[tf]['label']}: Tendencia alcista")
                elif bias == "BEARISH":
                    score -= w * 30
                    confluences.append(f"⚠️ {TIMEFRAMES[tf]['label']}: Contratendencia bajista")
                if rsi_v < 40:
                    score += 5
                    confluences.append(f"📊 {TIMEFRAMES[tf]['label']}: RSI sobreventa ({rsi_v:.0f})")
                if macd_bull:
                    score += 3
            else:
                if bias == "BEARISH":
                    score += w * 100
                    confluences.append(f"✅ {TIMEFRAMES[tf]['label']}: Tendencia bajista")
                elif bias == "BULLISH":
                    score -= w * 30
                    confluences.append(f"⚠️ {TIMEFRAMES[tf]['label']}: Contratendencia alcista")
                if rsi_v > 60:
                    score += 5
                    confluences.append(f"📊 {TIMEFRAMES[tf]['label']}: RSI sobrecompra ({rsi_v:.0f})")
                if not macd_bull:
                    score += 3

        return max(0, min(100, score)), confluences

    def analyze(self):
        self.load_all()
        if "5m" not in self.data:
            return None

        df5     = self.data["5m"]
        price   = df5["close"].iloc[-1]
        atr_val = Indicators.atr(df5).iloc[-1]

        patterns_5m  = PatternDetector.run_all(df5)
        patterns_15m = PatternDetector.run_all(self.data["15m"]) if "15m" in self.data else []

        if not patterns_5m:
            if DEBUG:
                log.info(f"  {self.symbol}: Sin patrones en 5m")
            return None

        best      = max(patterns_5m, key=lambda p: p["score"])
        direction = best["direction"]

        # Filtro momentum: no entrar contra 4/5 velas consecutivas
        closes = df5["close"].iloc[-5:].values
        opens  = df5["open"].iloc[-5:].values
        bull_c = sum(1 for i in range(5) if closes[i] > opens[i])
        bear_c = sum(1 for i in range(5) if closes[i] < opens[i])

        if direction == "SELL" and bull_c >= 4:
            if DEBUG:
                log.info(f"  {self.symbol}: ⛔ Momentum alcista ({bull_c}/5 velas verdes) — SELL bloqueada")
            return None
        if direction == "BUY" and bear_c >= 4:
            if DEBUG:
                log.info(f"  {self.symbol}: ⛔ Momentum bajista ({bear_c}/5 velas rojas) — BUY bloqueada")
            return None

        # Filtro volumen: no entrar si hay volumen anormalmente alto (momentum fuerte)
        vol_avg   = df5["volume"].iloc[-20:].mean()
        vol_last3 = df5["volume"].iloc[-3:].mean()
        if vol_last3 > vol_avg * 2.0:
            if DEBUG:
                log.info(f"  {self.symbol}: ⛔ Volumen anormal ({vol_last3/vol_avg:.1f}x media) — señal bloqueada")
            return None

        bonus = 10 if any(p["direction"] == direction for p in patterns_15m) else 0
        htf_sc, confluences = self.htf_score(direction)
        total = min(100, best["score"] * 0.4 + htf_sc * 0.5 + bonus * 0.1)

        if DEBUG:
            log.info(f"  {self.symbol} | {best['pattern']} | Base:{best['score']} HTF:{htf_sc:.1f} Total:{total:.1f}%")

        if total < MIN_PROBABILITY:
            return None

        # SL y TP con mínimo garantizado del 1%
        sl_dist = max(atr_val * SL_ATR_MULT, price * MIN_SL_PCT)
        tp_dist = sl_dist * (TP_ATR_MULT / SL_ATR_MULT)

        # Aplicar corrección de precio Binance → Margex
        correction = PRICE_CORRECTION.get(self.symbol, 1.0)
        if direction == "BUY":
            entry = price * correction
            sl    = entry - sl_dist * correction
            tp    = entry + tp_dist * correction
        else:
            entry = price * correction
            sl    = entry + sl_dist * correction
            tp    = entry - tp_dist * correction

        rr = abs(tp - entry) / abs(sl - entry)
        if rr < MIN_RR:
            return None

        return Signal(
            symbol=self.symbol,
            direction=direction,
            pattern=best["pattern"],
            entry=entry,
            sl=sl,
            tp=tp,
            probability=round(total, 1),
            rr=round(rr, 2),
            timeframe="5m",
            confluences=confluences,
            trend_bias=self.trend_bias(self.data.get("1h", df5)),
        )


class TelegramBot:
    BASE = f"https://api.telegram.org/bot{BOT_TOKEN}"

    @staticmethod
    def send(message):
        try:
            r = requests.post(
                f"{TelegramBot.BASE}/sendMessage",
                json={"chat_id": CHAT_ID, "text": message, "parse_mode": "HTML"},
                timeout=10
            )
            return r.status_code == 200
        except Exception as e:
            log.error(f"Telegram error: {e}")
            return False

    @staticmethod
    def fmt(p):
        if p < 0.1:
            return f"{p:.5f}"
        elif p < 1:
            return f"{p:.4f}"
        elif p < 50:
            return f"{p:.3f}"
        else:
            return f"{p:.2f}"

    @staticmethod
    def format_signal(sig, live_price=None):
        d_icon = "🟢 COMPRA (LONG)" if sig.direction == "BUY" else "🔴 VENTA (SHORT)"
        t_icon = {"BULLISH": "📈", "BEARISH": "📉", "NEUTRAL": "➡️"}.get(sig.trend_bias, "➡️")
        bar    = "█" * int(sig.probability / 10) + "░" * (10 - int(sig.probability / 10))
        conf   = "\n".join(f"  {c}" for c in sig.confluences[:5]) or "  —"
        f      = TelegramBot.fmt

        price_line = ""
        if live_price:
            diff = ((live_price - sig.entry) / sig.entry) * 100
            price_line = f"📡 <b>Precio ahora:</b> <code>{f(live_price)}</code> ({diff:+.2f}%)\n"

        return (
            f"━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"🤖 <b>SEÑAL DE TRADING</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
            f"🪙 <b>Par:</b> {sig.symbol}\n"
            f"📐 <b>Patrón:</b> {sig.pattern}\n"
            f"⏱ <b>Temporalidad:</b> {sig.timeframe}\n"
            f"{d_icon}\n\n"
            f"💵 <b>ENTRADA:</b>     <code>{f(sig.entry)}</code>\n"
            f"🛑 <b>STOP LOSS:</b>   <code>{f(sig.sl)}</code>\n"
            f"🎯 <b>TAKE PROFIT:</b> <code>{f(sig.tp)}</code>\n"
            f"⚖️ <b>R/R:</b> 1 : {sig.rr}\n\n"
            f"📊 <b>Probabilidad:</b> {sig.probability}%\n"
            f"   [{bar}]\n\n"
            f"{t_icon} <b>Sesgo 1H:</b> {sig.trend_bias}\n\n"
            f"🔍 <b>Confluencias HTF:</b>\n{conf}\n\n"
            f"{price_line}"
            f"🕒 {sig.timestamp}\n"
            f"⏰ <b>Válida:</b> ~15 min tras emisión\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"⚠️ <i>No es consejo financiero. Gestiona tu riesgo.</i>"
        )

    @staticmethod
    def send_signal(sig, live_price=None):
        ok = TelegramBot.send(TelegramBot.format_signal(sig, live_price))
        if ok:
            log.info(f"✅ Alerta enviada: {sig.symbol} {sig.direction} ({sig.probability}%)")
        return ok

    @staticmethod
    def send_startup():
        TelegramBot.send(
            "🤖 <b>Crypto Trading Bot v2 iniciado</b>\n\n"
            "📋 <b>Pares:</b>\n" +
            "\n".join(f"  • {s}" for s in SYMBOLS) +
            f"\n\n⏱ Escaneo cada {SCAN_INTERVAL_MINUTES} min"
            f"\n🎯 Probabilidad mínima: {MIN_PROBABILITY}%"
            f"\n⚖️ R/R mínimo: {MIN_RR}"
            f"\n🛡️ SL mínimo: {int(MIN_SL_PCT*100)}% del precio"
            f"\n🔍 Filtro precio real: ±{MAX_ENTRY_DRIFT_PCT}%"
            f"\n⏳ Cooldown: {int(COOLDOWN_SECONDS/3600)}h por símbolo\n\n"
            "✅ Bot activo..."
        )


def scan_market():
    log.info(f"🔍 Escaneando {len(SYMBOLS)} pares...")
    found = 0

    for symbol in SYMBOLS:
        try:
            sig = MultiTimeframeAnalyzer(symbol).analyze()
            if sig is None:
                continue

            # Verificar precio REAL en tiempo real
            live_price = BinanceClient.live_price(symbol)
            if live_price is None:
                log.warning(f"  {symbol}: Sin precio real, señal descartada")
                continue

            drift = abs(live_price - sig.entry) / sig.entry * 100
            if drift > MAX_ENTRY_DRIFT_PCT:
                log.info(f"  {symbol}: ❌ Precio real {live_price:.5f} vs entrada {sig.entry:.5f} — diferencia {drift:.2f}% > {MAX_ENTRY_DRIFT_PCT}%")
                continue

            log.info(f"  {symbol}: ✓ Precio OK (diferencia {drift:.2f}%)")

            # Cooldown y filtro de duplicados
            key  = f"{symbol}_{sig.direction}"
            now  = time.time()
            prev = sent_alerts.get(key)

            if prev and (now - prev["time"]) < COOLDOWN_SECONDS:
                prev_drift = abs(sig.entry - prev["entry"]) / prev["entry"] * 100
                if prev_drift > MAX_ENTRY_DRIFT_PCT:
                    log.info(f"  {symbol}: Señal anterior invalidada por movimiento ({prev_drift:.2f}%)")
                elif sig.probability > prev["prob"] + PROB_UPGRADE_THRESHOLD:
                    log.info(f"  {symbol}: ⬆️ Actualizada {prev['prob']}% → {sig.probability}%")
                else:
                    log.info(f"  {symbol}: ⏳ Cooldown — {prev['prob']}% activa, nueva {sig.probability}% no mejora suficiente")
                    continue

            TelegramBot.send_signal(sig, live_price)
            sent_alerts[key] = {
                "time":    now,
                "prob":    sig.probability,
                "pattern": sig.pattern,
                "entry":   sig.entry
            }
            found += 1
            time.sleep(1)

        except Exception as e:
            log.error(f"  {symbol}: Error → {e}")

    log.info(f"✅ Escaneo completo. {found} señales enviadas.\n")


def main():
    log.info("🚀 Iniciando Crypto Trading Bot v2...")
    TelegramBot.send_startup()
    scan_market()
    schedule.every(SCAN_INTERVAL_MINUTES).minutes.do(scan_market)
    log.info(f"⏰ Bot activo. Escaneando cada {SCAN_INTERVAL_MINUTES} minutos.")
    while True:
        schedule.run_pending()
        time.sleep(30)


if __name__ == "__main__":
    main()
