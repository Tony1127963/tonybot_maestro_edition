# triangle_breakout.py
# Detekce symetrického trojúhelníku + breakout (UP/DOWN)
# Vstup: DataFrame s kolonkami: time (nepovinné), open, high, low, close, (volume nepovinné)
# Autor: Tonybot helper

from dataclasses import dataclass
import numpy as np
import pandas as pd


# ---------- Pomocné indikátory (bez TA-Lib) ----------

def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = (delta.where(delta > 0, 0.0)).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(period).mean()
    rs = gain / (loss.replace(0, np.nan))
    out = 100 - (100 / (1 + rs))
    return out.fillna(50)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


# ---------- Konfigurace ----------

@dataclass(frozen=True)
class TriangleCfg:
    # kolik svíček použít pro „tělo“ trianglu
    window: int = 80
    # kolik bodů z horní/dolní části použít do regresí (percentil)
    upper_quantile: float = 0.70
    lower_quantile: float = 0.30
    # požadované „zužování“ (šířka na konci musí být o X % menší než na začátku)
    narrowing_min_ratio: float = 0.75
    # minimální relativní šířka (aby to fakt bylo sevřené)
    max_end_width_pct: float = 0.003  # 0.3 %
    # breakout filtry
    atr_period: int = 14
    rsi_period: int = 14
    rsi_overbought: int = 75
    rsi_oversold: int = 25
    # jak velká má být breakout svíčka
    min_breakout_body_atr: float = 0.7    # tělo svíčky >= 0.7×ATR
    # buffer nad/po trendline (aby to nebyl jen dotyk)
    breakout_buffer_atr: float = 0.2      # 0.2×ATR
    # SL/TP
    sl_atr_mult: float = 1.2              # SL pod/na druhé straně trianglu
    tp_height_mult: float = 1.0           # TP = výška trianglu × 1.0 (můžeš 1.2 apod.)

CFG_TRIANGLE = TriangleCfg()


# ---------- Jádro: detekce trianglu + breakout ----------

def _fit_line(x: np.ndarray, y: np.ndarray):
    # Vrací (a, b) pro y = a*x + b
    if len(x) < 2:
        return None, None
    a, b = np.polyfit(x, y, 1)
    return a, b


def _line_value(a: float, b: float, x: float) -> float:
    return float(a * x + b)


def detect_triangle_breakout(df: pd.DataFrame, cfg: TriangleCfg = CFG_TRIANGLE) -> dict:
    """Vrací dict se stavem patternu a případným obchodem."""
    if len(df) < max(cfg.window, cfg.atr_period) + 5:
        return {"detected": False, "reason": "málo dat"}

    d = df.tail(cfg.window).copy().reset_index(drop=True)
    x = np.arange(len(d))

    # ATR, RSI
    full = df.copy()
    full["ATR"] = atr(full["high"], full["low"], full["close"], cfg.atr_period)
    full["RSI"] = rsi(full["close"], cfg.rsi_period)
    last_atr = float(full["ATR"].iloc[-1])
    last_rsi = float(full["RSI"].iloc[-1])

    # vyber body pro horní/dolní trendline
    up_mask = d["high"] >= d["high"].quantile(cfg.upper_quantile)
    lo_mask = d["low"]  <= d["low"].quantile(cfg.lower_quantile)

    a_up, b_up = _fit_line(x[up_mask.values], d["high"][up_mask].values)
    a_lo, b_lo = _fit_line(x[lo_mask.values], d["low"][lo_mask].values)
    if any(v is None for v in (a_up, b_up, a_lo, b_lo)):
        return {"detected": False, "reason": "málo bodů na regresi"}

    # podmínky trianglu: horní klesá, spodní roste
    if not (a_up < 0 and a_lo > 0):
        return {"detected": False, "reason": "není konvergence linií"}

    # zúžení šířky
    width_start = _line_value(a_up, b_up, 0) - _line_value(a_lo, b_lo, 0)
    width_end   = _line_value(a_up, b_up, len(d)-1) - _line_value(a_lo, b_lo, len(d)-1)
    price_now   = float(d["close"].iloc[-1])

    if width_end <= 0 or width_end/price_now > cfg.max_end_width_pct:
        return {"detected": False, "reason": "konec není dost úzký"}

    if not (width_end < width_start * cfg.narrowing_min_ratio):
        return {"detected": False, "reason": "nezužuje se dostatečně"}

    # breakout kontrola
    last = d.iloc[-1]
    prev = d.iloc[-2]
    x_end = len(d)-1
    up_line_now = _line_value(a_up, b_up, x_end)
    lo_line_now = _line_value(a_lo, b_lo, x_end)

    body = abs(last["close"] - last["open"])
    up_break = (last["close"] > up_line_now + cfg.breakout_buffer_atr * last_atr) and (body >= cfg.min_breakout_body_atr * last_atr)
    dn_break = (last["close"] < lo_line_now - cfg.breakout_buffer_atr * last_atr) and (body >= cfg.min_breakout_body_atr * last_atr)

    breakout = None
    if up_break and last_rsi < 90:  # necháme prostor
        breakout = "up"
    elif dn_break and last_rsi > 10:
        breakout = "down"

    if breakout is None:
        return {
            "detected": True,
            "breakout": None,
            "upper_line": (float(a_up), float(b_up)),
            "lower_line": (float(a_lo), float(b_lo)),
            "width_end": float(width_end),
            "reason": "zatím bez potvrzeného průrazu",
        }

    # SL/TP výpočet
    # výška trianglu = největší rozdíl up/low v okně
    tri_height = float((d["high"].max() - d["low"].min()))
    # konzervativně: vezmeme min(tri_height, 2*ATR) – klidně uprav
    proj_height = float(cfg.tp_height_mult * min(tri_height, 2.0 * last_atr))

    entry = float(last["close"])
    if breakout == "up":
        sl = min(float(last["low"]), lo_line_now) - cfg.sl_atr_mult * last_atr * 0.0  # můžeš dát −0.2×ATR buffer
        tp = entry + proj_height
    else:
        sl = max(float(last["high"]), up_line_now) + cfg.sl_atr_mult * last_atr * 0.0
        tp = entry - proj_height

    # bezpečnostní RSI filtr (nepovinný)
    rsi_ok = (breakout == "up" and last_rsi < cfg.rsi_overbought) or (breakout == "down" and last_rsi > cfg.rsi_oversold)

    return {
        "detected": True,
        "pattern": "triangle",
        "breakout": breakout,
        "entry": entry,
        "sl": float(sl),
        "tp": float(tp),
        "atr": last_atr,
        "rsi": last_rsi,
        "upper_line": (float(a_up), float(b_up)),
        "lower_line": (float(a_lo), float(b_lo)),
        "width_start": float(width_start),
        "width_end": float(width_end),
        "rsi_ok": bool(rsi_ok),
    }


# ---------- Výstup pro voting / signál ----------

def triangle_to_voting(df: pd.DataFrame, cfg: TriangleCfg = CFG_TRIANGLE) -> dict:
    """
    Vrátí voting balíček:
      vote_points: +2 při potvrzeném breakoutu, jinak 0
      decision:    ENTRY LONG / ENTRY SHORT / HOLD
      meta:        entry/sl/tp + důvody
    """
    res = detect_triangle_breakout(df, cfg)

    if not res.get("detected", False):
        return {
            "vote_points": 0,
            "decision": "HOLD",
            "reason": res.get("reason", "not_detected"),
            "meta": res
        }

    if res.get("breakout") is None:
        return {"vote_points": 0, "decision": "HOLD", "reason": "pattern_bez_prurazu", "meta": res}

    direction = "LONG" if res["breakout"] == "up" else "SHORT"
    decision = f"ENTRY {direction}"

    # body do votingu (můžeš změnit váhu)
    vote = 2
    # lehké snížení, když RSI už je extrém
    if not res.get("rsi_ok", True):
        vote = 1

    return {
        "vote_points": vote,
        "decision": decision,
        "reason": "triangle_breakout_confirmed",
        "meta": {
            "entry": res["entry"],
            "sl": res["sl"],
            "tp": res["tp"],
            "atr": res["atr"],
            "rsi": res["rsi"],
            "width_end": res["width_end"],
        },
    }
