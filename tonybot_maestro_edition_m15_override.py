#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import os, time, math, argparse, csv, traceback
from dataclasses import dataclass, field, fields
from typing import Dict, Any, List, Deque, Optional
from collections import deque
from pathlib import Path

import pandas as pd
import numpy as np
import requests

# ====== .env podpora (bezpečné načtení tokenů) ======
def _load_dotenv():
    p = Path(__file__).resolve().parent / ".env"
    if p.exists():
        for line in p.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())
_load_dotenv()


# ====== Telegram notifications ======
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()  # nastav v .env
_TELEGRAM_CHAT_ID_RAW = os.getenv("TELEGRAM_CHAT_ID", "").strip()
try:
    TELEGRAM_CHAT_ID = int(_TELEGRAM_CHAT_ID_RAW) if _TELEGRAM_CHAT_ID_RAW else 0
except Exception:
    TELEGRAM_CHAT_ID = 0

def send_telegram(msg: str):
    """Send a text message to Telegram chat if token+chat_id are configured."""
    try:
        if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
            return  # not configured; silently skip
        if len(msg) > 4000:
            msg = msg[:3990] + "..."
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        data = {"chat_id": TELEGRAM_CHAT_ID, "text": msg}
        requests.post(url, data=data, timeout=5)
    except Exception as e:
        print("Telegram error:", e)

# ====== OANDA REST ======
try:
    from oandapyV20 import API
    from oandapyV20.endpoints.instruments import InstrumentsCandles
    from oandapyV20.endpoints.orders import OrderCreate
    from oandapyV20.endpoints.trades import OpenTrades, TradeClose
    try:
        from oandapyV20.endpoints.trades import TradeCRCDO
        _HAS_TRADECRCDO = True
    except Exception:
        _HAS_TRADECRCDO = False
except Exception as e:
    raise SystemExit("Chybí oandapyV20. Nainstaluj: pip install oandapyV20") from e

# ====== API config ======
OANDA_API_TOKEN   = os.getenv("OANDA_API_TOKEN", "8a0c2c902f4b1c2b3e684283960c47ae-ae95fccabe7eccea7661a061e8314372")
OANDA_ACCOUNT_ID  = os.getenv("OANDA_ACCOUNT_ID", "101-001-35743302-001")
OANDA_ENV         = os.getenv("OANDA_ENV", "practice")  # nebo "live"

# ====== Maestro + indikátory ======
# (ponech názvy, pokud je máš jinak, dej vědět)
from maestro_smart_v_3 import Maestro, Context, Indicators
from indicators_v_3 import build_features_for_index, atr as atr_series
from triangle_breakout import triangle_to_voting, CFG_TRIANGLE

# ====== ANSI ======
RESET = "\x1b[0m"; ANSI_GREEN = "\x1b[32m"; ANSI_RED="\x1b[31m"; ANSI_GREY="\x1b[90m"; ANSI_YEL="\x1b[33m"

def _color_for(action: str, direction: str | None = None) -> str:
    a = (action or "").upper()
    if a.startswith("ENTRY"):
        return ANSI_GREEN if (direction or "").upper() == "LONG" else ANSI_RED
    if a in ("HOLD", "HOLD_OPEN", "NO_TRADE"): return ANSI_GREY
    if "WARNING" in a or "WAIT" in a: return ANSI_YEL
    return ""

def _fmt_decision_line(instrument: str, tf: str, dec: dict, extra: str = "") -> str:
    action = dec.get("action", "HOLD")
    direction = dec.get("direction") or ""
    score = float(dec.get("score", 0.0))
    need  = float(dec.get("min_needed", 0.0))
    why   = str(dec.get("why", ""))
    col = _color_for(action, direction)
    act = f"{action} {direction}".strip()
    msg = f"📈 {instrument} {tf} | {act} | score={score:.2f}/{need:.2f}"
    if why:
        short = why.split("|")[0].strip()
        if len(short) > 80: short = short[:77] + "..."
        msg += f" — {short}"
    if extra:
        msg += f" {extra}"
    return f"{col}{msg}{RESET}" if col else msg

def pip_precision(instrument: str) -> int:
    return 3 if "JPY" in instrument else 5

def pip_size(instrument: str) -> float:
    return 0.001 if "JPY" in instrument else 0.00001

def median(lst):
    if not lst: return None
    a = sorted(lst); n = len(a); m = n//2
    return a[m] if n % 2 else 0.5*(a[m-1]+a[m])

def _append_csv(path: str, row: dict):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    header = list(row.keys())
    exists = os.path.exists(path)
    with open(path, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=header)
        if not exists: w.writeheader()
        w.writerow(row)


def _last_rsi_pair(prices, period=14):
    import numpy as np
    arr = np.array(prices, dtype=float)
    if len(arr) < period + 3:
        return None, None
    deltas = np.diff(arr)
    gains = (deltas.clip(min=0)).astype(float)
    losses = (-deltas.clip(max=0)).astype(float)
    a = 1.0 / period
    def rma(x):
        out = np.zeros_like(x, dtype=float)
        out[0] = x[:period].mean()
        for i in range(1, len(x)):
            out[i] = a * x[i] + (1 - a) * out[i - 1]
        return out
    rs = rma(gains) / (rma(losses) + 1e-12)
    rsi = 100 - 100 / (1 + rs)
    rsi_now = float(rsi[-1]) if len(rsi) else None
    rsi_prev = float(rsi[-2]) if len(rsi) > 1 else None
    return rsi_now, rsi_prev

def should_override_m5(df, instrument: str, direction: str, atr_price: float, cfg) -> tuple[bool, dict]:
    pip = pip_size(instrument)
    if pip <= 0:
        return False, {}
    sub = df.tail(6).copy()
    if len(sub) < 6:
        return False, {}
    c0 = sub.iloc[-2]
    c1 = sub.iloc[-1]
    rng0 = float(c0['high'] - c0['low']) / pip
    rng1 = float(c1['high'] - c1['low']) / pip
    atr_pips = max(float(atr_price) / pip, 1e-9)

    cond_momentum = rng1 >= cfg.OV_MOMENTUM_CANDLE_ATR * atr_pips

    rsi_now, rsi_prev = _last_rsi_pair(df['close'].values.astype(float).tolist(), period=14)
    cond_rsi = False
    if rsi_now is not None and rsi_prev is not None:
        d = rsi_now - rsi_prev
        cond_rsi = ((direction == "LONG") and (d >= cfg.OV_RSI_JUMP) and (45 <= rsi_now <= 70)) or                    ((direction == "SHORT") and (d <= -cfg.OV_RSI_JUMP) and (30 <= rsi_now <= 55))

    recent_high = float(sub['high'][:-1].max())
    recent_low = float(sub['low'][:-1].min())
    bos_up = float(c1['close']) > recent_high + cfg.OV_BREAK_STRUCT_ATR * atr_price
    bos_dn = float(c1['close']) < recent_low - cfg.OV_BREAK_STRUCT_ATR * atr_price
    cond_bos = (direction == "LONG" and bos_up) or (direction == "SHORT" and bos_dn)

    lower_knot = float(min(c0['open'], c0['close']) - c0['low']) / pip
    upper_knot = float(c0['high'] - max(c0['open'], c0['close'])) / pip
    vshape_total = rng0 + rng1
    cond_vshape = (vshape_total >= cfg.OV_VSHAPE_TOTAL_ATR * atr_pips) and (
        (direction == "LONG" and (lower_knot >= cfg.OV_KNOT_MIN_ATR * atr_pips) and (c0['close'] < c0['open']) and (c1['close'] > c1['open'])) or
        (direction == "SHORT" and (upper_knot >= cfg.OV_KNOT_MIN_ATR * atr_pips) and (c0['close'] > c0['open']) and (c1['close'] < c1['open']))
    )

    cond_htf = bool(getattr(cfg, "HTF_ALLOW_NEUTRAL", True))

    cond_vol = False
    if 'volume' in df.columns:
        vol_series = df['volume'].tail(30).astype(float)
        if len(vol_series) >= 20:
            vol_sma = float(vol_series[:-1].mean())
            last_v = float(vol_series.iloc[-1])
            if vol_sma > 0:
                cond_vol = last_v >= cfg.OV_VOLUME_MULT * vol_sma

    flags = {
        "momentum": bool(cond_momentum),
        "rsi": bool(cond_rsi),
        "bos": bool(cond_bos),
        "vshape": bool(cond_vshape),
        "htf_tol": bool(cond_htf),
        "vol": bool(cond_vol)
    }
    count = sum(1 for v in flags.values() if v)
    core_ok = (flags["momentum"] or flags["bos"]) if getattr(cfg, "OV_REQUIRE_CORE", True) else True
    ok = bool(getattr(cfg, "OVERRIDE_ENABLED", True)) and core_ok and (count >= int(getattr(cfg, "OVERRIDE_REQUIRE", 3)))
    return ok, flags


def fetch_oanda_candles(api: API, instrument: str, granularity: str, count: int = 300):
    r = InstrumentsCandles(instrument=instrument, params={
        "granularity": granularity, "count": min(5000, max(100, count)), "price": "M",
    })
    data = api.request(r)
    out = []
    for c in data.get("candles", []):
        if not c.get("complete", False): continue
        out.append({
            "time": pd.to_datetime(c["time"]),
            "open": float(c["mid"]["o"]), "high": float(c["mid"]["h"]),
            "low":  float(c["mid"]["l"]), "close":float(c["mid"]["c"]),
            "volume": int(c.get("volume", 0)),
        })
    if not out: raise RuntimeError("Žádná svíčka z OANDA.")
    df = pd.DataFrame(out).drop_duplicates("time").sort_values("time").set_index("time")
    return df

def fetch_oanda_candles_htf(api: API, instrument: str, granularity: str, count: int = 300):
    r = InstrumentsCandles(instrument=instrument, params={
        "granularity": granularity, "count": min(5000, max(100, count)), "price": "M",
    })
    data = api.request(r)
    out = []
    for c in data.get("candles", []):
        if not c.get("complete", False): continue
        out.append(float(c["mid"]["c"]))
    return np.array(out, dtype=float) if len(out) >= 10 else None

def ema(arr: np.ndarray, period: int):
    if len(arr) < period+2: return None
    a = 2/(period+1); out = arr.astype(float).copy()
    for i in range(1,len(out)): out[i] = a*out[i] + (1-a)*out[i-1]
    return out[-1]

def rsi(arr: np.ndarray, period: int = 14):
    if len(arr) < period+2: return None
    d = np.diff(arr); up = np.where(d>0, d, 0.0); dn = np.where(d<0, -d, 0.0)
    ru = np.mean(up[-period:]); rd = np.mean(dn[-period:]); 
    if rd == 0: return 100.0
    rs = ru/rd; return 100.0 - 100.0/(1.0+rs)

def bb_width_percent(series_close: np.ndarray, period: int, k: float):
    if len(series_close) < period+2: return None
    c = series_close[-period:]
    mu = np.mean(c); std = np.std(c, ddof=1)
    if std <= 0 or mu == 0: return 0.0
    upper = mu + k*std; lower = mu - k*std
    return (upper - lower) / abs(series_close[-1]) * 100.0

def in_trade_window_utc(ts, window: tuple[str,str]) -> bool:
    if ts is None: return True
    def _hhmm(s): hh, mm = s.split(":"); from datetime import time as _t; return _t(int(hh), int(mm))
    start = _hhmm(window[0]); end = _hhmm(window[1]); t = ts.to_pydatetime().time()
    return start <= t <= end if start <= end else (t >= start or t <= end)

def fetch_spread_pips(api, account_id: str, instrument: str, pip: float):
    try:
        from oandapyV20.endpoints.pricing import PricingInfo
        r = PricingInfo(accountID=account_id, params={"instruments": instrument})
        data = api.request(r); prices = data.get("prices", [])
        if not prices: return None
        p = prices[0]; bid = float(p["bids"][0]["price"]); ask = float(p["asks"][0]["price"])
        return (ask - bid) / pip
    except Exception:
        return None

def swing_levels(df: pd.DataFrame, k: int = 3, lookback: int = 300) -> tuple[list[float], list[float]]:
    sub = df.tail(lookback); H = sub["high"].to_list(); L = sub["low"].to_list()
    sup, res = [], []; n = len(sub)
    for i in range(k, n-k):
        if all(H[i] >= H[j] for j in range(i-k, i+k+1) if j != i): res.append(H[i])
        if all(L[i] <= L[j] for j in range(i-k, i+k+1) if j != i): sup.append(L[i])
    sup = sorted(set(round(x, 5) for x in sup)); res = sorted(set(round(x, 5) for x in res))
    return sup, res

def sr_snap_tp(direction: str, entry: float, base_tp: float, atr_val: float, sup: list[float], res: list[float], front_run_atr: float, prec: int) -> float:
    buf = front_run_atr * atr_val
    if direction == "LONG":
        caps = [r - buf for r in res if r > entry]
        return round(min(base_tp, min(caps)) if caps else base_tp, prec)
    else:
        caps = [s + buf for s in sup if s < entry]
        return round(max(base_tp, max(caps)) if caps else base_tp, prec)

# ====== Config ======
@dataclass
class ControllerCfg:
    tf: str = "M15"
    poll: int = 60
    base_score: float = 2.9
    hist_min: int = 300

    SL_ATR: float = 1.8
    TP_R_MULT: float = 2.2
    SR_FRONT_ATR: float = 0.20
    USE_SR_SNAP: bool = False
    USE_CLOSE_OPPOSITE: bool = True

    instruments: list[str] = field(default_factory=lambda: [
        "EUR_USD","GBP_USD","USD_JPY","USD_CAD","AUD_USD","NZD_USD",
        "EUR_GBP","EUR_JPY","GBP_JPY","CHF_JPY","AUD_JPY","CAD_JPY",
        "EUR_AUD","EUR_CAD","EUR_NZD","GBP_AUD","GBP_CAD","GBP_NZD",
        "NZD_JPY","NZD_CAD","NZD_CHF","AUD_CAD","AUD_CHF"
    ])

    USE_HTF_BIAS: bool = True
    HTF_TF: str = "H1"
    HTF_EMA_FAST: int = 20
    HTF_EMA_SLOW: int = 50
    HTF_ALLOW_NEUTRAL: bool = True

    RISK_DYNAMIC: bool = True
    UNITS_BASE: int = 1000
    UNITS_MIN: int = 300
    UNITS_MAX: int = 3000
    SCORE_FOR_BASE: float = 3.0
    SCORE_FOR_MAX: float = 4.2

    MIN_SL_PIPS: float = 3.0
    MIN_TP_PIPS: float = 12.0
    SPREAD_FILTER_PIPS: float = 3.0
    ATR_MIN_PIPS: float = 8.0
    TP_BIDASK_ADJUST_SPREAD: float = 0.0
    TP_FRONT_RUN_EXTRA_PIPS: float = 0.0
    # --- Override (M5 test) ---
    OVERRIDE_ENABLED: bool = True
    OVERRIDE_REQUIRE: int = 4
    OV_REQUIRE_CORE: bool = True

    OV_MOMENTUM_CANDLE_ATR: float = 2.0
    OV_BREAK_STRUCT_ATR: float = 0.28
    OV_RSI_JUMP: float = 12.0
    OV_VSHAPE_TOTAL_ATR: float = 1.7
    OV_KNOT_MIN_ATR: float = 0.45
    OV_VOLUME_MULT: float = 1.3


    USE_FILTERS: bool = True
    MIN_ATR_PIPS: float = 4.0
    SPREAD_MULT: float = 2.0
    MAX_SPREAD_PIPS: float | None = None

    # --- Dynamic spread cap ---
    BASE_SPREAD_CAP_P: float = 20.0      # 20 p (2.0 pipu) - minimální hranice
    SPREAD_ATR_MULT: float = 0.6         # kolik ATR (v pipech) může mít spread


    BB_PERIOD: int = 20
    BB_K: float = 2.0
    BB_WIDTH_MIN_PC: float = 0.05
    RSI_OVERBOUGHT: int = 72
    RSI_OVERSOLD: int = 28
    ANTI_OVEREXT_ATR_MULT: float = 2.2

    USE_TIME_WINDOW: bool = False
    TRADE_WINDOW_UTC: tuple[str, str] = ("06:00","21:00")

    TRAIL_ACTIVATE_R: float = 0.8
    TRAIL_STEP_ATR: float = 0.6
    TRAIL_LOCK_MIN_R: float = 0.2
    GIVEBACK_PCT: float = 0.10
    EXIT_ON_MOMENTUM_FLIP: bool = True

    ENABLE_LOGGER: bool = True
    LOG_PATH: str = "trades_log.csv"

# ====== Autopilot ======
@dataclass
class PosTrack:
    instrument: str
    trade_id: str
    side: str
    entry: float
    sl: float
    tp: Optional[float]
    atr_entry: float
    risk_dist: float
    peak_r: float = 0.0
    last_trail_price: Optional[float] = None
    units: int = 0  # ⟵ přidáno: velikost pozice (se znaménkem dle směru)

class PosManager:
    def __init__(self, api: API, cfg: ControllerCfg):
        self.api = api
        self.cfg = cfg
        self.tracks: Dict[str, PosTrack] = {}

    def load_from_open_trades(self) -> List[PosTrack]:
        """Sync s OANDA a vrať list právě uzavřených obchodů (pro TP/SL notifikace)."""
        closed: List[PosTrack] = []
        try:
            r = OpenTrades(accountID=OANDA_ACCOUNT_ID)
            data = self.api.request(r)
            ids_live = set()
            for t in data.get("trades", []):
                tid = t.get("id") or t.get("tradeID") or t.get("tradeId")
                if tid: ids_live.add(str(tid))
            for tid in list(self.tracks.keys()):
                if tid not in ids_live:
                    closed.append(self.tracks.pop(tid))
        except Exception:
            print("⚠️ PosManager.load_from_open_trades error:\n" + traceback.format_exc())
        return closed

    def register_new(self, instrument: str, trade_id: str, side: str, entry: float, sl: float, tp: Optional[float], atr_entry: float, units: int):
        risk = abs(entry - sl)
        self.tracks[str(trade_id)] = PosTrack(
            instrument=instrument, trade_id=str(trade_id), side=side,
            entry=entry, sl=sl, tp=tp, atr_entry=float(atr_entry), risk_dist=risk, units=int(units)
        )

    def _update_sl_tp(self, trade_id: str, new_sl: Optional[float] = None, new_tp: Optional[float] = None) -> bool:
        if not _HAS_TRADECRCDO: return False
        try:
            payload = {}
            if new_sl is not None: payload["stopLoss"] = {"price": f"{new_sl:.5f}"}
            if new_tp is not None: payload["takeProfit"] = {"price": f"{new_tp:.5f}"}
            if not payload: return True
            r = TradeCRCDO(accountID=OANDA_ACCOUNT_ID, tradeID=str(trade_id), data=payload)
            self.api.request(r); return True
        except Exception:
            return False

    def _close_trade(self, trade_id: str):
        try:
            self.api.request(TradeClose(accountID=OANDA_ACCOUNT_ID, tradeID=str(trade_id), data={"units": "ALL"}))
            return True
        except Exception:
            return False

    def on_price(self, trade: PosTrack, price: float, atr_now: float):
        side = trade.side
        move = (price - trade.entry) if side == "buy" else (trade.entry - price)
        cur_r = move / max(trade.risk_dist, 1e-9)
        trade.peak_r = max(trade.peak_r, cur_r)

        if trade.peak_r >= self.cfg.TRAIL_ACTIVATE_R:
            retr = (trade.peak_r - cur_r) / max(trade.peak_r, 1e-9)
            if retr >= self.cfg.GIVEBACK_PCT:
                self._close_trade(trade.trade_id); return "CLOSE_GIVEBACK"

            step = self.cfg.TRAIL_STEP_ATR * atr_now
            ref_price = trade.last_trail_price if trade.last_trail_price is not None else trade.entry
            if abs(price - ref_price) >= step:
                if side == "buy":
                    new_sl = max(trade.sl, price - step)
                    min_lock = trade.entry + self.cfg.TRAIL_LOCK_MIN_R * trade.risk_dist
                    new_sl = max(new_sl, min_lock)
                else:
                    new_sl = min(trade.sl, price + step)
                    min_lock = trade.entry - self.cfg.TRAIL_LOCK_MIN_R * trade.risk_dist
                    new_sl = min(new_sl, min_lock)
                if self._update_sl_tp(trade.trade_id, new_sl=new_sl):
                    trade.sl = new_sl; trade.last_trail_price = price
        return None

# ====== Controller ======
class MaestroController:
    def __init__(self, api: API, cfg: ControllerCfg):
        self.api = api
        self.cfg = cfg
        self.maestro = Maestro(cz_dialog=True, ai_learning=False)
        self._spr_hist: Dict[str, Deque[float]] = {ins: deque(maxlen=200) for ins in cfg.instruments}
        self.posman = PosManager(api, cfg)

    # --- Helpers for USD conversion ---
    def _quote_ccy(self, instrument: str) -> str:
        return instrument.split("_", 1)[1]

    def _last_close(self, instrument: str) -> Optional[float]:
        try:
            df = fetch_oanda_candles(self.api, instrument, "M5", count=5)
            return float(df["close"].iloc[-1])
        except Exception:
            return None

    def _rate_quote_to_usd(self, quote: str) -> Optional[float]:
        """Kolik USD je 1 jednotka QUOTE. Vrátí None, když pár není k dispozici."""
        if quote == "USD":
            return 1.0
        pair1 = f"{quote}_USD"  # např. JPY_USD (většinou neexistuje)
        pair2 = f"USD_{quote}"  # např. USD_JPY
        px = self._last_close(pair1)
        if px and px > 0:
            return px
        px = self._last_close(pair2)
        if px and px > 0:
            return 1.0 / px
        return None

    def _infer_close_reason_and_pnls(self, tr: PosTrack, last_price: float) -> tuple[str, float, float, str]:
        """
        Vrátí: (reason, pnl_pips, pnl_usd, quote_ccy)
        reason ∈ {TP, SL, CLOSE}
        """
        pip = pip_size(tr.instrument)
        eps = 0.6 * pip  # tolerance ~0.6 pipu
        # PnL v pipech
        pnl_pips = (last_price - tr.entry)/pip if tr.side == "buy" else (tr.entry - last_price)/pip
        # PnL v quote měně (u FX standardně v quote)
        units_abs = abs(tr.units) if tr.units else 0
        if tr.side == "buy":
            pnl_quote = (last_price - tr.entry) * units_abs
        else:
            pnl_quote = (tr.entry - last_price) * units_abs
        quote = self._quote_ccy(tr.instrument)
        rate = self._rate_quote_to_usd(quote)
        pnl_usd = pnl_quote * rate if rate is not None else None

        # důvod zavření
        if tr.tp is not None and abs(last_price - tr.tp) <= eps:
            reason = "TP"
        elif abs(last_price - tr.sl) <= eps:
            reason = "SL"
        else:
            reason = "CLOSE"
        return reason, float(pnl_pips), (float(pnl_usd) if pnl_usd is not None else None), quote

    def pretrade_filters(self, instrument: str, df: pd.DataFrame, price: float, atr_val: float) -> tuple[bool, str, dict]:
        info = {}
        if not self.cfg.USE_FILTERS: return True, "ok", info
        ts = df.index[-1] if hasattr(df, "index") else None
        if self.cfg.USE_TIME_WINDOW and not in_trade_window_utc(pd.Timestamp(ts), self.cfg.TRADE_WINDOW_UTC):
            return False, "mimo obchodní okno", info

        pip = pip_size(instrument); atr_pips = atr_val / max(pip, 1e-9); info["atr_pips"] = round(atr_pips,2)
        if atr_pips < self.cfg.MIN_ATR_PIPS:
            return False, f"nízká volatilita ATR={atr_pips:.2f}p < {self.cfg.MIN_ATR_PIPS}", info

        spr_now = fetch_spread_pips(self.api, OANDA_ACCOUNT_ID, instrument, pip)
        if spr_now is not None:
            # --- Dynamický cap podle ATR ---
            cap_p = max(self.cfg.BASE_SPREAD_CAP_P, self.cfg.SPREAD_ATR_MULT * atr_pips)
            self._spr_hist[instrument].append(float(spr_now))
            med = median(list(self._spr_hist[instrument])); info["spread_pips"] = round(float(spr_now),2)
            if self.cfg.MAX_SPREAD_PIPS is not None and spr_now > self.cfg.MAX_SPREAD_PIPS:
                return False, f"spread {spr_now:.2f}p > cap {self.cfg.MAX_SPREAD_PIPS}", info
            # dynamický cap
            if spr_now > cap_p:
                return False, f"spread {spr_now:.2f}p > cap {cap_p:.2f}", info
            if med and spr_now > self.cfg.SPREAD_MULT * med:
                return False, f"spread {spr_now:.2f}p > {self.cfg.SPREAD_MULT}× median {med:.2f}", info

        bbw = bb_width_percent(df["close"].values, self.cfg.BB_PERIOD, self.cfg.BB_K)
        if bbw is not None: info["bb_width_pc"] = round(bbw,2)
        if bbw is not None and bbw < self.cfg.BB_WIDTH_MIN_PC:
            return False, f"úzké BB ({bbw:.2f}%) < {self.cfg.BB_WIDTH_MIN_PC}%", info

        ema20 = ema(df["close"].values, 20) or price
        rsi_val = rsi(df["close"].values, 14) or 50.0
        dist_atr = abs(price - ema20)/max(atr_val, 1e-9); info["dist_ema20_atr"] = round(dist_atr,2)
        if rsi_val >= self.cfg.RSI_OVERBOUGHT or rsi_val <= self.cfg.RSI_OVERSOLD or dist_atr >= self.cfg.ANTI_OVEREXT_ATR_MULT:
            return True, f"warning: overextension RSI={rsi_val:.1f}, |p-EMA|={dist_atr:.2f}ATR", info
        return True, "ok", info

    def _risk_units(self, score: float) -> int:
        if not self.cfg.RISK_DYNAMIC: return int(self.cfg.UNITS_BASE)
        if score <= self.cfg.SCORE_FOR_BASE: return int(self.cfg.UNITS_BASE)
        if score >= self.cfg.SCORE_FOR_MAX: return int(self.cfg.UNITS_MAX)
        frac = (score - self.cfg.SCORE_FOR_BASE) / max(self.cfg.SCORE_FOR_MAX - self.cfg.SCORE_FOR_BASE, 1e-9)
        units = self.cfg.UNITS_BASE + frac*(self.cfg.UNITS_MAX - self.cfg.UNITS_BASE)
        return int(max(self.cfg.UNITS_MIN, min(self.cfg.UNITS_MAX, units)))

    def next_decision(self, instrument: str, tf: str) -> Dict[str, Any]:
        df = fetch_oanda_candles(self.api, instrument, tf, count=max(600, self.cfg.hist_min))
        i = len(df) - 1
        feats = build_features_for_index(df, i, htf_rule="1h")
        from dataclasses import fields
        allowed = {f.name for f in fields(Indicators)}
        feats = {k: v for k, v in feats.items() if k in allowed}
        ind = Indicators(**feats)
        price = float(df["close"].iloc[-1])

        # HTF bias
        _htf_bias = "NEUTRAL"
        if self.cfg.USE_HTF_BIAS:
            try:
                arr = fetch_oanda_candles_htf(self.api, instrument, self.cfg.HTF_TF, count=400)
                if arr is not None and len(arr) > max(self.cfg.HTF_EMA_FAST, self.cfg.HTF_EMA_SLOW)+2:
                    def _ema(vals, period):
                        a = 2/(period+1); acc = vals[0]
                        for v in vals[1:]: acc = a*v + (1-a)*acc
                        return acc
                    ema_fast = _ema(arr[-(self.cfg.HTF_EMA_FAST*4):], self.cfg.HTF_EMA_FAST)
                    ema_slow = _ema(arr[-(self.cfg.HTF_EMA_SLOW*4):], self.cfg.HTF_EMA_SLOW)
                    _htf_bias = "LONG" if ema_fast > ema_slow else ("SHORT" if ema_fast < ema_slow else "NEUTRAL")
            except Exception:
                _htf_bias = "NEUTRAL"

        ctx = Context(symbol=instrument, tf=tf, price=price, time_utc_hour=int(getattr(df.index[-1], "hour", 12)),
                      has_open_position=False, pos_side=None, open_positions_count=0, last_sl_bars_ago=None)

        d_long  = self.maestro.decide_entry(ctx, ind, direction="LONG",  base_score=self.cfg.base_score)
        d_short = self.maestro.decide_entry(ctx, ind, direction="SHORT", base_score=self.cfg.base_score-0.1)

        if self.cfg.USE_HTF_BIAS and _htf_bias != "NEUTRAL":
            if _htf_bias == "LONG" and d_short.get("action") == "ENTRY":
                d_short["action"] = "HOLD"; d_short["why"] = "HTF bias LONG"
            if _htf_bias == "SHORT" and d_long.get("action") == "ENTRY":
                d_long["action"] = "HOLD"; d_long["why"] = "HTF bias SHORT"

        # Triangle breakout (jemný bonus do score + možnost doplnit entry/sl/tp)
        try:
            tri_src_df = df.tail(220).reset_index(drop=True)
            tri = triangle_to_voting(tri_src_df, CFG_TRIANGLE)
            tri_dec = str(tri.get("decision", ""))
            tri_pts = int(tri.get("vote_points", 0))

            def _apply_tri(dec_dict, want_dir: str):
                dec_dict["score"] = float(dec_dict.get("score", 0.0)) + tri_pts
                why_old = dec_dict.get("why", "").strip()
                tri_reason = f"Triangle: {tri.get('reason', 'n/a')}"
                dec_dict["why"] = f"{why_old} | {tri_reason}" if why_old else tri_reason
                meta = tri.get("meta") or {}
                dec_dict.setdefault("params", {})
                for k in ("entry", "sl", "tp"):
                    if k in meta: dec_dict["params"][f"triangle_{k}"] = meta[k]
                min_need = float(dec_dict.get("min_needed", 9e9))
                if dec_dict.get("action") != "ENTRY" and dec_dict.get("score", 0.0) >= min_need:
                    dec_dict["action"] = "ENTRY"; dec_dict["direction"] = want_dir
                    dec_dict["why"] += " | triangle_breakout_confirmed"
                return dec_dict

            if tri_dec.startswith("ENTRY"):
                if "LONG" in tri_dec:  d_long  = _apply_tri(d_long, "LONG")
                elif "SHORT" in tri_dec: d_short = _apply_tri(d_short, "SHORT")
            else:
                for _d in (d_long, d_short):
                    why_old = _d.get("why", "").strip()
                    info = f"Triangle: {tri.get('reason','bez_prurazu')}"
                    _d["why"] = f"{why_old} | {info}" if why_old else info
        except Exception:
            pass

        def rank(d):
            order = {"ENTRY":2, "HOLD_OPEN":1, "HOLD":0}
            sc = float(d.get("score",0.0))
            # lehký bias pro LONG při rovnosti, pokud cena nad EMA20
            ema20_now = ema(df["close"].values, 20) or price
            bias = 0.01 if (d.get("action")=="ENTRY" and d.get("direction")=="LONG" and price>=ema20_now) else 0.0
            return order.get(d.get("action"),0), sc + bias

        best = max([d_long, d_short], key=rank)
        return {"decision":best, "df":df, "htf_bias":_htf_bias}

    def try_execute(self, instrument: str, df: pd.DataFrame, dec: Dict[str, Any]) -> Optional[str]:
        d = dec.get("decision", {})
        if d.get("action") != "ENTRY":
            direction = (d.get("direction") or "LONG").upper()
            a_tmp = atr_series(df, 14).iloc[-1]; atr_tmp = float(a_tmp)
            ov_ok, flags = should_override_m5(df, instrument, direction, atr_tmp, self.cfg)
            if ov_ok:
                print(f"✅ {instrument} ENTRY via OVERRIDE {direction} | flags={flags}")
                d = {**d, "action": "ENTRY", "direction": direction}
            else:
                return None
        direction = (d.get("direction") or "").upper()
        side = "buy" if direction == "LONG" else "sell"
        price = float(df["close"].iloc[-1])
        prec = pip_precision(instrument)

        a = atr_series(df, 14).iloc[-1]; atr_val = float(a)
        ok, why, finfo = self.pretrade_filters(instrument, df, price, atr_val)
        extra = f" | ATR={finfo.get('atr_pips','?')}p | spr≈{finfo.get('spread_pips','?')}p"
        print(_fmt_decision_line(instrument, self.cfg.tf, d, extra=extra))

        if not ok:
            print(f"⏭️ {instrument} skip ENTRY {side.upper()} — {why}")
            return None

        # zavři opačné pozice na instrumentu (flip)
        try:
            r = OpenTrades(accountID=OANDA_ACCOUNT_ID)
            data = self.api.request(r)
            trades = data.get("trades", [])
            same_dir_exists = False; opposite_ids = []
            for t in trades:
                if t.get("instrument") != instrument: continue
                units = float(t.get("currentUnits") or t.get("initialUnits") or 0)
                if units == 0: continue
                cur_side = "buy" if units > 0 else "sell"
                if cur_side == side: same_dir_exists = True
                else: opposite_ids.append(t.get("id") or t.get("tradeID") or t.get("tradeId"))
            if same_dir_exists:
                print(f"⏭️ {instrument} skip ENTRY {side.upper()} — již běží pozice stejného směru")
                return None
            for tid in opposite_ids:
                try:
                    self.api.request(TradeClose(accountID=OANDA_ACCOUNT_ID, tradeID=tid, data={"units": "ALL"}))
                    print(f"🔄 {instrument} Zavírám opačnou pozici trade {tid} → flip na {side.upper()}")
                    send_telegram(f"🔄 {instrument} Zavírám opačnou pozici trade {tid} → flip na {side.upper()}")
                except Exception as e:
                    print(f"⚠️ TradeClose error {tid}: {e}")
        except Exception as e:
            print(f"⚠️ {instrument} OpenTrades kontrola selhala: {e}")

        ema20_val = ema(df["close"].values, 20) or price
        rsi_val = rsi(df["close"].values, 14) or 50.0
        dist_atr = abs(price - ema20_val)/max(atr_val, 1e-9)
        if direction == "LONG" and (rsi_val >= 72 or (price - ema20_val) > self.cfg.ANTI_OVEREXT_ATR_MULT * atr_val):
            print(f"⏭️ {instrument} LONG skip — overextension (RSI {rsi_val:.1f} / dist {dist_atr:.2f}ATR)")
            return None
        if direction == "SHORT" and (rsi_val <= 28 or (ema20_val - price) > self.cfg.ANTI_OVEREXT_ATR_MULT * atr_val):
            print(f"⏭️ {instrument} SHORT skip — overextension (RSI {rsi_val:.1f} / dist {dist_atr:.2f}ATR)")
            return None

        pip = pip_size(instrument)
        atr_pips = atr_val / max(pip, 1e-9)
        risk_pips = max(self.cfg.SL_ATR * atr_pips, self.cfg.MIN_SL_PIPS)
        tp_pips   = max(self.cfg.TP_R_MULT * risk_pips, self.cfg.MIN_TP_PIPS)
        risk = risk_pips * pip; tp_dist = tp_pips * pip

        sl = round(price - risk if side == "buy" else price + risk, prec)
        tp_base = round(price + tp_dist if side == "buy" else price - tp_dist, prec)

        tri_params = (d.get("params") or {})
        try:
            if "triangle_sl" in tri_params: sl = round(float(tri_params["triangle_sl"]), prec)
            if "triangle_tp" in tri_params: tp_base = round(float(tri_params["triangle_tp"]), prec)
        except Exception:
            pass

        if side == "buy":
            tp_base = max(tp_base, round(price + self.cfg.MIN_TP_PIPS * pip, prec))
        else:
            tp_base = min(tp_base, round(price - self.cfg.MIN_TP_PIPS * pip, prec))

        tp_final = tp_base
        if self.cfg.USE_SR_SNAP:
            sup, res = swing_levels(df, k=3, lookback=300)
            tp_final = sr_snap_tp(direction, price, tp_base, atr_val, sup, res, self.cfg.SR_FRONT_ATR, prec)
            if side == 'buy' and tp_final <= price + self.cfg.MIN_TP_PIPS * pip:
                tp_final = round(price + self.cfg.MIN_TP_PIPS * pip, prec)
            if side == 'sell' and tp_final >= price - self.cfg.MIN_TP_PIPS * pip:
                tp_final = round(price - self.cfg.MIN_TP_PIPS * pip, prec)
        # --- Garance minimálního R:R po všech úpravách ---
        TP_MIN_R = 2.0
        risk_pips   = abs(price - sl) / pip
        reward_pips = abs(tp_final - price) / pip
        if reward_pips < TP_MIN_R * risk_pips:
            need = TP_MIN_R * risk_pips * pip
            tp_final = round(price + need, prec) if side == 'buy' else round(price - need, prec)
        # --- Broker min kroky / min vzdálenost TP ---
        min_step = round(price + 1.0*pip, prec) if side=='buy' else round(price - 1.0*pip, prec)
        min_cfg  = round(price + self.cfg.MIN_TP_PIPS*pip, prec) if side=='buy' else round(price - self.cfg.MIN_TP_PIPS*pip, prec)
        tp_final = max(tp_final, min_step, min_cfg) if side=='buy' else min(tp_final, min_step, min_cfg)
    

        score = float(d.get("score", self.cfg.base_score))
        units = self._risk_units(score); units = units if side == "buy" else -units

        
        # --- Guard: jen 1 obchod na instrument ---
        try:
            _ot = OpenTrades(accountID=OANDA_ACCOUNT_ID)
            _od = self.api.request(_ot)
            if any(t.get("instrument")==instrument for t in _od.get("trades", [])):
                print(f"⚠️ {instrument}: už běží trade → nový neotevírám", flush=True)
                return
        except Exception as e:
            print(f"⚠️ {instrument} OpenTrades guard selhal: {e}", flush=True)

        # --- Filtry kvality trhu: SPREAD a ATR ---
        try:
            spr_check = fetch_spread_pips(self.api, OANDA_ACCOUNT_ID, instrument, pip) or 0.0
        except Exception:
            spr_check = 0.0

        # 🟢 ÚPRAVA: Dynamický spread cap (ATR-relativní + speciální pro JPY páry)
        atr_pips_chk = (atr_val / pip) if atr_val else 0.0
        base_cap = 8.0 if instrument.endswith("_JPY") else 3.0
        dyn_cap  = max(base_cap, 0.25 * atr_pips_chk)   # povolíme spread až do 25 % ATR

        if spr_check > dyn_cap:
            print(f"⚠️ {instrument}: spread {spr_check:.1f}p > dyn_cap {dyn_cap:.1f}p → skip", flush=True)
            return None

        if atr_pips_chk < self.cfg.ATR_MIN_PIPS:
            print(f"⚠️ {instrument}: ATR {atr_pips_chk:.1f}p < {self.cfg.ATR_MIN_PIPS}p → skip", flush=True)
            return None

# --- Výpočet finálního TP po všech úpravách + sanity ---
        try:
            spr_pips_now = fetch_spread_pips(self.api, OANDA_ACCOUNT_ID, instrument, pip) or 0.0
            spr_price    = spr_pips_now * pip
            tp_adj       = self.cfg.TP_BIDASK_ADJUST_SPREAD * spr_price
            tp_broker    = round((tp_final - tp_adj) if side == 'buy' else (tp_final + tp_adj), prec)

            # broker min krok a minimální vzdálenost TP
            min_step   = round(price + 1.0 * pip, prec) if side == 'buy' else round(price - 1.0 * pip, prec)
            min_cfg    = round(price + self.cfg.MIN_TP_PIPS * pip, prec) if side == 'buy' else round(price - self.cfg.MIN_TP_PIPS * pip, prec)
            if side == 'buy':
                tp_broker = max(tp_broker, min_step, min_cfg)
            else:
                tp_broker = min(tp_broker, min_step, min_cfg)

            # SL jako distance
            sl_dist = round(abs(price - sl), prec)

            # DEBUG risk/reward
            try:
                risk_pips   = (abs(price - sl) / pip)
                reward_pips = (abs(tp_broker - price) / pip)
                print(
                    f"ENTRY {instrument} {side.upper()} | entry={price:.{prec}f} "
                    f"SL={sl:.{prec}f} TP={tp_broker:.{prec}f} "
                    f"(risk={risk_pips:.1f}p reward={reward_pips:.1f}p)",
                    flush=True
                )
            except Exception:
                pass

            # units se znamenkem podle směru
            units_signed = units if side == 'buy' else -units

            order_data = {
                "order": {
                    "type": "MARKET",
                    "instrument": instrument,
                    "units": str(units_signed),
                    "timeInForce": "FOK",
                    "positionFill": "DEFAULT",
                    "takeProfitOnFill": {"price": f"{tp_broker:.{prec}f}"},
                    "stopLossOnFill":   {"distance": f"{sl_dist:.{prec}f}"}
                }
            }

            # Odeslání objednávky
            req  = OrderCreate(accountID=OANDA_ACCOUNT_ID, data=order_data)
            resp = self.api.request(req)

            trade_id = (
                resp.get("orderFillTransaction", {}).get("tradeOpened", {}).get("tradeID")
                or (resp.get("orderFillTransaction", {}).get("tradesOpened", [{}])[0].get("tradeID")
                    if resp.get("orderFillTransaction", {}).get("tradesOpened") else None)
                or resp.get("orderCreateTransaction", {}).get("tradeID")
            )

            if trade_id:
                self.posman.register_new(instrument, trade_id, side, price, sl, tp_broker, atr_val, units_signed)
                print(
                    f"✅ {instrument} ENTRY {side.upper()} {units_signed} @ {price:.{prec}f} | "
                    f"SL {sl:.{prec}f} | TP {tp_broker:.{prec}f} | score={score:.2f}"
                )
                send_telegram(
                    f"✅ {instrument} ENTRY {side.upper()} {units_signed} @ {price:.{prec}f} | "
                    f"SL {sl:.{prec}f} | TP {tp_broker:.{prec}f} | score={score:.{2}f}"
                )
                if self.cfg.ENABLE_LOGGER:
                    _append_csv(self.cfg.LOG_PATH, {
                        "ts": pd.Timestamp.utcnow().isoformat(), "instrument": instrument, "side": side, "units": units_signed,
                        "entry": price, "sl": sl, "tp": tp_broker, "atr": atr_val, "score": score
                    })
                return str(trade_id)
            else:
                print(f"⚠️ {instrument} ENTRY bez trade_id, resp: {resp}")
                return None

        except Exception:
            print(f"❌ {instrument} OrderCreate error:\n{traceback.format_exc()}")
            return None

    def indicator_exit(self, df: pd.DataFrame, trade: PosTrack) -> bool:
        if not self.cfg.EXIT_ON_MOMENTUM_FLIP: return False
        close = df["close"].values.astype(float)
        if len(close) < 60: return False
        def _ema_s(arr, n):
            a = 2/(n+1); out = arr.copy()
            for i in range(1,len(out)): out[i] = a*out[i] + (1-a)*out[i-1]
            return out
        line = _ema_s(close.copy(), 12) - _ema_s(close.copy(), 26)
        signal = _ema_s(line.copy(), 9)
        hist = (line - signal)[-1]
        ema20 = _ema_s(close.copy(), 20)[-1]; ema50 = _ema_s(close.copy(), 50)[-1]
        if trade.side == "buy"  and (ema20 < ema50 and hist < 0): return True
        if trade.side == "sell" and (ema20 > ema50 and hist > 0): return True
        return False

    def loop(self):
        while True:
            # 1) Vstupy
            for ins in self.cfg.instruments:
                try:
                    out = self.next_decision(ins, self.cfg.tf)
                    dec, df = out["decision"], out["df"]
                    _ = self.try_execute(ins, df, out)
                except Exception:
                    print(f"⚠️ {ins} decision/execute error:\n{traceback.format_exc()}")
                    continue
            # 2) Autopilot
            try:
                # nejdřív zkontroluj, co se u brokera zavřelo (TP/SL/ruční)
                closed_list = self.posman.load_from_open_trades()
                for tr in closed_list:
                    try:
                        df_last = fetch_oanda_candles(self.api, tr.instrument, self.cfg.tf, count=50)
                        last_price = float(df_last["close"].iloc[-1])
                        reason, pnl_pips, pnl_usd, quote = self._infer_close_reason_and_pnls(tr, last_price)
                        icon = "✅" if reason == "TP" else ("❌" if reason == "SL" else "🏁")
                        if pnl_usd is None:
                            msg = (f"{icon} {tr.instrument} EXIT {reason} — entry {tr.entry:.5f} → close {last_price:.5f} "
                                   f"({pnl_pips:.1f} pips | ~{quote})")
                        else:
                            msg = (f"{icon} {tr.instrument} EXIT {reason} — entry {tr.entry:.5f} → close {last_price:.5f} "
                                   f"({pnl_pips:.1f} pips | {pnl_usd:.2f} USD)")
                        print(msg); send_telegram(msg)
                    except Exception:
                        print(f"⚠️ notify closed {tr.instrument} error:\n{traceback.format_exc()}")

                # běžná správa otevřených obchodů
                for tid, tr in list(self.posman.tracks.items()):
                    try:
                        df = fetch_oanda_candles(self.api, tr.instrument, self.cfg.tf, count=max(200, self.cfg.hist_min//2))
                        price = float(df["close"].iloc[-1]); atr_now = float(atr_series(df, 14).iloc[-1])
                        if self.indicator_exit(df, tr):
                            if self.posman._close_trade(tid):
                                print(f"🧨 {tr.instrument} EXIT momentum flip — trade {tid}")
                                send_telegram(f"🧨 {tr.instrument} EXIT momentum flip — trade {tid}")
                                self.posman.tracks.pop(tid, None); continue
                        action = self.posman.on_price(tr, price, atr_now)
                        if action == "CLOSE_GIVEBACK":
                            print(f"🏁 {tr.instrument} EXIT giveback {self.cfg.GIVEBACK_PCT*100:.0f}% — peakR={tr.peak_r:.2f}")
                            send_telegram(f"🏁 {tr.instrument} EXIT giveback {self.cfg.GIVEBACK_PCT*100:.0f}% — peakR={tr.peak_r:.2f}")
                            self.posman.tracks.pop(tid, None)
                    except Exception:
                        print(f"⚠️ autopilot {tr.instrument} error:\n{traceback.format_exc()}")
                        continue
            except Exception:
                print("⚠️ autopilot sync error:\n" + traceback.format_exc())
            time.sleep(self.cfg.poll)

# ====== CLI ======
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tf", default="M15")
    p.add_argument("--poll", type=int, default=60)
    p.add_argument("--only", nargs="*", help="Seznam instrumentů mezerou")
    args = p.parse_args()

    api = API(access_token=OANDA_API_TOKEN, environment=OANDA_ENV)
    cfg = ControllerCfg(); cfg.tf = args.tf; cfg.poll = int(args.poll)
    if args.only: cfg.instruments = args.only

    ctrl = MaestroController(api, cfg)
    print(f"🎛 AUTONOMOUS | TF={cfg.tf} poll={cfg.poll}s | pairs={len(cfg.instruments)} | trail {cfg.TRAIL_ACTIVATE_R}R step {cfg.TRAIL_STEP_ATR}ATR | giveback {int(cfg.GIVEBACK_PCT*100)}%")
    ctrl.loop()

if __name__ == "__main__":
    main()
