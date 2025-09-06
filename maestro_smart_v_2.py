"""
Tonybot – Maestro v2 (CZ)
=========================
Kompletní drop‑in modul pro tvého trading bota:
- **Maestro** = chytré jádro, které řídí experty a skládá rozhodnutí (OK/BOOST/VETO/WAIT).
- **Experti** pokrývají spread, seance, ATR, S/R, pivoty, VWAP, trend/momentum (EMA/MACD, ADX/DI, Supertrend,
  Donchian, Keltner), oscilátory (Stoch, MFI, CCI, Williams %R), tok objemu (OBV/CMF), price action a market structure.
- **ExpertStats** učí váhy expertů podle výsledků (EWMA).
- **Režimy trhu** (TREND/RANGE/SQUEEZE/SPIKE) dynamicky mění prahy a váhy expertů.
- **Risk & sizing**: SL=1.5×ATR, TP≈2.2R, trailing (0.8R/0.6×ATR), velikost pozice dle confidence.
- **Exit Expert**: profit giveback + momentum flip.

Použití:
    from maestro_smart_v2 import Maestro, Context, Indicators, PositionState
    maestro = Maestro()
    decision = maestro.decide_entry(ctx, ind, direction="LONG", base_score=2.8)
    exit_dec = maestro.check_exit(pos, ind)
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List
import math

# =============================
# Datové typy
# =============================

@dataclass
class ExpertDecision:
    status: str                 # "OK" | "BOOST" | "VETO" | "WAIT"
    reason: str = ""
    boost: float = 0.0
    min_score: Optional[float] = None
    params: Dict[str, Any] = field(default_factory=dict)
    by: str = ""

@dataclass
class Context:
    symbol: str
    tf: str
    price: float
    time_utc_hour: int = 12
    has_open_position: bool = False
    pos_side: Optional[str] = None      # "LONG" | "SHORT" | None
    last_sl_bars_ago: Optional[int] = None
    open_positions_count: int = 0

@dataclass
class Indicators:
    # Trend / momentum
    rsi: float = 50.0
    macd: float = 0.0
    macd_hist: float = 0.0
    ema_fast: float = 0.0
    ema_slow: float = 0.0

    # Volatilita / Bollinger width
    bbw: float = 0.0
    atr: float = 0.001

    # Objem (1.0 = průměr)
    volume: float = 1.0

    # Support/Resistance (jednotky ceny; experti normalizují na ATR)
    sr_distance_up: float = 9999.0
    sr_distance_down: float = 9999.0
    breakout_up: bool = False
    breakout_down: bool = False

    # HTF bias (-1 proti, 0 neutral, +1 po směru)
    htf_bias: int = 0

    # Konsolidace penalizace
    chop_penalty: float = 0.0

    # Spread
    spread: float = 0.0
    median_spread: float = 0.0

    # Exit pomůcky
    atr_move_back: float = 0.0

    # === NOVÉ INDIKÁTORY ===
    # Trend strength
    adx: float = 15.0
    di_plus: float = 20.0
    di_minus: float = 20.0

    # Stochastic
    stoch_k: float = 50.0
    stoch_d: float = 50.0

    # MFI / CCI / Williams %R
    mfi: float = 50.0
    cci: float = 0.0
    willr: float = -50.0

    # Tok objemu
    obv_slope: float = 0.0
    cmf: float = 0.0

    # VWAP (kladné = nad VWAP, záporné = pod VWAP), vyjádřeno v ×ATR
    vwap_distance: float = 0.0

    # Keltner / Donchian / Supertrend
    close_rel_kc: float = 0.0   # -1..+1 poloha vůči KC
    donchian_break_len: int = 0 # >=1 po breaku high; <=-1 po breaku low
    supertrend_dir: int = 0     # +1/-1/0
    supertrend_distance: float = 0.0

    # Market Structure / Price Action / Pivot
    ms_state: str = "NEUTRAL"   # "HH/HL","LH/LL","HL","LH","NEUTRAL"
    pullback_depth_atr: float = 0.0
    pinbar_bull: bool = False
    pinbar_bear: bool = False
    engulf_bull: bool = False
    engulf_bear: bool = False
    pivot_distance_up: float = 9999.0
    pivot_distance_down: float = 9999.0
    pivot_cluster_count: int = 0

# ⬇️ DOPLNĚNO: režim trhu
    regime: str = "RANGE"  # "TREND","RANGE","SQUEEZE","UNKNOWN"

@dataclass
class PositionState:
    direction: str
    entry_price: float
    unrealized_r: float
    bars_open: int = 0

# =============================
# ExpertStats – adaptivní váhy
# =============================

class ExpertStats:
    def __init__(self, alpha: float = 0.2):
        self.alpha = alpha
        self.data: Dict[str, Dict[str, float]] = {}

    def _get(self, name: str) -> Dict[str, float]:
        if name not in self.data:
            self.data[name] = {"hit": 0.5, "pnl": 0.0, "count": 0.0}
        return self.data[name]

    def update(self, expert_name: str, result_r: float) -> None:
        s = self._get(expert_name)
        hit_obs = 1.0 if result_r > 0 else 0.0
        s["hit"] = (1 - self.alpha) * s["hit"] + self.alpha * hit_obs
        s["pnl"] = (1 - self.alpha) * s["pnl"] + self.alpha * result_r
        s["count"] += 1

    def weight(self, expert_name: str) -> float:
        s = self._get(expert_name)
        w = 0.5 * s["hit"] + 0.5 * (0.5 + 0.5 * math.tanh(s["pnl"]))
        w = max(0.0, min(1.0, w))
        if s["count"] < 20:
            w *= (0.8 + 0.01 * s["count"])  # cold‑start jemné ubrání
        return w

# =============================
# Režimy trhu
# =============================

class Regime:
    TREND = "TREND"
    RANGE = "RANGE"
    SQUEEZE = "SQUEEZE"
    SPIKE = "SPIKE"


def detect_regime(ind: Indicators) -> str:
    if ind.bbw < 0.12 and ind.atr < 0.0006:
        return Regime.SQUEEZE
    if ind.bbw > 0.28 and ind.atr > 0.0012:
        return Regime.SPIKE
    if abs(ind.ema_fast - ind.ema_slow) > 0.0008:
        return Regime.TREND
    return Regime.RANGE

REGIME_PROFILE: Dict[str, Dict[str, Any]] = {
    Regime.TREND:  {"min_score": 3.0, "weights": {
        "Momentum": 1.3, "S/R Gate": 1.0, "ADX/DI": 1.3, "Supertrend": 1.3,
        "Keltner Break": 1.2, "Donchian": 1.2, "Volume Flow": 1.1
    }},
    Regime.RANGE:  {"min_score": 3.5, "weights": {
        "Momentum": 0.9, "S/R Gate": 1.3, "Stochastic": 1.2, "CCI": 1.2,
        "Williams %R": 1.1, "VWAP Gate": 1.2, "Price Action": 1.2
    }},
    Regime.SQUEEZE:{"min_score": 3.6, "weights": {
        "ATR Filter": 1.3, "Chop/Volume": 1.2, "Volume Flow": 1.2, "Regime": 1.2
    }},
    Regime.SPIKE:  {"min_score": 3.9, "weights": {
        "Spread Guard": 1.4, "VWAP Gate": 1.2, "Supertrend": 1.2, "S/R Gate": 1.2
    }},
}

# =============================
# Základ pro experty
# =============================

class BaseExpert:
    name = "Base"
    def decide(self, ctx: Context, ind: Indicators, direction: str) -> ExpertDecision:
        raise NotImplementedError
    def D(self, status: str, reason: str = "", boost: float = 0.0,
           min_score: Optional[float] = None, params: Optional[Dict[str, Any]] = None) -> ExpertDecision:
        return ExpertDecision(status=status, reason=reason, boost=boost,
                              min_score=min_score, params=params or {}, by=self.name)

# =============================
# Gatekeepeři (VETO/WAIT)
# =============================

class ExpertSpread(BaseExpert):
    name = "Spread Guard"
    SPREAD_MULT = 2.0
    def decide(self, ctx: Context, ind: Indicators, direction: str) -> ExpertDecision:
        mult = self.SPREAD_MULT
        regime = getattr(ind, "regime", None)
        vol = getattr(ind, "volume", 1.0)
        if regime == "SQUEEZE":
            mult = 1.6
        elif regime == "TREND" and vol and vol > 1.2:
            mult = 2.3
        if ind.median_spread and ind.spread and ind.spread > mult * ind.median_spread:
            return self.D("VETO", reason=f"Spread {ind.spread:.6f} > {mult:.1f}× medián {ind.median_spread:.6f}")
        return self.D("OK")
class ExpertSession(BaseExpert):
    name = "Session Filter"
    START = 0; END = 24  # patched to 24/7 on 2025-08-31
    def decide(self, ctx: Context, ind: Indicators, direction: str) -> ExpertDecision:
        if not (self.START <= ctx.time_utc_hour < self.END):
            return self.D("WAIT", reason=f"Mimo obchodní okno {self.START}-{self.END} UTC")
        return self.D("OK")

class ExpertATR(BaseExpert):
    name = "ATR Filter"
    MIN_ATR_DAY = 0.0003
    MIN_ATR_NIGHT = 0.0005
    def decide(self, ctx: Context, ind: Indicators, direction: str) -> ExpertDecision:
        # likvidní hodiny 05–21 UTC
        try:
            h = int(getattr(ctx, "time_utc_hour", 12))
        except Exception:
            h = 12
        is_day = 5 <= h <= 21
        thr = self.MIN_ATR_DAY if is_day else self.MIN_ATR_NIGHT
        if ind.atr < thr:
            return self.D("WAIT", reason=f"Nízká volatilita ATR={ind.atr:.6f} (<{thr:.6f})")
        return self.D("OK")
class ExpertCooldownExposure(BaseExpert):
    name = "Cooldown/Exposure"
    COOLDOWN_BARS = 2
    MAX_OPEN_POS = 5
    def decide(self, ctx: Context, ind: Indicators, direction: str) -> ExpertDecision:
        if ctx.last_sl_bars_ago is not None and ctx.last_sl_bars_ago < self.COOLDOWN_BARS:
            return self.D("WAIT", reason=f"Cooldown po SL ({ctx.last_sl_bars_ago}/{self.COOLDOWN_BARS} barů)")
        if ctx.open_positions_count >= self.MAX_OPEN_POS:
            return self.D("VETO", reason=f"Limit otevřených pozic: {ctx.open_positions_count}")
        return self.D("OK")

class ExpertSR(BaseExpert):
    name = "S/R Gate"
    MIN_CLEAR_ATR = 0.7  # default pro RANGE / bez konfluence

    def decide(self, ctx: Context, ind: Indicators, direction: str) -> ExpertDecision:
        if ind.atr <= 0:
            return self.D("WAIT", reason="ATR=0 → S/R nejde posoudit")

        # směr a konfluence
        dir_ok = (direction == "LONG" and ind.di_plus > ind.di_minus) or                  (direction == "SHORT" and ind.di_minus > ind.di_plus)
        htf_ok = (ind.htf_bias == +1 and direction == "LONG") or                  (ind.htf_bias == -1 and direction == "SHORT")
        mom_ok = ((ind.ema_fast > ind.ema_slow) if direction == "LONG" else (ind.ema_fast < ind.ema_slow))

        # dynamická clearance
        min_clear = self.MIN_CLEAR_ATR
        if ind.regime == "TREND" and dir_ok and (htf_ok or ind.adx >= 18) and mom_ok:
            min_clear = 0.45  # trendová konfluence → povol míň místa
        elif ind.regime in ("RANGE", "SQUEEZE"):
            min_clear = 0.70  # v chopu zůstaň přísný

        # spočítej vzdálenost k S/R podle směru
        if direction == "LONG":
            clear = ind.sr_distance_up / ind.atr
            if clear < 0.02:
                return self.D("WAIT", reason=f"U samotné rezistence ({clear:.2f}×ATR)")
            if clear < min_clear:
                return self.D("VETO", reason=f"Rezistence {clear:.2f}×ATR – málo místa")
            if getattr(ind, "breakout_up", False):
                return self.D("BOOST", reason="Potvrzený průraz ↑", boost=1.0)
        else:
            clear = ind.sr_distance_down / ind.atr
            if clear < 0.02:
                return self.D("WAIT", reason=f"U samotného supportu ({clear:.2f}×ATR)")
            if clear < min_clear:
                return self.D("VETO", reason=f"Support {clear:.2f}×ATR – málo místa")
            if getattr(ind, "breakout_down", False):
                return self.D("BOOST", reason="Potvrzený průraz ↓", boost=1.0)

        return self.D("OK")
class ExpertPivotCluster(BaseExpert):
    name = "Pivot Cluster"
    MIN_CLEAR_ATR = 1.0
    def decide(self, ctx: Context, ind: Indicators, direction: str) -> ExpertDecision:
        if ind.atr <= 0:
            return self.D("WAIT", reason="ATR=0 → nehodnotím pivoty")
        regime = getattr(ind, "regime", None)
        min_c = 0.8 if regime == "TREND" else self.MIN_CLEAR_ATR
        clear = (ind.pivot_distance_up if direction == "LONG" else ind.pivot_distance_down) / ind.atr
        if ind.pivot_cluster_count >= 2 and clear < min_c:
            return self.D("VETO", reason=f"Shluk pivotů, clearance {clear:.2f}×ATR")
        if clear >= min_c and ind.pivot_cluster_count >= 1 and regime == "TREND":
            return self.D("BOOST", reason="Retest pivotu ve směru (TREND)", boost=0.5)
        return self.D("OK")
class ExpertVWAPGate(BaseExpert):
    name = "VWAP Gate"
    def decide(self, ctx: Context, ind: Indicators, direction: str) -> ExpertDecision:
        regime = getattr(ind, "regime", None)
        # vwap_distance v ATR: <0 = pod VWAP, >0 = nad VWAP
        if direction == "LONG" and ind.vwap_distance < -0.2:
            return self.D("VETO", reason="Pod VWAP – nechci LONG")
        if direction == "SHORT" and ind.vwap_distance > 0.2:
            return self.D("VETO", reason="Nad VWAP – nechci SHORT")
        if abs(ind.vwap_distance) <= 0.1:
            b = 0.9 if regime == "TREND" else 0.6
            return self.D("BOOST", reason="Retest VWAP – férová cena", boost=b)
        return self.D("OK")
class ExpertHTFBias(BaseExpert):
    name = "HTF Trend Bias"
    def decide(self, ctx: Context, ind: Indicators, direction: str) -> ExpertDecision:
        if ind.htf_bias == 0:
            return self.D("OK", reason="HTF neutrální")
        same = (ind.htf_bias == +1 and direction == "LONG") or (ind.htf_bias == -1 and direction == "SHORT")
        if same:
            return self.D("BOOST", reason="HTF po směru", boost=0.7)
        return self.D("OK", reason="HTF proti – zvyšuji práh", min_score=3.8)

class ExpertADXDI(BaseExpert):
    name = "ADX/DI"
    ADX_OK = 20; ADX_WEAK = 15
    def decide(self, ctx: Context, ind: Indicators, direction: str) -> ExpertDecision:
        if ind.adx < self.ADX_WEAK:
            return self.D("WAIT", reason=f"ADX {ind.adx:.1f} – slabý trend")
        dir_ok = (direction == "LONG" and ind.di_plus > ind.di_minus) or (direction == "SHORT" and ind.di_minus > ind.di_plus)
        if ind.adx >= self.ADX_OK and dir_ok:
            return self.D("BOOST", reason="ADX potvrzuje směr (DI)", boost=0.6)
        return self.D("OK")

class ExpertMomentum(BaseExpert):
    name = "Momentum"
    def decide(self, ctx: Context, ind: Indicators, direction: str) -> ExpertDecision:
        ema_ok = (ind.ema_fast > ind.ema_slow) if direction == "LONG" else (ind.ema_fast < ind.ema_slow)
        macd_ok = (ind.macd_hist > 0) if direction == "LONG" else (ind.macd_hist < 0)
        if ema_ok and macd_ok:
            b = 1.0 if ind.adx >= 20 else 0.6
            return self.D("BOOST", reason="EMA + MACD_hist potvrzují", boost=b)
        if ema_ok or macd_ok:
            b = 0.3 if ind.adx >= 15 else 0.2
            return self.D("OK", reason="Částečné momentum", boost=b)
        return self.D("OK", reason="Momentum slabé")
class ExpertSupertrend(BaseExpert):
    name = "Supertrend"
    def decide(self, ctx: Context, ind: Indicators, direction: str) -> ExpertDecision:
        same = (direction == "LONG" and ind.supertrend_dir == +1) or (direction == "SHORT" and ind.supertrend_dir == -1)
        if same:
            return self.D("BOOST", reason="Supertrend ve shodě", boost=0.7)
        if ind.supertrend_dir != 0 and not same:
            extra = 3.9 if ind.adx >= 20 else 3.6
            return self.D("OK", reason="Supertrend proti – zvyšuji práh", min_score=extra)
        return self.D("OK")
class ExpertBreakoutRetest(BaseExpert):
    name = "Breakout/Retest"
    def decide(self, ctx: Context, ind: Indicators, direction: str) -> ExpertDecision:
        if direction == "LONG" and getattr(ind, "breakout_up", False):
            if getattr(ind, "volume", 1.0) > 1.05:
                return self.D("BOOST", reason="Průraz + objem", boost=0.7)
            return self.D("OK", reason="Průraz bez objemu – preferuji retest")
        if direction == "SHORT" and getattr(ind, "breakout_down", False):
            if getattr(ind, "volume", 1.0) > 1.05:
                return self.D("BOOST", reason="Průraz + objem", boost=0.7)
            return self.D("OK", reason="Průraz bez objemu – preferuji retest")
        return self.D("OK")
class ExpertDonchian(BaseExpert):
    name = "Donchian"
    def decide(self, ctx: Context, ind: Indicators, direction: str) -> ExpertDecision:
        if ind.donchian_break_len >= 1 and ind.volume > 1.05:
            return self.D("BOOST", reason=f"Donchian průraz ({ind.donchian_break_len} barů) + objem", boost=0.7)
        if ind.donchian_break_len <= -1 and ind.volume > 1.05:
            return self.D("BOOST", reason=f"Donchian průraz dolů ({-ind.donchian_break_len} barů) + objem", boost=0.7)
        if abs(ind.donchian_break_len) >= 1 and ind.volume <= 1.05:
            return self.D("WAIT", reason="Donchian bez objemu – čekám retest")
        return self.D("OK")

# =============================
# Objem / kondice / oscilátory / PA
# =============================

class ExpertVolumeFlow(BaseExpert):
    name = "Volume Flow"
    def decide(self, ctx: Context, ind: Indicators, direction: str) -> ExpertDecision:
        dir_ok = (direction == "LONG" and ind.obv_slope > 0 and ind.cmf > 0) or (direction == "SHORT" and ind.obv_slope < 0 and ind.cmf < 0)
        if dir_ok:
            return self.D("BOOST", reason="OBV/CMF potvrzují směr", boost=0.6)
        return self.D("OK")

class ExpertChopVolume(BaseExpert):
    name = "Chop/Volume"
    def decide(self, ctx: Context, ind: Indicators, direction: str) -> ExpertDecision:
        boost = 0.0; why = []
        if ind.chop_penalty < 0:
            boost += ind.chop_penalty; why.append("Konsolidace")
        if ind.bbw > 0.22:
            boost += 0.4; why.append("Expanze BB")
        if ind.volume > 1.2:
            boost += 0.3; why.append("Nadprůměrný objem")
        return self.D("OK", reason=", ".join(why), boost=boost)

class ExpertStoch(BaseExpert):
    name = "Stochastic"
    def decide(self, ctx: Context, ind: Indicators, direction: str) -> ExpertDecision:
        if direction == "LONG" and ind.stoch_k > ind.stoch_d and ind.stoch_k < 20:
            return self.D("BOOST", reason="Stoch výstup z přeprodané", boost=0.5)
        if direction == "SHORT" and ind.stoch_k < ind.stoch_d and ind.stoch_k > 80:
            return self.D("BOOST", reason="Stoch výstup z překoupené", boost=0.5)
        return self.D("OK")

class ExpertMFI(BaseExpert):
    name = "MFI"
    def decide(self, ctx: Context, ind: Indicators, direction: str) -> ExpertDecision:
        if direction == "LONG" and ind.mfi > 50:
            return self.D("BOOST", reason="MFI > 50 podporuje nákup", boost=0.4)
        if direction == "SHORT" and ind.mfi < 50:
            return self.D("BOOST", reason="MFI < 50 podporuje prodej", boost=0.4)
        if (direction == "LONG" and ind.mfi >= 80) or (direction == "SHORT" and ind.mfi <= 20):
            return self.D("OK", reason="MFI extrém – opatrně", min_score=3.6)
        return self.D("OK")

class ExpertCCI(BaseExpert):
    name = "CCI"
    def decide(self, ctx: Context, ind: Indicators, direction: str) -> ExpertDecision:
        if direction == "LONG" and ind.cci > -100:
            return self.D("BOOST", reason="CCI návrat nad −100", boost=0.4)
        if direction == "SHORT" and ind.cci < 100:
            return self.D("BOOST", reason="CCI návrat pod +100", boost=0.4)
        return self.D("OK")

class ExpertWilliamsR(BaseExpert):
    name = "Williams %R"
    def decide(self, ctx: Context, ind: Indicators, direction: str) -> ExpertDecision:
        if direction == "LONG" and ind.willr > -80:
            return self.D("BOOST", reason="%R výstup z přeprodané", boost=0.3)
        if direction == "SHORT" and ind.willr < -20:
            return self.D("BOOST", reason="%R výstup z překoupené", boost=0.3)
        return self.D("OK")

class ExpertKeltnerBreak(BaseExpert):
    name = "Keltner Break"
    def decide(self, ctx: Context, ind: Indicators, direction: str) -> ExpertDecision:
        if direction == "LONG" and ind.close_rel_kc > 0.95 and ind.volume > 1.1:
            return self.D("BOOST", reason="U horního KC + objem", boost=0.6)
        if direction == "SHORT" and ind.close_rel_kc < -0.95 and ind.volume > 1.1:
            return self.D("BOOST", reason="U dolního KC + objem", boost=0.6)
        if abs(ind.close_rel_kc) > 0.98 and ind.volume <= 1.0:
            return self.D("OK", reason="KC extrém bez objemu – zvyšuji práh", min_score=3.7)
        return self.D("OK")

class ExpertMarketStructure(BaseExpert):
    name = "Market Structure"
    def decide(self, ctx: Context, ind: Indicators, direction: str) -> ExpertDecision:
        if direction == "LONG" and ind.ms_state in ("HH/HL","HL") and ind.pullback_depth_atr <= 1.0:
            return self.D("BOOST", reason="HL po HH + mělký pullback", boost=0.8)
        if direction == "SHORT" and ind.ms_state in ("LH/LL","LH") and ind.pullback_depth_atr <= 1.0:
            return self.D("BOOST", reason="LH po LL + mělký pullback", boost=0.8)
        if ind.pullback_depth_atr > 1.5:
            return self.D("WAIT", reason="Pullback moc hluboký – riziko reversalu")
        return self.D("OK")

class ExpertPriceAction(BaseExpert):
    name = "Price Action"
    def decide(self, ctx: Context, ind: Indicators, direction: str) -> ExpertDecision:
        if direction == "LONG" and (ind.engulf_bull or ind.pinbar_bull):
            return self.D("BOOST", reason="Býčí PA (engulf/pin)", boost=0.8)
        if direction == "SHORT" and (ind.engulf_bear or ind.pinbar_bear):
            return self.D("BOOST", reason="Medvědí PA (engulf/pin)", boost=0.8)
        return self.D("OK")

class ExpertRegime(BaseExpert):
    name = "Regime"
    def decide(self, ctx: Context, ind: Indicators, direction: str) -> ExpertDecision:
        r = detect_regime(ind)
        if r == Regime.SPIKE:
            return self.D("OK", reason="Režim SPIKE – opatrně", min_score=3.9)
        if r == Regime.SQUEEZE:
            return self.D("OK", reason="Režim SQUEEZE – trpělivost", min_score=3.6)
        return self.D("OK", reason=f"Režim {r}")

# =============================
# Risk & sizing + EXIT
# =============================

class ExpertRiskParams(BaseExpert):
    name = "Risk Params"
    SL_ATR = 1.5; TP_R = 2.2; TRAIL_ACTIVATE_R = 0.8; TRAIL_STEP_ATR = 0.6
    def decide(self, ctx: Context, ind: Indicators, direction: str) -> ExpertDecision:
        return self.D("OK", reason="SL/TP/Trailing nastaveno", params={
            "sl_atr_mult": self.SL_ATR,
            "tp_r": self.TP_R,
            "trailing": {"activate_r": self.TRAIL_ACTIVATE_R, "step_atr": self.TRAIL_STEP_ATR}
        })

class ExpertPositionSizing(BaseExpert):
    name = "Position Sizing"
    BASE_RISK = 1.0; MIN_SIZE = 0.5; MAX_SIZE = 1.5
    def decide(self, ctx: Context, ind: Indicators, direction: str) -> ExpertDecision:
        return self.D("OK", params={"position_size": self.BASE_RISK}, reason="Základní velikost pozice")

class ExitExpert:
    name = "Exit Expert"
    GIVEBACK_ATR = 0.7; MIN_PROFIT_R = 0.8
    def check(self, pos: PositionState, ind: Indicators) -> Dict[str, Any]:
        dir_sign = +1 if pos.direction == "LONG" else -1
        momentum_flip = (ind.macd_hist * dir_sign) < 0
        if pos.unrealized_r > self.MIN_PROFIT_R and ind.atr_move_back > self.GIVEBACK_ATR and momentum_flip:
            return {"action": "EXIT", "reason": "Giveback + otočka momentum (MACD_hist)"}
        return {"action": "HOLD"}

# =============================
# Maestro – skládání expertů
# =============================

class ExpertsRegistry:
    def __init__(self, experts: List[BaseExpert]):
        self.experts = experts
    def run_all(self, ctx: Context, ind: Indicators, direction: str) -> List[ExpertDecision]:
        out: List[ExpertDecision] = []
        for e in self.experts:
            d = e.decide(ctx, ind, direction)
            if not d.by:
                d.by = e.name
            out.append(d)
        return out


def consensus_confidence(contribs: List[Dict[str, Any]]) -> float:
    pro = sum(max(0.0, c["boost_weighted"]) for c in contribs)
    proti = sum(max(0.0, -c["boost_weighted"]) for c in contribs)
    total = pro + proti + 1e-9
    return pro / total

class Maestro:
    def __init__(self, stats: ExpertStats | None = None):
        self.stats = stats or ExpertStats()
        self.hold_hysteresis = 0.4
        self.last_open: Dict[str, bool] = {}
        self.experts = ExpertsRegistry([
            # Gatekeepeři
            ExpertSpread(),
            ExpertSession(),
            ExpertATR(),
            ExpertCooldownExposure(),
            ExpertSR(),
            ExpertPivotCluster(),
            ExpertVWAPGate(),
            # Směr / trend
            ExpertHTFBias(),
            ExpertADXDI(),
            ExpertMomentum(),
            ExpertSupertrend(),
            ExpertBreakoutRetest(),
            ExpertDonchian(),
            # Objem / kondice / oscilátory / PA
            ExpertVolumeFlow(),
            ExpertChopVolume(),
            ExpertStoch(),
            ExpertMFI(),
            ExpertCCI(),
            ExpertWilliamsR(),
            # Režim
            ExpertRegime(),
            # Price action
            ExpertMarketStructure(),
            ExpertPriceAction(),
            # Risk & sizing
            ExpertRiskParams(),
            ExpertPositionSizing(),
        ])
        self.exit_expert = ExitExpert()

    def decide_entry(self, ctx: Context, ind: Indicators, direction: str, base_score: float) -> Dict[str, Any]:
        regime = detect_regime(ind)
        prof = REGIME_PROFILE.get(regime, REGIME_PROFILE[Regime.RANGE])
        min_score = prof["min_score"]
        reasons: List[str] = []
        contribs: List[Dict[str, Any]] = []
        params: Dict[str, Any] = {}
        total_boost = 0.0

        def say(name: str, msg: str) -> str:
            return f"{name} říká: {msg}" if msg else name

        for d in self.experts.run_all(ctx, ind, direction):
            regime_w = prof.get("weights", {}).get(d.by, 1.0)
            w_adapt = self.stats.weight(d.by)
            w_total = max(0.0, regime_w * w_adapt)

            reasons.append(say(d.by, d.reason))
            if d.status in ("VETO", "WAIT"):
                return {
                    "action": "HOLD",
                    "why": " | ".join(reasons),
                    "score": round(base_score, 2),
                    "min_needed": round(min_score, 2),
                    "regime": regime,
                }

            if d.params:
                params.update(d.params)
            if d.min_score is not None and d.min_score > min_score:
                min_score = d.min_score

            boost_w = d.boost * w_total
            total_boost += boost_w
            contribs.append({"expert": d.by, "boost_weighted": boost_w})

        final_score = base_score + total_boost
        conf = consensus_confidence(contribs)

        if conf < 0.55:
            reasons.append(f"Konzensus slabý: {conf:.2f}")
            return {
                "action": "HOLD",
                "why": " | ".join(reasons),
                "score": round(final_score, 2),
                "min_needed": round(min_score, 2),
                "regime": regime,
            }

        already_open = self.last_open.get(ctx.symbol, False)
        if already_open and final_score >= (min_score - self.hold_hysteresis):
            reasons.append("Hysteréze držení otevřené pozice")
            return {
                "action": "HOLD_OPEN",
                "why": " | ".join(reasons),
                "score": round(final_score, 2),
                "min_needed": round(min_score, 2),
                "regime": regime,
                "params": params,
                "confidence": round(conf, 2),
            }

        if final_score >= min_score:
            self.last_open[ctx.symbol] = True
            ps = params.get("position_size", 1.0)
            ps = max(ExpertPositionSizing.MIN_SIZE, min(ExpertPositionSizing.MAX_SIZE, ps * (0.8 + 0.4*conf)))
            params["position_size"] = round(ps, 3)
            reasons.append(f"Konzensus {conf:.2f} → vstup schválen")
            return {
                "action": "ENTRY",
                "direction": direction,
                "why": " | ".join(reasons),
                "score": round(final_score, 2),
                "min_needed": round(min_score, 2),
                "regime": regime,
                "params": params,
                "confidence": round(conf, 2),
            }
        else:
            return {
                "action": "HOLD",
                "why": f"Skóre {final_score:.2f} < min {min_score:.2f}",
                "score": round(final_score, 2),
                "min_needed": round(min_score, 2),
                "regime": regime,
            }

    def check_exit(self, pos: PositionState, ind: Indicators) -> Dict[str, Any]:
        return self.exit_expert.check(pos, ind)

    def feedback_trade(self, expert_contributions: List[str], result_r: float) -> None:
        for name in expert_contributions:
            self.stats.update(name, result_r)

# =============================
# Demo
# =============================
if __name__ == "__main__":
    maestro = Maestro()
    ctx = Context(symbol="EUR_USD", tf="M15", price=1.0945, time_utc_hour=12,
                  has_open_position=False, open_positions_count=1, last_sl_bars_ago=10)
    ind = Indicators(
        rsi=58, macd=0.001, macd_hist=0.00035,
        ema_fast=1.0947, ema_slow=1.0941,
        bbw=0.26, atr=0.00095, volume=1.35,
        sr_distance_up=0.0019, sr_distance_down=0.0040,
        breakout_up=True, htf_bias=+1,
        spread=0.00015, median_spread=0.00009,
        adx=24, di_plus=28, di_minus=15,
        vwap_distance=0.05, close_rel_kc=0.96,
        donchian_break_len=2, supertrend_dir=+1,
        ms_state="HH/HL", pullback_depth_atr=0.6,
    )
    base_score = 2.9
    dec = maestro.decide_entry(ctx, ind, direction="LONG", base_score=base_score)
    print("ENTRY:", dec)
    pos = PositionState(direction="LONG", entry_price=1.0945, unrealized_r=1.1)
    ind.atr_move_back = 0.8; ind.macd_hist = -0.0002
    print("EXIT:", maestro.check_exit(pos, ind))
