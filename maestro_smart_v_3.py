#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Maestro v3 – Čeština + učení (AI experti) s config přepínačem
--------------------------------------------------------------
Použití přepínačů (volitelné):
  # config.py
  ENABLE_CZ_DIALOG = True
  ENABLE_MAESTRO_LEARNING = False  # jedním klikem vypneš/zapneš adaptivní učení
"""
from __future__ import annotations
from typing import Dict, Any, List, Tuple
import math
try:
    from explain import write_decision
except Exception:
    def write_decision(*args, **kwargs):
        return


# --- Config flags (bezpečný import – pokud config.py chybí, použijeme defaulty) ---
try:
    from config import ENABLE_MAESTRO_LEARNING as CFG_ENABLE_MAESTRO_LEARNING
    from config import ENABLE_CZ_DIALOG as CFG_ENABLE_CZ_DIALOG
except Exception:
    CFG_ENABLE_MAESTRO_LEARNING = True
    CFG_ENABLE_CZ_DIALOG = True

# Import z v2: název modulu s podtržítky
from maestro_smart_v_2 import (
    Context, Indicators, PositionState,
    ExpertDecision, BaseExpert,
    ExpertSpread, ExpertSession, ExpertATR, ExpertCooldownExposure,
    ExpertSR, ExpertPivotCluster, ExpertVWAPGate,
    ExpertHTFBias, ExpertADXDI, ExpertMomentum, ExpertSupertrend,
    ExpertBreakoutRetest, ExpertDonchian,
    ExpertVolumeFlow, ExpertChopVolume, ExpertStoch, ExpertMFI, ExpertCCI, ExpertWilliamsR,
    ExpertRegime, ExpertMarketStructure, ExpertPriceAction,
    ExpertRiskParams, ExpertPositionSizing,
    detect_regime, REGIME_PROFILE
)


# Optional expert: ExpertSRBounce (only if defined in v2)
try:
    from maestro_smart_v_2 import ExpertSRBounce  # may not exist in older v2
    _HAS_EXPERT_SRB = True
except Exception:
    ExpertSRBounce = None
    _HAS_EXPERT_SRB = False
# Add-on boostery (integrované napevno)
from maestro_experts_addons import (
    ExpertSqueezeBreakoutQuality,
    ExpertLiquiditySweep,
    ExpertBuildUpNearLevel,
)

# =============================
# Adaptivní váhy (kontextové)
# =============================
class ContextualStats:
    def __init__(self, alpha: float = 0.2):
        self.alpha = alpha
        self.store: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    def _key(self, expert: str, regime: str, direction: str) -> Tuple[str, str, str]:
        return (expert, regime, direction)
    def _get(self, k: Tuple[str, str, str]) -> Dict[str, float]:
        if k not in self.store:
            self.store[k] = {"hit": 0.5, "pnl": 0.0, "count": 0.0}
        return self.store[k]
    def weight(self, expert: str, regime: str, direction: str) -> float:
        s = self._get(self._key(expert, regime, direction))
        w = 0.5 * s["hit"] + 0.5 * (0.5 + 0.5 * math.tanh(s["pnl"]))
        w = max(0.0, min(1.2, w))  # povolíme drobný boost
        if s["count"] < 30:       # cold-start opatrnější
            w *= (0.8 + 0.007 * s["count"])
        return w
    def update(self, expert: str, regime: str, direction: str, result_r: float) -> None:
        s = self._get(self._key(expert, regime, direction))
        hit_obs = 1.0 if result_r > 0 else 0.0
        self.store[self._key(expert, regime, direction)] = {
            "hit": (1-self.alpha)*s["hit"] + self.alpha*hit_obs,
            "pnl": (1-self.alpha)*s["pnl"] + self.alpha*result_r,
            "count": s["count"] + 1,
        }

# =============================
# Meta-Learner (ladění prahů)
# =============================
class MetaLearner:
    def __init__(self, alpha: float = 0.05, clip: float = 0.6):
        self.alpha = alpha
        self.clip = clip
        self.bias: Dict[Tuple[str, str], float] = {}
    def adjust(self, regime: str, direction: str, base_min: float) -> float:
        delta = self.bias.get((regime, direction), 0.0)
        return max(2.5, min(5.0, base_min + delta))
    def learn(self, regime: str, direction: str, min_used: float, result_r: float):
        key = (regime, direction)
        cur = self.bias.get(key, 0.0)
        target = -0.2 if result_r > 0 else +0.2  # výhra → mírně odvážnější příště
        cur = (1-self.alpha)*cur + self.alpha*target
        self.bias[key] = max(-self.clip, min(self.clip, cur))

# =============================
# Konverzační vrstva (čeština)
# =============================
class DialogCZ:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
    def say(self, name: str, status: str, reason: str, boost: float) -> str:
        if not self.enabled:
            return ""
        emo = {"VETO":"⛔", "WAIT":"⏳", "BOOST":"✅", "OK":"ℹ️"}.get(status, "•")
        btxt = f" (+{boost:.2f})" if boost else ""
        why = f": {reason}" if reason else ""
        return f"{emo} {name}{btxt}{why}"

# =============================
# Maestro (ředitel)
# =============================
class Maestro:
    def __init__(self, *, cz_dialog: bool = None, ai_learning: bool = None):
        # Převzít defaulty z configu, pokud volající nic neposlal
        if cz_dialog is None:
            cz_dialog = CFG_ENABLE_CZ_DIALOG
        if ai_learning is None:
            ai_learning = CFG_ENABLE_MAESTRO_LEARNING

        self.cz_dialog = DialogCZ(enabled=cz_dialog)
        self.ai_learning = ai_learning
        self.stats = ContextualStats(alpha=0.2)
        self.meta = MetaLearner(alpha=0.05)
        self.hold_hysteresis = 0.4
        self.last_open: Dict[str, bool] = {}
        # Verbosity controls
        self.max_chat_hold = 2  # show at most 2 lines when holding
        self.max_chat_entry = 4  # keep entries concise too

        # Seznam expertů (pořadí: gate → trend → objem/kondice → režim/PA → risk → boostery)
        self.experts: List[BaseExpert] = [
            # Gatekeepers
            ExpertSpread(), ExpertSession(), ExpertATR(), ExpertCooldownExposure(),
            ExpertSR(), ExpertPivotCluster(), ExpertVWAPGate(),
            # Směr / trend
            ExpertHTFBias(), ExpertADXDI(), ExpertMomentum(), ExpertSupertrend(),
            ExpertBreakoutRetest(), ExpertDonchian(),
            # Objem / kondice / oscilátory / PA
            ExpertVolumeFlow(), ExpertChopVolume(), ExpertStoch(), ExpertMFI(), ExpertCCI(), ExpertWilliamsR(),
            # Režim + PA
            ExpertRegime(), ExpertMarketStructure(), ExpertPriceAction(),
            # Risk & sizing
            ExpertRiskParams(), ExpertPositionSizing(),
            # Lehké boostery (napevno)
            ExpertSqueezeBreakoutQuality(),
            ExpertLiquiditySweep(),
            ExpertBuildUpNearLevel(),
        ]

        # Add ExpertSRBounce if available
        if _HAS_EXPERT_SRB:
            try:
                self.experts.append(ExpertSRBounce())
            except Exception:
                pass

    def _consensus(self, contribs: List[Dict[str, Any]]) -> float:
        pro = sum(max(0.0, c["boost_w"]) for c in contribs)
        proti = sum(max(0.0, -c["boost_w"]) for c in contribs)
        tot = pro + proti + 1e-9
        return pro / tot

    def decide_entry(self, ctx: Context, ind: Indicators, direction: str, base_score: float) -> Dict[str, Any]:
        # --- defaultní výsledek, aby se nikdy nevracelo neinitializované ---
        result: Dict[str, Any] = {
            "action": "HOLD",
            "why": "init (no expert decided)",
            "chat_log": [],
            "score": round(base_score, 2),
            "min_needed": 3.0,   # bezpečný default, později přepíšeme profilem
            "regime": "UNKNOWN",
            "direction": direction,
            "params": {},
        }

        regime = detect_regime(ind)
        prof = REGIME_PROFILE.get(regime, REGIME_PROFILE["RANGE"])
        min_score = float(prof.get("min_score", 3.5))
        if self.ai_learning:
            min_score = self.meta.adjust(regime, direction, min_score)

        chat: List[str] = []
        reasons: List[str] = []
        params: Dict[str, Any] = {}
        total_boost = 0.0
        contribs: List[Dict[str, Any]] = []

        for e in self.experts:
            d: ExpertDecision = e.decide(ctx, ind, direction)
            name = d.by or e.name

            # váhy (režim + adaptivní)
            regime_w = prof.get("weights", {}).get(name, 1.0)
            adapt_w = self.stats.weight(name, regime, direction) if self.ai_learning else 1.0
            w_total = max(0.0, regime_w * adapt_w)

            # dialog / důvody
            line = self.cz_dialog.say(name, d.status, d.reason, d.boost * w_total)
            if line:
                chat.append(line)
            if d.reason:
                reasons.append(f"{name}: {d.reason}")

            # tvrdé bloky
            if d.status in ("VETO", "WAIT"):
                result = {
                    "action": "HOLD",
                    "why": " | ".join(reasons),
                    "chat_log": chat[-self.max_chat_hold:],
                    "score": round(base_score, 2),
                    "min_needed": round(min_score, 2),
                    "regime": regime,
                }
                try:
                    sym = getattr(ctx, "symbol", "?")
                    tf = f"M{getattr(ctx, 'tf', 0) or getattr(ctx, 'timeframe', '')}"
                    write_decision(sym, tf, result)
                except Exception:
                    pass
                return result

            # parametry / prahy
            if d.params:
                params.update(d.params)
            if d.min_score is not None and d.min_score > min_score:
                min_score = d.min_score

            # příspěvek k bodům
            boost_w = d.boost * w_total
            total_boost += boost_w
            contribs.append({"expert": name, "boost": d.boost, "w_total": w_total, "boost_w": boost_w})

        final_score = base_score + total_boost
        conf = self._consensus(contribs)

        # Slabý konsenzus → raději HOLD
        if conf < 0.55:
            chat.append(f"🧠 Maestro: Konzensus slabý ({conf:.2f}). Počkáme.")
            result = {
                "action": "HOLD",
                "why": " | ".join(reasons + [f"Konzensus {conf:.2f}"]),
                "chat_log": chat[-self.max_chat_hold:],
                "score": round(final_score, 2),
                "min_needed": round(min_score, 2),
                "regime": regime,
            }
            try:
                sym = getattr(ctx, "symbol", "?")
                tf = f"M{getattr(ctx, 'tf', 0) or getattr(ctx, 'timeframe', '')}"
                write_decision(sym, tf, result)
            except Exception:
                pass
            return result

        # Hysteréze pro udržení otevřené pozice
        if self.last_open.get(ctx.symbol, False) and final_score >= (min_score - self.hold_hysteresis):
            chat.append("🧠 Maestro: Držím otevřenou pozici (hysteréze).")
            result = {
                "action": "HOLD_OPEN",
                "why": " | ".join(reasons + ["Hysteréze držení"]),
                "chat_log": chat[-self.max_chat_hold:],
                "score": round(final_score, 2),
                "min_needed": round(min_score, 2),
                "regime": regime,
                "params": params,
                "confidence": round(conf, 2),
                "contribs": contribs,
            }
            try:
                sym = getattr(ctx, "symbol", "?")
                tf = f"M{getattr(ctx, 'tf', 0) or getattr(ctx, 'timeframe', '')}"
                write_decision(sym, tf, result)
            except Exception:
                pass
            return result

        # ENTRY podmínka
        if final_score >= min_score:
            self.last_open[ctx.symbol] = True
            ps = params.get("position_size", 1.0)
            ps = max(0.5, min(1.6, ps * (0.8 + 0.4*conf)))
            params["position_size"] = round(ps, 3)
            chat.append(f"🧠 Maestro: Jdeme do toho. Skóre {final_score:.2f} ≥ {min_score:.2f}, konsenzus {conf:.2f}.")
            result = {
                "action": "ENTRY",
                "direction": direction,
                "why": " | ".join(reasons),
                "chat_log": chat[-self.max_chat_entry:],
                "score": round(final_score, 2),
                "min_needed": round(min_score, 2),
                "regime": regime,
                "params": params,
                "confidence": round(conf, 2),
                "contribs": contribs,
            }
            try:
                sym = getattr(ctx, "symbol", "?")
                tf = f"M{getattr(ctx, 'tf', 0) or getattr(ctx, 'timeframe', '')}"
                write_decision(sym, tf, result)
            except Exception:
                pass
            return result

        # Jinak HOLD (skóre nestačí)
        chat.append(f"🧠 Maestro: Nestačí to. {final_score:.2f} < {min_score:.2f}.")
        result = {
            "action": "HOLD",
            "why": f"Skóre {final_score:.2f} < min {min_score:.2f}",
            "chat_log": chat[-self.max_chat_hold:],
            "score": round(final_score, 2),
            "min_needed": round(min_score, 2),
            "regime": regime,
        }
        try:
            sym = getattr(ctx, "symbol", "?")
            tf = f"M{getattr(ctx, 'tf', 0) or getattr(ctx, 'timeframe', '')}"
            write_decision(sym, tf, result)
        except Exception:
            pass
        return result

    # volat po uzavření obchodu, pokud chceš učení
    def learn_from_trade(self, expert_contributions: List[Dict[str, Any]] | List[str], result_r: float, *, regime_used: str, direction: str):
        if expert_contributions and isinstance(expert_contributions[0], str):
            for name in expert_contributions:
                self.stats.update(name, regime_used, direction, result_r)
        else:
            for c in expert_contributions:
                self.stats.update(c["expert"], regime_used, direction, result_r)
        self.meta.learn(regime_used, direction, min_used=0.0, result_r=result_r)
