# maestro_experts_addons.py — fallback shim (neutrální add-ony pro Maestro v3)

from dataclasses import dataclass
from typing import Optional, List, Dict, Any

@dataclass
class ExpertDecision:
    # ZÁKLAD
    status: str = "OK"
    reason: str = ""
    boost: float = 0.0
    by: Optional[str] = None

    # Maestro občas čte tyto doplňky:
    params: Optional[Dict[str, Any]] = None
    confidence: Optional[float] = None
    tags: Optional[List[str]] = None
    details: Optional[Dict[str, Any]] = None

    # ✅ DOPLNĚNÍ KVŮLI TVÉ CHYBĚ:
    min_score: Optional[float] = None   # když expert vyžaduje vyšší práh
    max_score: Optional[float] = None   # když chce naopak strop

class _DummyBase:
    name = "AddonDisabled"
    def decide(self, *args, **kwargs) -> ExpertDecision:
        return ExpertDecision(
            status="OK",
            reason="addon missing (shim)",
            boost=0.0,
            by=self.name,
            params=None,
            confidence=None,
            tags=None,
            details=None,
            min_score=None,
            max_score=None,
        )

class ExpertSqueezeBreakoutQuality(_DummyBase):
    name = "ExpertSqueezeBreakoutQuality"

class ExpertLiquiditySweep(_DummyBase):
    name = "ExpertLiquiditySweep"

class ExpertBuildUpNearLevel(_DummyBase):
    name = "ExpertBuildUpNearLevel"
