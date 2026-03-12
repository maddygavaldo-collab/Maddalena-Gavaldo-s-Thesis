from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional


@dataclass
class Slab:
    index: int
    slab_id: str
    grade: str
    thickness: float
    width: float
    temperature: float = 0.0
    length: float = 0.0

    # Due-date related (optional)
    order_id: Optional[str] = None
    client_id: Optional[str] = None
    deadline: Optional[float] = None              # numeric (e.g., minutes from horizon start)
    deadline_dt: Optional[datetime] = None        # original calendar deadline for export
    priority_level: Optional[int] = None          # 1..4 (or any int)

    def __repr__(self) -> str:
        return f"Slab(idx={self.index}, slab={self.slab_id}, t={self.thickness}, w={self.width}, grade={self.grade})"


@dataclass
class Weights:
    energy: float = 1.0
    transition_penalties: float = 1.0
    dwell_time_penalties: float = 1.0
    deadline_penalties: float = 0.0


@dataclass
class LLMConfig:
    # Feature toggles
    use_llm_init: bool = True
    use_llm_repair: bool = False
    use_llm_diversification: bool = False

    # Init
    init_n: int = 0

    # Repair cadence / budget
    repair_every: int = 20
    repair_rate: float = 0.2
    repair_random_frac: float = 0.2
    max_repairs_per_gen: int = 2
    max_repairs_total: int = 200  # 0 => unlimited
    repair_only_if_infeasible: bool = False
    prompt_compact: bool = True

    # When to trigger repair (thresholds; 0 disables)
    repair_trigger_weighted_tardiness: float = 0.0
    repair_trigger_deadline_violations: float = 0.0
    repair_trigger_width_mono_violations: float = 0.0
    repair_trigger_post_width_mono_violations: float = 0.0

    # NEW: move-based repair controls
    repair_max_moves_per_call: int = 2
    repair_candidate_moves_cap: int = 20
    repair_fallback_greedy: bool = True

    # Acceptance tolerances (general, not dataset-specific)
    accept_cost_tol_abs: float = 0.0
    accept_cost_tol_rel: float = 0.0
    accept_metric_tol_abs: float = 0.0

    # Diversification controls (LLM-guided immigrants)
    diversify_guided: bool = True
    diversify_candidate_moves_cap: int = 60
    diversify_max_moves_per_plan: int = 6
    diversify_min_unique_plans: int = 2
    diversify_protect_gens: int = 3
    diversify_similarity_max: float = 0.985


@dataclass
class Scenario:
    name: str
    weights: Weights = field(default_factory=Weights)
    llm: LLMConfig = field(default_factory=LLMConfig)
    goals: List[str] = field(default_factory=list)
    description: Optional[str] = None
    seed: int = 0
    extra: Dict[str, Any] = field(default_factory=dict)

    # GA config is attached dynamically by data_io (sc.ga = raw dict)
    ga: Optional[Any] = None


@dataclass
class FurnaceParams:
    max_capacity: int = 20
    min_dwell_time: float = 20.0
    max_dwell_time: float = 120.0
    target_delta_T: float = 0.0
    entry_interval: float = 0.0


@dataclass
class HSMParams:
    base_rolling_time: float = 1.0
    time_coeff_length: float = 0.0
    time_coeff_thickness: float = 0.0
    length_unit: str = "m"
    thickness_unit: str = "cm"


@dataclass
class ProcessParams:
    furnace: FurnaceParams = field(default_factory=FurnaceParams)
    hsm: HSMParams = field(default_factory=HSMParams)
