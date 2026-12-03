"""An IR point: what the search outputs and the compiler consumes."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, List
import json


@dataclass
class IRPoint:
    family: str                      # "circulation" | "dataflow_trsm" | "dataflow_chol" | "3d" | "summa" | "gemm_t"
    h: int
    w: int
    params: Dict[str, Any] = field(default_factory=dict)   # family-specific (K, d, sigma, placement, m, k, n, b ...)
    dtype: str = "f32"

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @staticmethod
    def from_json(s: str) -> "IRPoint":
        d = json.loads(s)
        return IRPoint(**d)
