"""VRMCurves API.

鉄道模型シミュレーター（VRMNX）のフレキシブル部品（3次ベジエ曲線）向けの計算ライブラリ。
"""

from .bezier import CubicBezier
from .circ import CircularCurveResult, circular_curve
from .trans import (
    ParallelEvaluation,
    ParallelTransitionResult,
    TransitionCurveSet,
    TransitionEvaluation,
    TransitionOptions,
    TransitionResult,
    offset_transition_curve,
    transition_curve,
    transition_curve_set,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "CubicBezier",
    "CircularCurveResult",
    "circular_curve",
    "TransitionOptions",
    "TransitionEvaluation",
    "ParallelEvaluation",
    "TransitionResult",
    "ParallelTransitionResult",
    "TransitionCurveSet",
    "transition_curve",
    "offset_transition_curve",
    "transition_curve_set",
]
