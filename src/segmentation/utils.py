
from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass

@dataclass
class FitResult:
    model_name: str
    k: int
    labels: np.ndarray
    features: pd.DataFrame
    metrics: dict
    artifacts: dict
