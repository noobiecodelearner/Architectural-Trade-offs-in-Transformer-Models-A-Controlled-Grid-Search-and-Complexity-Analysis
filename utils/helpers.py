"""
Shared Utility Functions
"""

import random

import numpy as np
import pandas as pd
import torch


def set_seed(seed: int = 42) -> None:
    """Set all relevant random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def convert_for_json(obj):
    """
    Recursively convert an object to a JSON-serialisable form.
    Handles numpy scalars, arrays, pandas Series/DataFrames, and tuple dict keys.
    """
    if isinstance(obj, dict):
        return {
            "_".join(str(k) for k in key) if isinstance(key, tuple) else str(key): convert_for_json(val)
            for key, val in obj.items()
        }
    if isinstance(obj, (list, tuple)):
        return [convert_for_json(v) for v in obj]
    if isinstance(obj, (pd.Series, pd.DataFrame)):
        return convert_for_json(obj.to_dict())
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    try:
        if pd.isna(obj):
            return None
    except (TypeError, ValueError):
        pass
    return obj
