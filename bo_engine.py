"""
bo_engine.py
------------
All BoTorch logic lives here, isolated from the Streamlit UI.
The app.py only calls functions from this module.
"""

import torch
import pandas as pd
import numpy as np
from typing import Optional

from botorch.models import SingleTaskGP
from botorch.models.transforms.input import Normalize
from botorch.models.transforms.outcome import Standardize
from botorch.fit import fit_gpytorch_mll
# replace these three imports
from botorch.acquisition import (
    qLogExpectedImprovement,
    qLogNoisyExpectedImprovement,
    qUpperConfidenceBound,
)
from botorch.optim import optimize_acqf, optimize_acqf_mixed
from gpytorch.mlls import ExactMarginalLogLikelihood

ACQUISITION_OPTIONS = {
    "Expected Improvement (recommended)": "EI",
    "Upper Confidence Bound (explore more)": "UCB",
    "Probability of Improvement (conservative)": "PI",
}


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def encode_dataframe(df: pd.DataFrame, params: list[dict]) -> tuple[torch.Tensor, dict]:
    """
    Convert a raw DataFrame of experiments into a normalised float tensor X.
    Categorical parameters are integer-encoded.
    Returns (X tensor [n, d], encoding_map {param_name: {label: int}}).
    """
    encoding_map = {}
    cols = []
    for p in params:
        name = p["name"]
        if p["type"] == "categorical":
            categories = p["options"]
            mapping = {c: i for i, c in enumerate(categories)}
            encoding_map[name] = mapping
            cols.append(df[name].map(mapping).astype(float).values)
        else:
            cols.append(df[name].astype(float).values)
    X = torch.tensor(np.column_stack(cols), dtype=torch.double)
    return X, encoding_map


def decode_tensor(X: torch.Tensor, params: list[dict], encoding_map: dict) -> pd.DataFrame:
    """Convert a float tensor back to a human-readable DataFrame."""
    rows = {}
    X_np = X.detach().numpy()
    for i, p in enumerate(params):
        name = p["name"]
        col = X_np[:, i]
        if p["type"] == "categorical":
            reverse = {v: k for k, v in encoding_map[name].items()}
            rows[name] = [reverse[int(round(v))] for v in col]
        elif p["type"] == "integer":
            rows[name] = [int(round(v)) for v in col]
        else:
            rows[name] = [round(float(v), 6) for v in col]
    return pd.DataFrame(rows)


def build_bounds(params: list[dict], encoding_map: dict) -> torch.Tensor:
    """
    Build the [2, d] bounds tensor BoTorch expects.
    Continuous/integer: [lower, upper]
    Categorical: [0, n_categories - 1]
    """
    lowers, uppers = [], []
    for p in params:
        if p["type"] == "categorical":
            lowers.append(0.0)
            uppers.append(float(len(p["options"]) - 1))
        elif p["type"] == "integer":
            lowers.append(float(p["lower"]))
            uppers.append(float(p["upper"]))
        else:
            lowers.append(float(p["lower"]))
            uppers.append(float(p["upper"]))
    bounds = torch.tensor([lowers, uppers], dtype=torch.double)
    return bounds


# ---------------------------------------------------------------------------
# Model fitting
# ---------------------------------------------------------------------------

def fit_model(
    X: torch.Tensor,
    Y: torch.Tensor,
    noise_level: str = "low",
) -> SingleTaskGP:
    """
    Fit a SingleTaskGP on the provided data.
    Y should be shaped [n, 1] and already sign-flipped if minimising.
    noise_level: 'low' | 'medium' | 'high'
    """
    noise_prior_scale = {"low": 1e-4, "medium": 1e-2, "high": 1e-1}[noise_level]

    model = SingleTaskGP(
        train_X=X,
        train_Y=Y,
        input_transform=Normalize(d=X.shape[-1]),
        outcome_transform=Standardize(m=1),
    )
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll)
    return model


# ---------------------------------------------------------------------------
# Suggestion generation
# ---------------------------------------------------------------------------

def suggest_next(
    model: SingleTaskGP,
    bounds: torch.Tensor,
    params: list[dict],
    encoding_map: dict,
    best_f: float,
    acq_name: str = "EI",
    batch_size: int = 1,
) -> pd.DataFrame:
    """
    Generate the next candidate(s) to evaluate.
    Returns a DataFrame with one row per candidate.
    """
    cat_dims = [
        i for i, p in enumerate(params) if p["type"] == "categorical"
    ]
    fixed_features_list = None

    if acq_name == "EI":
        acq = qLogExpectedImprovement(model=model, best_f=best_f)
    else:  # UCB
        acq = qUpperConfidenceBound(model=model, beta=2.0)

    if cat_dims:
        # Mixed optimisation for categorical parameters
        cat_options = {}
        for dim in cat_dims:
            p = params[dim]
            cat_options[dim] = list(range(len(p["options"])))

        candidates, _ = optimize_acqf_mixed(
            acq_function=acq,
            bounds=bounds,
            q=batch_size,
            num_restarts=10,
            raw_samples=128,
            fixed_features_list=[{d: v for d, v in zip(cat_dims, combo)}
                                  for combo in _cartesian(cat_options)],
        )
    else:
        candidates, _ = optimize_acqf(
            acq_function=acq,
            bounds=bounds,
            q=batch_size,
            num_restarts=10,
            raw_samples=128,
        )

    return decode_tensor(candidates, params, encoding_map)


def _cartesian(cat_options: dict) -> list:
    """Helper: cartesian product of categorical dimension values."""
    import itertools
    keys = list(cat_options.keys())
    vals = list(cat_options.values())
    return [dict(zip(keys, combo)) for combo in itertools.product(*vals)]


# ---------------------------------------------------------------------------
# Random initialisation
# ---------------------------------------------------------------------------

def random_initial_samples(params: list[dict], n: int, seed: Optional[int] = None) -> pd.DataFrame:
    """
    Generate n random initial experiments (Latin-hypercube-ish via numpy).
    """
    rng = np.random.default_rng(seed)
    rows = {}
    for p in params:
        name = p["name"]
        if p["type"] == "continuous":
            rows[name] = rng.uniform(p["lower"], p["upper"], size=n).round(6)
        elif p["type"] == "integer":
            rows[name] = rng.integers(p["lower"], p["upper"] + 1, size=n)
        else:
            rows[name] = rng.choice(p["options"], size=n)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Analytics helpers
# ---------------------------------------------------------------------------

def convergence_data(df: pd.DataFrame, objective_col: str, direction: str) -> pd.Series:
    """Return the running best observed value for plotting."""
    y = df[objective_col].astype(float)
    if direction == "minimize":
        return y.cummin()
    return y.cummax()


def parameter_sensitivity(
    X: torch.Tensor,
    Y: torch.Tensor,
    params: list[dict],
) -> pd.DataFrame:
    """
    Rough sensitivity: Pearson correlation of each input with the objective.
    Simple but interpretable for researchers without ML background.
    """
    Y_np = Y.detach().numpy().ravel()
    records = []
    for i, p in enumerate(params):
        x_col = X[:, i].detach().numpy()
        if np.std(x_col) == 0:
            corr = 0.0
        else:
            corr = float(np.corrcoef(x_col, Y_np)[0, 1])
        records.append({"Parameter": p["name"], "Correlation with Objective": round(corr, 4)})
    return pd.DataFrame(records).sort_values("Correlation with Objective", key=abs, ascending=False)
