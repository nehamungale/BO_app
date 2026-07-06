"""
bo_engine.py
------------
All BoTorch logic lives here, isolated from the Streamlit UI.
Supports:
  - Single-objective BO  (SingleTaskGP + qLog acquisition functions)
  - Multi-objective BO   (ModelListGP + qNEHVI)
  - EGBO                 (Evolutionary-Guided BO: EA population → GP surrogate filter)
"""

import itertools
import torch
import pandas as pd
import numpy as np
from typing import Optional

# GP models
from botorch.models import SingleTaskGP, ModelListGP
from botorch.models.transforms.input import Normalize
from botorch.models.transforms.outcome import Standardize
from botorch.fit import fit_gpytorch_mll
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.mlls.sum_marginal_log_likelihood import SumMarginalLogLikelihood

# Single-objective acquisition (q-batch safe)
from botorch.acquisition import (
    qLogExpectedImprovement,
    qLogNoisyExpectedImprovement,
    qUpperConfidenceBound,
)

# Multi-objective acquisition
from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement

# Optimisers
from botorch.optim import optimize_acqf, optimize_acqf_mixed

# Pareto utilities
from botorch.utils.multi_objective.pareto import is_non_dominated
from botorch.utils.multi_objective.hypervolume import Hypervolume

# ---------------------------------------------------------------------------
# Strategy / acquisition labels
# ---------------------------------------------------------------------------

ACQUISITION_OPTIONS = {
    "Expected Improvement (recommended)": "EI",
    "Upper Confidence Bound (explore more)": "UCB",
    "Probability of Improvement (conservative)": "PI",
}

STRATEGY_OPTIONS = {
    "Standard Bayesian Optimisation": "BO",
    "Evolutionary-Guided BO (EGBO) — recommended for complex / multi-modal landscapes": "EGBO",
}


# ---------------------------------------------------------------------------
# Data helpers  (shared by all strategies)
# ---------------------------------------------------------------------------

def encode_dataframe(df: pd.DataFrame, params: list[dict]) -> tuple[torch.Tensor, dict]:
    """
    Convert a raw DataFrame into a float tensor X [n, d].
    Categorical columns are integer-encoded.
    Returns (X, encoding_map).
    """
    encoding_map: dict = {}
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
    """Convert a float tensor [n, d] back to a human-readable DataFrame."""
    rows: dict = {}
    X_np = X.detach().cpu().numpy()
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
    """Build the [2, d] bounds tensor BoTorch expects."""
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
    return torch.tensor([lowers, uppers], dtype=torch.double)


def build_Y_tensor(
    df: pd.DataFrame,
    objectives: list[dict],
) -> torch.Tensor:
    """
    Stack objective columns into Y [n, m], sign-flipping minimised objectives
    so that internally everything is maximised.
    """
    cols = []
    for obj in objectives:
        y = df[obj["name"]].astype(float).values
        if obj["direction"] == "minimize":
            y = -y
        cols.append(y)
    return torch.tensor(np.column_stack(cols), dtype=torch.double)


def _cartesian(cat_options: dict) -> list[dict]:
    keys = list(cat_options.keys())
    vals = list(cat_options.values())
    return [dict(zip(keys, combo)) for combo in itertools.product(*vals)]


# ---------------------------------------------------------------------------
# Random initialisation
# ---------------------------------------------------------------------------

def random_initial_samples(
    params: list[dict], n: int, seed: Optional[int] = None
) -> pd.DataFrame:
    """Generate n random initial experiments."""
    rng = np.random.default_rng(seed)
    rows: dict = {}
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
# Single-objective: model + suggest
# ---------------------------------------------------------------------------

def fit_model(
    X: torch.Tensor,
    Y: torch.Tensor,
    noise_level: str = "low",
) -> SingleTaskGP:
    """
    Fit a SingleTaskGP. Y is [n, 1], already sign-flipped for minimisation.
    """
    model = SingleTaskGP(
        train_X=X,
        train_Y=Y,
        input_transform=Normalize(d=X.shape[-1]),
        outcome_transform=Standardize(m=1),
    )
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll)
    return model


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
    Single-objective: suggest next batch via qLog acquisition functions.
    Works correctly for batch_size=1 and batch_size>1.
    """
    if acq_name == "EI":
        acq = qLogExpectedImprovement(model=model, best_f=best_f)
    else:  # UCB
        acq = qUpperConfidenceBound(model=model, beta=2.0)

    cat_dims = [i for i, p in enumerate(params) if p["type"] == "categorical"]

    if cat_dims:
        cat_options = {dim: list(range(len(params[dim]["options"]))) for dim in cat_dims}
        candidates, _ = optimize_acqf_mixed(
            acq_function=acq,
            bounds=bounds,
            q=batch_size,
            num_restarts=10,
            raw_samples=128,
            fixed_features_list=_cartesian(cat_options),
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


# ---------------------------------------------------------------------------
# Multi-objective: model + suggest
# ---------------------------------------------------------------------------

def fit_mobo_model(
    X: torch.Tensor,
    Y: torch.Tensor,
    noise_level: str = "low",
) -> ModelListGP:
    """
    Fit a ModelListGP: one independent SingleTaskGP per objective.
    Y is [n, m], all objectives already sign-flipped to maximise.
    """
    m = Y.shape[-1]
    models = []
    for j in range(m):
        gp = SingleTaskGP(
            train_X=X,
            train_Y=Y[:, j : j + 1],
            input_transform=Normalize(d=X.shape[-1]),
            outcome_transform=Standardize(m=1),
        )
        models.append(gp)
    model = ModelListGP(*models)
    mll = SumMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll)
    return model


def suggest_next_mobo(
    model: ModelListGP,
    bounds: torch.Tensor,
    params: list[dict],
    encoding_map: dict,
    Y_observed: torch.Tensor,
    ref_point: torch.Tensor,
    batch_size: int = 1,
) -> pd.DataFrame:
    """
    Multi-objective: suggest next batch via qNEHVI (noisy EHVI).
    Y_observed is [n, m], sign-flipped so all objectives are maximised.
    ref_point is [m] — worst acceptable values in the maximised space.
    """
    acq = qLogNoisyExpectedHypervolumeImprovement(
        model=model,
        ref_point=ref_point,
        X_baseline=model.train_inputs[0][0],  # X from first sub-model
        prune_baseline=True,
    )

    cat_dims = [i for i, p in enumerate(params) if p["type"] == "categorical"]

    if cat_dims:
        cat_options = {dim: list(range(len(params[dim]["options"]))) for dim in cat_dims}
        candidates, _ = optimize_acqf_mixed(
            acq_function=acq,
            bounds=bounds,
            q=batch_size,
            num_restarts=5,
            raw_samples=64,
            fixed_features_list=_cartesian(cat_options),
        )
    else:
        candidates, _ = optimize_acqf(
            acq_function=acq,
            bounds=bounds,
            q=batch_size,
            num_restarts=5,
            raw_samples=64,
        )

    return decode_tensor(candidates, params, encoding_map)


# ---------------------------------------------------------------------------
# EGBO: Evolutionary-Guided Bayesian Optimisation
# ---------------------------------------------------------------------------
#
# Core idea:
#   1. Seed a population from the current Pareto front (or best points).
#   2. Run evolutionary operators (mutation, crossover) to generate many
#      candidate points cheaply — no function evaluations needed.
#   3. Score all candidates through the GP surrogate (NEHVI or EI).
#   4. Return the top-scoring candidates.
#
# The EA explores; the GP acts as a cheap surrogate filter.
# This is more effective than gradient-based acq optimisation when the
# landscape is multi-modal or the search space is mixed/categorical.
# ---------------------------------------------------------------------------

def _clip_to_bounds(X: np.ndarray, params: list[dict]) -> np.ndarray:
    """Clip a candidate array to parameter bounds."""
    for i, p in enumerate(params):
        if p["type"] == "categorical":
            X[:, i] = np.clip(X[:, i], 0, len(p["options"]) - 1)
        else:
            X[:, i] = np.clip(X[:, i], p["lower"], p["upper"])
            if p["type"] == "integer":
                X[:, i] = np.round(X[:, i])
    return X


def _ea_population(
    seed_X: np.ndarray,
    params: list[dict],
    pop_size: int = 512,
    mutation_sigma: float = 0.05,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Generate a population of candidates via mutation and crossover.

    seed_X: [n_seed, d] — starting individuals (Pareto front or top-k).
    Operators:
      - Gaussian mutation on continuous/integer dims (sigma relative to range)
      - Uniform crossover between two random parents
      - Random immigrants to maintain diversity
    """
    if rng is None:
        rng = np.random.default_rng()

    n_seed, d = seed_X.shape
    population = []

    # Keep the seeds themselves
    population.append(seed_X.copy())

    # --- Mutation ---
    n_mutants = pop_size // 2
    parent_idx = rng.integers(0, n_seed, size=n_mutants)
    mutants = seed_X[parent_idx].copy().astype(float)
    for i, p in enumerate(params):
        if p["type"] == "categorical":
            # Random category flip with probability 0.2
            flip_mask = rng.random(n_mutants) < 0.2
            mutants[flip_mask, i] = rng.integers(0, len(p["options"]), size=flip_mask.sum())
        else:
            param_range = float(p["upper"] - p["lower"])
            noise = rng.normal(0, mutation_sigma * param_range, size=n_mutants)
            mutants[:, i] += noise
    population.append(mutants)

    # --- Crossover ---
    n_cross = pop_size - n_mutants - n_seed
    if n_cross > 0 and n_seed >= 2:
        p1_idx = rng.integers(0, n_seed, size=n_cross)
        p2_idx = rng.integers(0, n_seed, size=n_cross)
        mask = rng.random((n_cross, d)) < 0.5
        children = np.where(mask, seed_X[p1_idx], seed_X[p2_idx]).astype(float)
        population.append(children)

    pop = np.vstack(population)
    pop = _clip_to_bounds(pop, params)
    # Shuffle and trim to pop_size
    idx = rng.permutation(len(pop))[:pop_size]
    return pop[idx]


def egbo_suggest(
    model,                          # SingleTaskGP or ModelListGP
    bounds: torch.Tensor,
    params: list[dict],
    encoding_map: dict,
    X_observed: torch.Tensor,
    Y_observed: torch.Tensor,       # [n, m], sign-flipped to maximise
    objectives: list[dict],
    ref_point: Optional[torch.Tensor] = None,
    batch_size: int = 1,
    pop_size: int = 512,
    mutation_sigma: float = 0.05,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """
    EGBO: EA generates candidates, GP surrogate scores them.

    Works for both single-objective (m=1) and multi-objective (m>1).
    For multi-objective, scoring uses predicted hypervolume contribution.
    For single-objective, scoring uses predicted mean.
    """
    rng = np.random.default_rng(seed)
    m = Y_observed.shape[-1]

    # --- 1. Seed population from Pareto front (or best-k for single-obj) ---
    if m > 1:
        pareto_mask = is_non_dominated(Y_observed)
        seed_X_t = X_observed[pareto_mask]
    else:
        k = min(10, len(X_observed))
        top_idx = Y_observed[:, 0].topk(k).indices
        seed_X_t = X_observed[top_idx]

    seed_X = seed_X_t.detach().cpu().numpy()

    # --- 2. Evolutionary operators → large candidate pool ---
    pop_np = _ea_population(seed_X, params, pop_size=pop_size,
                            mutation_sigma=mutation_sigma, rng=rng)
    pop_t = torch.tensor(pop_np, dtype=torch.double)

    # --- 3. Score via GP surrogate (no real evaluations) ---
    model.eval()
    with torch.no_grad():
        if m == 1:
            # Single-objective: use posterior mean
            posterior = model.posterior(pop_t)
            scores = posterior.mean.squeeze(-1)  # [pop_size]
        else:
            # Multi-objective: approximate hypervolume contribution per candidate
            # by computing predicted means and checking Pareto dominance
            # relative to the current front + candidate
            posteriors = [model.models[j].posterior(pop_t) for j in range(m)]
            pred_means = torch.cat(
                [p.mean for p in posteriors], dim=-1
            )  # [pop_size, m]

            # Score = number of current Pareto points dominated by this candidate
            # (a lightweight proxy for hypervolume contribution)
            Y_front = Y_observed[is_non_dominated(Y_observed)]  # [nf, m]
            # dominance: candidate dominates a point if it's >= in all dims
            # shape: [pop_size, nf]
            dom = (pred_means.unsqueeze(1) >= Y_front.unsqueeze(0)).all(dim=-1)
            scores = dom.sum(dim=-1).float()  # [pop_size]

            # Break ties with distance to utopia point
            utopia = Y_observed.max(dim=0).values
            dist = -((pred_means - utopia) ** 2).sum(dim=-1).sqrt()
            scores = scores + 0.01 * dist

    # --- 4. Pick top batch_size unique candidates ---
    top_idx = scores.topk(min(batch_size * 10, len(scores))).indices
    top_candidates = pop_t[top_idx]

    # Deduplicate by rounding and keeping unique rows
    seen = set()
    unique_candidates = []
    for row in top_candidates:
        key = tuple(row.round(decimals=4).tolist())
        if key not in seen:
            seen.add(key)
            unique_candidates.append(row)
        if len(unique_candidates) >= batch_size:
            break

    # Pad with random candidates if not enough unique ones
    while len(unique_candidates) < batch_size:
        rand_idx = rng.integers(0, len(pop_t))
        unique_candidates.append(pop_t[rand_idx])

    candidates = torch.stack(unique_candidates[:batch_size])
    return decode_tensor(candidates, params, encoding_map)


# ---------------------------------------------------------------------------
# Pareto / results helpers
# ---------------------------------------------------------------------------

def get_pareto_front(
    df: pd.DataFrame,
    objectives: list[dict],
) -> pd.DataFrame:
    """
    Return the subset of df on the Pareto front.
    Works for 1 or more objectives.
    """
    Y = build_Y_tensor(df, objectives)
    mask = is_non_dominated(Y)
    return df[mask.numpy()].copy()


def compute_hypervolume(
    Y: torch.Tensor,
    ref_point: torch.Tensor,
) -> float:
    """Compute hypervolume indicator. Y is [n, m], all maximised."""
    pareto_mask = is_non_dominated(Y)
    Y_front = Y[pareto_mask]
    hv = Hypervolume(ref_point=ref_point)
    return hv.compute(Y_front)


def auto_ref_point(Y: torch.Tensor, slack: float = 0.1) -> torch.Tensor:
    """
    Derive a reference point automatically as
    min(Y) - slack * range(Y) per objective.
    """
    y_min = Y.min(dim=0).values
    y_max = Y.max(dim=0).values
    return y_min - slack * (y_max - y_min).clamp(min=1e-6)


# ---------------------------------------------------------------------------
# Analytics helpers
# ---------------------------------------------------------------------------

def convergence_data(
    df: pd.DataFrame, objective_col: str, direction: str
) -> pd.Series:
    """Running best observed value for single-objective convergence plot."""
    y = df[objective_col].astype(float)
    return y.cummin() if direction == "minimize" else y.cummax()


def parameter_sensitivity(
    X: torch.Tensor,
    Y: torch.Tensor,
    params: list[dict],
    obj_name: str = "objective",
) -> pd.DataFrame:
    """
    Pearson correlation of each input with a single objective column.
    Y is [n, 1].
    """
    Y_np = Y.detach().cpu().numpy().ravel()
    records = []
    for i, p in enumerate(params):
        x_col = X[:, i].detach().cpu().numpy()
        corr = 0.0 if np.std(x_col) == 0 else float(np.corrcoef(x_col, Y_np)[0, 1])
        records.append({
            "Parameter": p["name"],
            f"Correlation with {obj_name}": round(corr, 4),
        })
    return (
        pd.DataFrame(records)
        .sort_values(f"Correlation with {obj_name}", key=abs, ascending=False)
    )
