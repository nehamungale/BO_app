# Bayesian Optimisation Prototype

A no-code Streamlit app for researchers to run Bayesian Optimisation experiments without needing to understand the underlying mathematics or write any code.

Built on [BoTorch](https://botorch.org/) with a Gaussian Process surrogate model.

---

## Features

- Define continuous, integer, and categorical search parameters
- Choose to maximise or minimise your objective
- Upload existing experimental data or generate random initial samples
- Manually verify and edit data before running
- BO suggests the next best experiment(s) to run
- Record results and iterate until budget is exhausted
- Convergence plot, best configuration summary, and parameter sensitivity analysis
- Export all results as CSV

---

## Setup

### Prerequisites

- Python 3.10 or higher
- pip

### Install

```bash
git clone https://github.com/YOUR_USERNAME/bo_app.git
cd bo_app
pip install -r requirements.txt
```

> **Note:** BoTorch depends on PyTorch. If you have a GPU, install the appropriate CUDA version of PyTorch first from [pytorch.org](https://pytorch.org/get-started/locally/) before running `pip install -r requirements.txt`.

### Run

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

---

## Usage

1. **Setup** — Define your parameters (search space), objective, and optimisation settings.
2. **Data** — Upload existing data or generate random initial experiments. Edit the table to verify values.
3. **Run** — Click "Suggest next experiment(s)". Run the suggestion in your lab or simulation. Record the result. Repeat.
4. **Results** — View the best configuration found, convergence plot, and parameter sensitivity.

---

## File structure

```
bo_app/
├── app.py           # Streamlit UI (4 pages)
├── bo_engine.py     # All BoTorch/optimisation logic
├── requirements.txt
└── README.md
```

---

## Acquisition strategies

| Option | Description |
|--------|-------------|
| Expected Improvement (recommended) | Balances exploring new areas and exploiting known good ones |
| Upper Confidence Bound (explore more) | Tends to explore more; useful early on or in noisy settings |
| Probability of Improvement (conservative) | Focuses on incremental improvements; more exploitative |

---

## Limitations (v1)

- Single objective only (no multi-objective / Pareto front)
- No constraints on parameters
- Sequential suggestions only (no true parallel async evaluation)
- CPU only (no GPU acceleration)

These are planned for v2.
