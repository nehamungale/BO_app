"""
app.py
------
Streamlit prototype for Bayesian Optimisation.
Run with:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import torch
import io

import bo_engine as bo

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Bayesian Optimisation",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------
defaults = {
    "params": [],           # list of parameter dicts
    "objective_name": "",
    "objective_dir": "maximize",
    "noise_level": "low",
    "total_budget": 20,
    "n_initial": 5,
    "acq_name": "EI",
    "experiments": None,    # pd.DataFrame: all runs so far (params + objective)
    "encoding_map": {},
    "page": "Setup",
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🔬 BO Prototype")
    st.caption("Bayesian Optimisation for researchers")
    st.divider()
    page = st.radio(
        "Navigation",
        ["Setup", "Data", "Run", "Results"],
        index=["Setup", "Data", "Run", "Results"].index(st.session_state.page),
    )
    st.session_state.page = page
    st.divider()

    # Quick status
    n_exp = len(st.session_state.experiments) if st.session_state.experiments is not None else 0
    budget = st.session_state.total_budget
    st.metric("Experiments run", f"{n_exp} / {budget}")
    if st.session_state.params:
        st.caption(f"**Parameters:** {len(st.session_state.params)}")
    if st.session_state.objective_name:
        st.caption(f"**Objective:** {st.session_state.objective_name} ({st.session_state.objective_dir})")


# ---------------------------------------------------------------------------
# PAGE 1: Setup
# ---------------------------------------------------------------------------
if page == "Setup":
    st.title("⚙️ Setup")
    st.markdown("Define your search space, objective, and optimisation settings.")

    # ── Objective ──────────────────────────────────────────────────────────
    st.subheader("Objective")
    col1, col2 = st.columns(2)
    with col1:
        obj_name = st.text_input(
            "Objective name",
            value=st.session_state.objective_name,
            placeholder="e.g. yield, accuracy, cost",
        )
    with col2:
        obj_dir = st.selectbox(
            "Direction",
            ["maximize", "minimize"],
            index=0 if st.session_state.objective_dir == "maximize" else 1,
        )
    st.session_state.objective_name = obj_name
    st.session_state.objective_dir = obj_dir

    # ── Parameters ─────────────────────────────────────────────────────────
    st.subheader("Search Space — Parameters")

    with st.expander("➕ Add a parameter", expanded=not bool(st.session_state.params)):
        with st.form("add_param_form", clear_on_submit=True):
            c1, c2 = st.columns(2)
            with c1:
                p_name = st.text_input("Parameter name", placeholder="e.g. temperature")
                p_type = st.selectbox("Type", ["continuous", "integer", "categorical"])
            with c2:
                p_lower = st.number_input("Lower bound", value=0.0, help="Continuous / integer only")
                p_upper = st.number_input("Upper bound", value=1.0, help="Continuous / integer only")
                p_options = st.text_input(
                    "Categories (comma-separated)",
                    placeholder="e.g. A, B, C",
                    help="Categorical only",
                )
            add_btn = st.form_submit_button("Add parameter")

        if add_btn:
            if not p_name:
                st.error("Parameter name is required.")
            elif any(p["name"] == p_name for p in st.session_state.params):
                st.error(f"Parameter '{p_name}' already exists.")
            elif p_type == "categorical" and not p_options.strip():
                st.error("Please provide category options.")
            elif p_type != "categorical" and p_lower >= p_upper:
                st.error("Lower bound must be less than upper bound.")
            else:
                param = {"name": p_name, "type": p_type}
                if p_type == "categorical":
                    param["options"] = [o.strip() for o in p_options.split(",") if o.strip()]
                else:
                    param["lower"] = p_lower
                    param["upper"] = p_upper
                st.session_state.params.append(param)
                st.success(f"Added: {p_name}")

    # Show current parameters
    if st.session_state.params:
        st.markdown("**Current parameters:**")
        for i, p in enumerate(st.session_state.params):
            c1, c2 = st.columns([5, 1])
            with c1:
                if p["type"] == "categorical":
                    st.markdown(f"`{p['name']}` — categorical: {', '.join(p['options'])}")
                else:
                    st.markdown(f"`{p['name']}` — {p['type']}: [{p['lower']}, {p['upper']}]")
            with c2:
                if st.button("Remove", key=f"rm_{i}"):
                    st.session_state.params.pop(i)
                    st.rerun()
    else:
        st.info("No parameters defined yet. Add at least one above.")

    # ── BO Settings ────────────────────────────────────────────────────────
    st.subheader("Optimisation Settings")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.session_state.total_budget = st.number_input(
            "Total experiment budget", min_value=5, max_value=500,
            value=st.session_state.total_budget,
            help="Maximum number of experiments to run in total",
        )
    with col2:
        st.session_state.n_initial = st.number_input(
            "Initial random samples", min_value=2, max_value=50,
            value=st.session_state.n_initial,
            help="Random experiments before BO begins. Minimum ~2× number of parameters recommended.",
        )
    with col3:
        noise_label = st.selectbox(
            "Observation noise",
            ["low", "medium", "high"],
            index=["low", "medium", "high"].index(st.session_state.noise_level),
            help="Is your objective measurement noisy or reproducible?",
        )
        st.session_state.noise_level = noise_label

    acq_display = st.selectbox(
        "Acquisition strategy",
        list(bo.ACQUISITION_OPTIONS.keys()),
        index=list(bo.ACQUISITION_OPTIONS.values()).index(st.session_state.acq_name),
    )
    st.session_state.acq_name = bo.ACQUISITION_OPTIONS[acq_display]

    # ── Validate & go ──────────────────────────────────────────────────────
    st.divider()
    ready = bool(st.session_state.params) and bool(st.session_state.objective_name)
    if st.button("Save & go to Data →", type="primary", disabled=not ready):
        st.session_state.page = "Data"
        st.rerun()
    if not ready:
        st.caption("⚠️ Add at least one parameter and name the objective to continue.")


# ---------------------------------------------------------------------------
# PAGE 2: Data
# ---------------------------------------------------------------------------
elif page == "Data":
    st.title("📂 Data")

    if not st.session_state.params or not st.session_state.objective_name:
        st.warning("Please complete Setup first.")
        st.stop()

    param_names = [p["name"] for p in st.session_state.params]
    obj_col = st.session_state.objective_name
    all_cols = param_names + [obj_col]

    st.markdown(
        "Upload existing experimental data to warm-start the optimisation, "
        "or generate random initial experiments to run first."
    )

    tab1, tab2 = st.tabs(["Upload existing data", "Generate initial experiments"])

    with tab1:
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded:
            try:
                df_upload = pd.read_csv(uploaded)
                missing = [c for c in all_cols if c not in df_upload.columns]
                if missing:
                    st.error(f"CSV is missing columns: {missing}. Expected: {all_cols}")
                else:
                    df_upload = df_upload[all_cols].copy()
                    st.success(f"Loaded {len(df_upload)} rows.")
                    st.session_state.experiments = df_upload
            except Exception as e:
                st.error(f"Could not read file: {e}")

    with tab2:
        seed = st.number_input("Random seed (for reproducibility)", value=42, min_value=0)
        n_gen = st.number_input(
            "Number of initial experiments to generate",
            min_value=2, max_value=50,
            value=st.session_state.n_initial,
        )
        if st.button("Generate random experiments"):
            df_rand = bo.random_initial_samples(st.session_state.params, int(n_gen), seed=int(seed))
            df_rand[obj_col] = np.nan
            st.session_state.experiments = df_rand
            st.success(
                f"Generated {n_gen} random experiments. "
                f"Fill in the '{obj_col}' column after running them in your lab/simulation."
            )

    # ── Editable table ──────────────────────────────────────────────────────
    if st.session_state.experiments is not None:
        st.subheader("Review & Edit Data")
        st.caption("You can edit any cell. Add rows manually if needed.")

        # Build column config
        col_cfg = {}
        for p in st.session_state.params:
            if p["type"] == "categorical":
                col_cfg[p["name"]] = st.column_config.SelectboxColumn(
                    p["name"], options=p["options"]
                )
            elif p["type"] == "integer":
                col_cfg[p["name"]] = st.column_config.NumberColumn(
                    p["name"], min_value=p["lower"], max_value=p["upper"], step=1, format="%d"
                )
            else:
                col_cfg[p["name"]] = st.column_config.NumberColumn(
                    p["name"], min_value=p["lower"], max_value=p["upper"], format="%.4f"
                )
        col_cfg[obj_col] = st.column_config.NumberColumn(
            obj_col, help="Observed objective value. Leave blank if not yet run."
        )

        edited = st.data_editor(
            st.session_state.experiments,
            column_config=col_cfg,
            num_rows="dynamic",
            use_container_width=True,
            key="data_editor",
        )
        st.session_state.experiments = edited

        # Download
        csv_bytes = edited.to_csv(index=False).encode()
        st.download_button("⬇️ Download current data as CSV", csv_bytes, "experiments.csv", "text/csv")

        # Validate
        complete = edited[obj_col].notna().sum()
        total = len(edited)
        st.info(f"{complete}/{total} experiments have objective values recorded.")

        st.divider()
        if st.button("Go to Run →", type="primary"):
            st.session_state.page = "Run"
            st.rerun()


# ---------------------------------------------------------------------------
# PAGE 3: Run
# ---------------------------------------------------------------------------
elif page == "Run":
    st.title("🚀 Run")

    if not st.session_state.params or not st.session_state.objective_name:
        st.warning("Please complete Setup first.")
        st.stop()

    obj_col = st.session_state.objective_name
    param_names = [p["name"] for p in st.session_state.params]
    df = st.session_state.experiments

    if df is None or df[obj_col].notna().sum() < 2:
        st.warning("You need at least 2 completed experiments (with objective values) before BO can suggest candidates.")
        st.stop()

    n_exp = len(df)
    budget = st.session_state.total_budget

    # ── Status ──────────────────────────────────────────────────────────────
    col1, col2, col3 = st.columns(3)
    col1.metric("Experiments so far", n_exp)
    col2.metric("Budget remaining", max(0, budget - n_exp))
    best_val = df[obj_col].dropna()
    if len(best_val):
        best = best_val.max() if st.session_state.objective_dir == "maximize" else best_val.min()
        col3.metric(f"Best {obj_col} so far", f"{best:.4f}")

    if n_exp >= budget:
        st.success("🎉 Budget exhausted. Head to Results to review findings.")
        st.stop()

    st.divider()

    # ── Suggest next ────────────────────────────────────────────────────────
    st.subheader("Suggest next experiment")
    batch_size = st.number_input("How many candidates to suggest?", min_value=1, max_value=5, value=1)

    if st.button("🔍 Suggest next experiment(s)", type="primary"):
        with st.spinner("Fitting surrogate model and optimising acquisition function…"):
            try:
                df_clean = df.dropna(subset=[obj_col]).copy()
                X, enc_map = bo.encode_dataframe(df_clean, st.session_state.params)
                st.session_state.encoding_map = enc_map

                Y_raw = torch.tensor(df_clean[obj_col].values, dtype=torch.double).unsqueeze(-1)
                Y = Y_raw if st.session_state.objective_dir == "maximize" else -Y_raw

                model = bo.fit_model(X, Y, noise_level=st.session_state.noise_level)
                bounds = bo.build_bounds(st.session_state.params, enc_map)
                best_f = float(Y.max())

                suggestions = bo.suggest_next(
                    model, bounds,
                    st.session_state.params, enc_map,
                    best_f=best_f,
                    acq_name=st.session_state.acq_name,
                    batch_size=int(batch_size),
                )
                st.session_state["last_suggestions"] = suggestions
            except Exception as e:
                st.error(f"Optimisation failed: {e}")
                st.exception(e)

    if "last_suggestions" in st.session_state:
        suggestions = st.session_state["last_suggestions"]
        st.success("✅ Suggested experiment(s) to run next:")
        st.dataframe(suggestions, use_container_width=True)

        st.markdown("---")
        st.subheader("Record results")
        st.caption("After running the suggested experiment(s) in your lab/simulation, enter the objective values below.")

        with st.form("record_results"):
            result_rows = []
            for idx, row in suggestions.iterrows():
                st.markdown(f"**Candidate {idx + 1}:** {row.to_dict()}")
                val = st.number_input(
                    f"Observed {obj_col} for candidate {idx + 1}",
                    key=f"obs_{idx}",
                    format="%.6f",
                )
                result_rows.append((row, val))

            submitted = st.form_submit_button("Add results to data")

        if submitted:
            new_rows = []
            for row, val in result_rows:
                new_row = row.to_dict()
                new_row[obj_col] = val
                new_rows.append(new_row)
            new_df = pd.DataFrame(new_rows)
            st.session_state.experiments = pd.concat(
                [st.session_state.experiments, new_df], ignore_index=True
            )
            del st.session_state["last_suggestions"]
            st.success(f"Added {len(new_rows)} experiment(s). Budget used: {len(st.session_state.experiments)}/{budget}")
            st.rerun()


# ---------------------------------------------------------------------------
# PAGE 4: Results
# ---------------------------------------------------------------------------
elif page == "Results":
    st.title("📊 Results")

    df = st.session_state.experiments
    obj_col = st.session_state.objective_name

    if df is None or df[obj_col].notna().sum() < 2:
        st.warning("Not enough data yet. Run some experiments first.")
        st.stop()

    df_clean = df.dropna(subset=[obj_col]).copy().reset_index(drop=True)
    df_clean["Trial"] = df_clean.index + 1

    # ── Best result ──────────────────────────────────────────────────────────
    st.subheader("🏆 Best configuration found")
    if st.session_state.objective_dir == "maximize":
        best_row = df_clean.loc[df_clean[obj_col].idxmax()]
    else:
        best_row = df_clean.loc[df_clean[obj_col].idxmin()]

    st.dataframe(best_row.to_frame().T.drop(columns=["Trial"]), use_container_width=True)

    # ── Convergence ──────────────────────────────────────────────────────────
    st.subheader("Convergence plot")
    running_best = bo.convergence_data(df_clean, obj_col, st.session_state.objective_dir)
    chart_df = pd.DataFrame({"Trial": df_clean["Trial"], f"Best {obj_col}": running_best})
    st.line_chart(chart_df.set_index("Trial"), use_container_width=True)

    # ── All experiments ───────────────────────────────────────────────────────
    st.subheader("All experiments")
    st.dataframe(
        df_clean.sort_values(obj_col, ascending=(st.session_state.objective_dir == "minimize")),
        use_container_width=True,
    )

    # ── Parameter sensitivity ─────────────────────────────────────────────────
    st.subheader("Parameter sensitivity (correlation with objective)")
    st.caption("Pearson correlation between each parameter and the objective. Higher absolute value = stronger linear relationship.")
    try:
        X_res, enc_map_res = bo.encode_dataframe(df_clean, st.session_state.params)
        Y_res = torch.tensor(df_clean[obj_col].values, dtype=torch.double).unsqueeze(-1)
        sens_df = bo.parameter_sensitivity(X_res, Y_res, st.session_state.params)
        st.bar_chart(sens_df.set_index("Parameter"), use_container_width=True)
    except Exception as e:
        st.warning(f"Could not compute sensitivity: {e}")

    # ── Export ────────────────────────────────────────────────────────────────
    st.divider()
    csv_bytes = df_clean.drop(columns=["Trial"]).to_csv(index=False).encode()
    st.download_button("⬇️ Export all results as CSV", csv_bytes, "bo_results.csv", "text/csv")
