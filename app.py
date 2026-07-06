"""
app.py
------
Streamlit prototype for Bayesian Optimisation.
Supports: single-objective BO, multi-objective BO (qNEHVI), EGBO.
Run with:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import torch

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
    "params": [],
    "objectives": [],           # list of {name, direction}
    "strategy": "BO",           # "BO" or "EGBO"
    "acq_name": "EI",
    "noise_level": "low",
    "total_budget": 20,
    "n_initial": 5,
    "experiments": None,        # pd.DataFrame
    "encoding_map": {},
    "page": "Setup",
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


def obj_cols() -> list[str]:
    return [o["name"] for o in st.session_state.objectives]

def param_names() -> list[str]:
    return [p["name"] for p in st.session_state.params]

def is_multi() -> bool:
    return len(st.session_state.objectives) > 1


# ---------------------------------------------------------------------------
# Sidebar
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

    n_exp = len(st.session_state.experiments) if st.session_state.experiments is not None else 0
    budget = st.session_state.total_budget
    st.metric("Experiments run", f"{n_exp} / {budget}")
    if st.session_state.params:
        st.caption(f"**Parameters:** {len(st.session_state.params)}")
    if st.session_state.objectives:
        obj_summary = ", ".join(f"{o['name']} ({o['direction'][:3]})" for o in st.session_state.objectives)
        st.caption(f"**Objectives:** {obj_summary}")
    st.caption(f"**Strategy:** {st.session_state.strategy}")


# ===========================================================================
# PAGE 1: Setup
# ===========================================================================
if page == "Setup":
    st.title("⚙️ Setup")
    st.markdown("Define parameters, objectives, strategy, and budget.")

    # ── Strategy ────────────────────────────────────────────────────────────
    st.subheader("Optimisation Strategy")
    strategy_display = st.selectbox(
        "Strategy",
        list(bo.STRATEGY_OPTIONS.keys()),
        index=list(bo.STRATEGY_OPTIONS.values()).index(st.session_state.strategy),
        help=(
            "**Standard BO** — gradient-based acquisition optimisation. "
            "Best for smooth, low-dimensional problems.\n\n"
            "**EGBO** — evolutionary population explores the space, "
            "the GP surrogate scores candidates cheaply. "
            "Better for multi-modal, high-dimensional, or mixed spaces."
        ),
    )
    st.session_state.strategy = bo.STRATEGY_OPTIONS[strategy_display]

    # ── Objectives ──────────────────────────────────────────────────────────
    st.subheader("Objectives")
    st.caption("Add one objective for single-objective BO, or multiple for multi-objective / Pareto optimisation.")

    with st.expander("➕ Add an objective", expanded=not bool(st.session_state.objectives)):
        with st.form("add_obj_form", clear_on_submit=True):
            c1, c2 = st.columns(2)
            with c1:
                o_name = st.text_input("Objective name", placeholder="e.g. yield, cost, accuracy")
            with c2:
                o_dir = st.selectbox("Direction", ["maximize", "minimize"])
            add_obj = st.form_submit_button("Add objective")
        if add_obj:
            if not o_name:
                st.error("Objective name is required.")
            elif any(o["name"] == o_name for o in st.session_state.objectives):
                st.error(f"'{o_name}' already exists.")
            else:
                st.session_state.objectives.append({"name": o_name, "direction": o_dir})
                st.success(f"Added: {o_name} ({o_dir})")

    if st.session_state.objectives:
        st.markdown("**Current objectives:**")
        for i, o in enumerate(st.session_state.objectives):
            c1, c2 = st.columns([5, 1])
            with c1:
                icon = "🔼" if o["direction"] == "maximize" else "🔽"
                st.markdown(f"{icon} `{o['name']}` — {o['direction']}")
            with c2:
                if st.button("Remove", key=f"rm_obj_{i}"):
                    st.session_state.objectives.pop(i)
                    st.rerun()

        if is_multi() and st.session_state.strategy == "BO":
            st.info("💡 Multiple objectives detected — will use **qNEHVI** (multi-objective BO). Consider EGBO for faster candidate generation.")
    else:
        st.info("Add at least one objective.")

    # ── Parameters ──────────────────────────────────────────────────────────
    st.subheader("Search Space — Parameters")

    with st.expander("➕ Add a parameter", expanded=not bool(st.session_state.params)):
        with st.form("add_param_form", clear_on_submit=True):
            c1, c2 = st.columns(2)
            with c1:
                p_name = st.text_input("Parameter name", placeholder="e.g. temperature")
                p_type = st.selectbox("Type", ["continuous", "integer", "categorical"])
            with c2:
                p_lower = st.number_input("Lower bound", value=0.0)
                p_upper = st.number_input("Upper bound", value=1.0)
                p_options = st.text_input("Categories (comma-separated)", placeholder="e.g. A, B, C")
            add_param = st.form_submit_button("Add parameter")
        if add_param:
            if not p_name:
                st.error("Parameter name is required.")
            elif any(p["name"] == p_name for p in st.session_state.params):
                st.error(f"Parameter '{p_name}' already exists.")
            elif p_type == "categorical" and not p_options.strip():
                st.error("Provide category options.")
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
                if st.button("Remove", key=f"rm_p_{i}"):
                    st.session_state.params.pop(i)
                    st.rerun()
    else:
        st.info("No parameters defined yet.")

    # ── BO Settings ──────────────────────────────────────────────────────────
    st.subheader("Optimisation Settings")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.session_state.total_budget = st.number_input(
            "Total budget", min_value=5, max_value=500,
            value=st.session_state.total_budget,
        )
    with c2:
        st.session_state.n_initial = st.number_input(
            "Initial random samples", min_value=2, max_value=50,
            value=st.session_state.n_initial,
            help="Random experiments run before BO/EGBO begins.",
        )
    with c3:
        st.session_state.noise_level = st.selectbox(
            "Observation noise",
            ["low", "medium", "high"],
            index=["low", "medium", "high"].index(st.session_state.noise_level),
        )

    # Acquisition only relevant for standard single-obj BO
    if st.session_state.strategy == "BO" and not is_multi():
        acq_display = st.selectbox(
            "Acquisition function",
            list(bo.ACQUISITION_OPTIONS.keys()),
            index=list(bo.ACQUISITION_OPTIONS.values()).index(st.session_state.acq_name),
        )
        st.session_state.acq_name = bo.ACQUISITION_OPTIONS[acq_display]
    elif st.session_state.strategy == "BO" and is_multi():
        st.info("Multi-objective BO uses **qNEHVI** automatically — no acquisition selection needed.")
    else:
        st.info("EGBO uses evolutionary operators + GP surrogate scoring — no acquisition selection needed.")

    # EGBO-specific settings
    if st.session_state.strategy == "EGBO":
        with st.expander("EGBO settings"):
            st.session_state["egbo_pop_size"] = st.number_input(
                "EA population size", min_value=64, max_value=2048,
                value=st.session_state.get("egbo_pop_size", 512),
                help="Larger = more diverse candidates but slower scoring.",
            )
            st.session_state["egbo_mutation_sigma"] = st.slider(
                "Mutation strength (σ, relative to parameter range)",
                0.01, 0.5,
                value=st.session_state.get("egbo_mutation_sigma", 0.05),
                help="Higher = more exploration. Lower = more exploitation.",
            )

    st.divider()
    ready = bool(st.session_state.params) and bool(st.session_state.objectives)
    if st.button("Save & go to Data →", type="primary", disabled=not ready):
        st.session_state.page = "Data"
        st.rerun()
    if not ready:
        st.caption("⚠️ Add at least one parameter and one objective to continue.")


# ===========================================================================
# PAGE 2: Data
# ===========================================================================
elif page == "Data":
    st.title("📂 Data")

    if not st.session_state.params or not st.session_state.objectives:
        st.warning("Complete Setup first.")
        st.stop()

    all_cols = param_names() + obj_cols()

    st.markdown(
        "Upload existing experimental data to warm-start BO, "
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
                    st.error(f"Missing columns: {missing}. Expected: {all_cols}")
                else:
                    st.session_state.experiments = df_upload[all_cols].copy()
                    st.success(f"Loaded {len(df_upload)} rows.")
            except Exception as e:
                st.error(f"Could not read file: {e}")

    with tab2:
        seed = st.number_input("Random seed", value=42, min_value=0)
        n_gen = st.number_input("Number of initial experiments", min_value=2, max_value=50,
                                value=st.session_state.n_initial)
        if st.button("Generate random experiments"):
            df_rand = bo.random_initial_samples(st.session_state.params, int(n_gen), seed=int(seed))
            for o in st.session_state.objectives:
                df_rand[o["name"]] = np.nan
            st.session_state.experiments = df_rand
            st.success(f"Generated {n_gen} experiments. Fill in objective columns after running them.")

    if st.session_state.experiments is not None:
        st.subheader("Review & Edit Data")

        col_cfg = {}
        for p in st.session_state.params:
            if p["type"] == "categorical":
                col_cfg[p["name"]] = st.column_config.SelectboxColumn(p["name"], options=p["options"])
            elif p["type"] == "integer":
                col_cfg[p["name"]] = st.column_config.NumberColumn(
                    p["name"], min_value=p["lower"], max_value=p["upper"], step=1, format="%d")
            else:
                col_cfg[p["name"]] = st.column_config.NumberColumn(
                    p["name"], min_value=p["lower"], max_value=p["upper"], format="%.4f")
        for o in st.session_state.objectives:
            col_cfg[o["name"]] = st.column_config.NumberColumn(
                o["name"], help=f"{o['direction']}. Leave blank if not yet observed.")

        edited = st.data_editor(
            st.session_state.experiments,
            column_config=col_cfg,
            num_rows="dynamic",
            use_container_width=True,
            key="data_editor",
        )
        # Do NOT write back inline here. Only commit on explicit save.

        col_dl, col_save = st.columns([3, 1])
        with col_dl:
            csv_bytes = edited.to_csv(index=False).encode()
            st.download_button("⬇️ Download CSV", csv_bytes, "experiments.csv", "text/csv")
        with col_save:
            if st.button("💾 Save edits", type="primary"):
                st.session_state.experiments = edited
                st.success("Saved.")

        # Completeness summary reads from edited (live preview), not session state
        for o in st.session_state.objectives:
            n_complete = edited[o["name"]].notna().sum()
            st.caption(f"`{o['name']}`: {n_complete}/{len(edited)} observed")

        st.divider()
        if st.button("Go to Run →", type="primary"):
            st.session_state.page = "Run"
            st.rerun()


# ===========================================================================
# PAGE 3: Run
# ===========================================================================
elif page == "Run":
    st.title("🚀 Run")

    if not st.session_state.params or not st.session_state.objectives:
        st.warning("Complete Setup first.")
        st.stop()

    df = st.session_state.experiments
    objectives = st.session_state.objectives
    multi = is_multi()

    # Require all objectives to have at least some data
    if df is None:
        st.warning("Add data first.")
        st.stop()

    # Rows where ALL objectives are observed
    complete_mask = df[obj_cols()].notna().all(axis=1)
    n_complete = complete_mask.sum()

    if n_complete < 2:
        st.warning(f"Need at least 2 fully observed experiments. Currently: {n_complete}.")
        st.stop()

    n_exp = len(df)
    budget = st.session_state.total_budget

    # ── Status ──────────────────────────────────────────────────────────────
    cols = st.columns(2 + len(objectives))
    cols[0].metric("Experiments", n_exp)
    cols[1].metric("Budget remaining", max(0, budget - n_exp))
    for j, o in enumerate(objectives):
        vals = df[o["name"]].dropna()
        if len(vals):
            best = vals.min() if o["direction"] == "minimize" else vals.max()
            cols[2 + j].metric(f"Best {o['name']}", f"{best:.4f}")

    if n_exp >= budget:
        st.success("🎉 Budget exhausted. Check Results.")
        st.stop()

    st.divider()
    strategy = st.session_state.strategy
    st.subheader(f"Suggest next experiment — {'EGBO' if strategy == 'EGBO' else ('Multi-obj BO' if multi else 'BO')}")

    batch_size = st.number_input("Candidates to suggest", min_value=1, max_value=10, value=1)

    if st.button("🔍 Suggest next experiment(s)", type="primary"):
        with st.spinner("Fitting surrogate model and generating suggestions…"):
            try:
                df_clean = df[complete_mask].copy()
                X, enc_map = bo.encode_dataframe(df_clean, st.session_state.params)
                st.session_state.encoding_map = enc_map
                bounds = bo.build_bounds(st.session_state.params, enc_map)

                # Y: sign-flipped so all objectives are internally maximised
                Y = bo.build_Y_tensor(df_clean, objectives)

                if strategy == "EGBO":
                    # ── EGBO: fit model then use EA + surrogate scoring ──
                    if multi:
                        model = bo.fit_mobo_model(X, Y, noise_level=st.session_state.noise_level)
                    else:
                        model = bo.fit_model(X, Y, noise_level=st.session_state.noise_level)

                    suggestions = bo.egbo_suggest(
                        model=model,
                        bounds=bounds,
                        params=st.session_state.params,
                        encoding_map=enc_map,
                        X_observed=X,
                        Y_observed=Y,
                        objectives=objectives,
                        batch_size=int(batch_size),
                        pop_size=st.session_state.get("egbo_pop_size", 512),
                        mutation_sigma=st.session_state.get("egbo_mutation_sigma", 0.05),
                    )

                elif multi:
                    # ── Multi-objective standard BO (qNEHVI) ──
                    model = bo.fit_mobo_model(X, Y, noise_level=st.session_state.noise_level)
                    ref_point = bo.auto_ref_point(Y)

                    suggestions = bo.suggest_next_mobo(
                        model=model,
                        bounds=bounds,
                        params=st.session_state.params,
                        encoding_map=enc_map,
                        Y_observed=Y,
                        ref_point=ref_point,
                        batch_size=int(batch_size),
                    )

                else:
                    # ── Single-objective standard BO ──
                    model = bo.fit_model(X, Y, noise_level=st.session_state.noise_level)
                    best_f = float(Y.max())

                    suggestions = bo.suggest_next(
                        model=model,
                        bounds=bounds,
                        params=st.session_state.params,
                        encoding_map=enc_map,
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
        st.success("✅ Suggested experiment(s):")
        st.dataframe(suggestions, use_container_width=True)

        st.markdown("---")
        st.subheader("Record results")
        st.caption("Run these in your lab/simulation, then enter the observed objective values.")

        with st.form("record_results"):
            result_rows = []
            for idx, row in suggestions.reset_index(drop=True).iterrows():
                st.markdown(f"**Candidate {idx + 1}:** {row.to_dict()}")
                obj_vals = {}
                for o in objectives:
                    v = st.number_input(
                        f"{o['name']} (candidate {idx + 1})",
                        key=f"obs_{idx}_{o['name']}",
                        value=None,
                        placeholder="Enter observed value",
                        format="%.6f",
                    )
                    obj_vals[o["name"]] = v
                result_rows.append((row, obj_vals))

            submitted = st.form_submit_button("Add results to data")

        if submitted:
            # Reject if any objective value was left blank
            missing = [
                o["name"]
                for _, obj_vals in result_rows
                for o in objectives
                if obj_vals[o["name"]] is None
            ]
            if missing:
                st.error(f"Please fill in all objective values before submitting. Missing: {set(missing)}")
            else:
                new_rows = []
                for row, obj_vals in result_rows:
                    new_row = row.to_dict()
                    new_row.update(obj_vals)
                    new_rows.append(new_row)
                new_df = pd.DataFrame(new_rows)
                for col in obj_cols():
                    if col not in new_df.columns:
                        new_df[col] = np.nan
                st.session_state.experiments = pd.concat(
                    [st.session_state.experiments, new_df], ignore_index=True
                )
                del st.session_state["last_suggestions"]
                st.success(f"Added {len(new_rows)} result(s). Total: {len(st.session_state.experiments)}/{budget}")
                st.rerun()


# ===========================================================================
# PAGE 4: Results
# ===========================================================================
elif page == "Results":
    st.title("📊 Results")

    df = st.session_state.experiments
    objectives = st.session_state.objectives
    multi = is_multi()

    if df is None or df[obj_cols()].notna().all(axis=1).sum() < 2:
        st.warning("Not enough data yet.")
        st.stop()

    complete_mask = df[obj_cols()].notna().all(axis=1)
    df_clean = df[complete_mask].copy().reset_index(drop=True)
    df_clean["Trial"] = df_clean.index + 1

    if multi:
        # ── Multi-objective results ──────────────────────────────────────────
        st.subheader("🏆 Pareto Front")
        pareto_df = bo.get_pareto_front(df_clean, objectives)
        st.caption(f"{len(pareto_df)} non-dominated solutions found.")
        st.dataframe(pareto_df.reset_index(drop=True), use_container_width=True)

        if len(objectives) == 2:
            st.subheader("Pareto scatter plot")
            o1, o2 = objectives[0]["name"], objectives[1]["name"]
            import altair as alt
            chart = (
                alt.Chart(df_clean)
                .mark_circle(size=60, opacity=0.6)
                .encode(x=o1, y=o2, tooltip=param_names() + obj_cols())
                + alt.Chart(pareto_df)
                .mark_circle(size=120, color="red", opacity=0.9)
                .encode(x=o1, y=o2, tooltip=param_names() + obj_cols())
            ).interactive()
            st.altair_chart(chart, use_container_width=True)
            st.caption("🔴 Red = Pareto front  🔵 Blue = all experiments")

        # Hypervolume over trials
        st.subheader("Hypervolume over trials")
        Y_all = bo.build_Y_tensor(df_clean, objectives)
        ref_pt = bo.auto_ref_point(Y_all)
        hv_vals = []
        for t in range(2, len(df_clean) + 1):
            Y_t = bo.build_Y_tensor(df_clean.iloc[:t], objectives)
            hv_vals.append(bo.compute_hypervolume(Y_t, ref_pt))
        hv_df = pd.DataFrame({"Trial": range(2, len(df_clean) + 1), "Hypervolume": hv_vals})
        st.line_chart(hv_df.set_index("Trial"), use_container_width=True)

    else:
        # ── Single-objective results ─────────────────────────────────────────
        o = objectives[0]
        obj_col = o["name"]

        st.subheader("🏆 Best configuration found")
        best_row = (
            df_clean.loc[df_clean[obj_col].idxmin()]
            if o["direction"] == "minimize"
            else df_clean.loc[df_clean[obj_col].idxmax()]
        )
        st.dataframe(best_row.to_frame().T.drop(columns=["Trial"]), use_container_width=True)

        st.subheader("Convergence plot")
        running_best = bo.convergence_data(df_clean, obj_col, o["direction"])
        chart_df = pd.DataFrame({"Trial": df_clean["Trial"], f"Best {obj_col}": running_best})
        st.line_chart(chart_df.set_index("Trial"), use_container_width=True)

        st.subheader("Parameter sensitivity")
        st.caption("Pearson correlation between each parameter and the objective.")
        try:
            X_res, _ = bo.encode_dataframe(df_clean, st.session_state.params)
            Y_res = torch.tensor(df_clean[obj_col].values, dtype=torch.double).unsqueeze(-1)
            sens_df = bo.parameter_sensitivity(X_res, Y_res, st.session_state.params, obj_name=obj_col)
            col_key = f"Correlation with {obj_col}"
            st.bar_chart(sens_df.set_index("Parameter")[col_key], use_container_width=True)
        except Exception as e:
            st.warning(f"Could not compute sensitivity: {e}")

    # ── All experiments ──────────────────────────────────────────────────────
    st.subheader("All experiments")
    sort_col = objectives[0]["name"]
    sort_asc = objectives[0]["direction"] == "minimize"
    st.dataframe(
        df_clean.sort_values(sort_col, ascending=sort_asc),
        use_container_width=True,
    )

    # ── Export ───────────────────────────────────────────────────────────────
    st.divider()
    csv_bytes = df_clean.drop(columns=["Trial"]).to_csv(index=False).encode()
    st.download_button("⬇️ Export results as CSV", csv_bytes, "bo_results.csv", "text/csv")
