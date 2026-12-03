import pandas as pd
import numpy as np
import wandb
import torch
import matplotlib.pyplot as plt
from scipy.stats import sem
import setting
import copy
from matplotlib.ticker import FormatStrFormatter



def build_final_hierarchy_actions(df):

    df = df.copy()

    # ------------------------------------------
    # Root activations
    # ------------------------------------------

    root_map = np.array([
        [0,0,0],
        [0,0,1],
        [0,1,0],
        [0,1,1],
        [1,0,0],
        [1,0,1],
        [1,1,0],
        [1,1,1]
    ])

    root = root_map[df["root_action_ai"].to_numpy()]

    cardio_active = root[:,0]
    neuro_active  = root[:,1]
    renal_active  = root[:,2]

    # ------------------------------------------
    # Cardio activations
    # ------------------------------------------

    cardio_map = np.array([
        [1,0],   # IV only
        [0,1],   # Vaso only
        [1,1]    # Both
    ])

    cardio = cardio_map[df["cardio_action_ai"].to_numpy()]

    iv_active   = cardio[:,0]
    vaso_active = cardio[:,1]

    # ------------------------------------------
    # Neuro activations
    # ------------------------------------------

    neuro_map = np.array([
        [1,0],   # S1 only
        [0,1],   # S2 only
        [1,1]
    ])

    neuro = neuro_map[df["neuro_action_ai"].to_numpy()]

    s1_active = neuro[:,0]
    s2_active = neuro[:,1]

    # ------------------------------------------
    # Final cardio outputs
    # ------------------------------------------

    df["hmarl_iv"] = (
        cardio_active *
        iv_active *
        (df["iv_action_ai"].to_numpy() + 1)
    )

    df["hmarl_vaso"] = (
        cardio_active *
        vaso_active *
        (df["vaso_action_ai"].to_numpy() + 1)
    )

    # ------------------------------------------
    # Final neuro outputs
    # ------------------------------------------

    df["hmarl_s1"] = (
        neuro_active *
        s1_active *
        (df["s1_action_ai"].to_numpy() + 1)
    )

    df["hmarl_s2"] = (
        neuro_active *
        s2_active *
        (df["s2_action_ai"].to_numpy() + 1)
    )

    # ------------------------------------------
    # Renal outputs
    # ------------------------------------------

    renal_action = df["renal_action_ai"].to_numpy()

    ai_diuretics = np.zeros(len(df), dtype=np.int8)
    ai_dialysis  = np.zeros(len(df), dtype=np.int8)

    active = renal_active == 1

    diuretic_mask = active & (renal_action <= 3)
    dialysis_mask = active & (renal_action == 4)

    ai_diuretics[diuretic_mask] = renal_action[diuretic_mask] + 1
    ai_dialysis[dialysis_mask] = 1

    df["hmarl_diuretics"] = ai_diuretics
    df["hmarl_dialysis"] = ai_dialysis

    return df



import numpy as np
import pandas as pd


def add_baseline_policy(
    df,
    baseline_type="uniform_random",
    seed=42,
    stay_col="stay_id",
    prefix=None,
    clinician_cols=None,
    hmarl_cols=None,
    stratify_col="ori_sofa_24hours",
    n_strata=5,
    permute_by_stay=True,
):
    """
    Add baseline policy columns for multi-organ treatment evaluation.

    Supported baseline_type:
        "uniform_random"
        "frequency_matched"
        "hmarl_permuted"
        "hmarl_stratified_permuted"

    Output columns:
        {prefix}_iv
        {prefix}_vaso
        {prefix}_s1
        {prefix}_s2
        {prefix}_diuretics
        {prefix}_dialysis
    """

    rng = np.random.default_rng(seed)
    df = df.copy()

    if clinician_cols is None:
        clinician_cols = {
            "iv": "iv_quantile",
            "vaso": "vaso_quantile",
            "s1": "s1_quantile",
            "s2": "s2_quantile",
            "diuretics": "diuretics_quantile",
            "dialysis": "dialysis",
        }

    if hmarl_cols is None:
        hmarl_cols = {
            "iv": "hmarl_iv",
            "vaso": "hmarl_vaso",
            "s1": "hmarl_s1",
            "s2": "hmarl_s2",
            "diuretics": "hmarl_diuretics",
            "dialysis": "hmarl_dialysis",
        }

    default_prefix = {
        "uniform_random": "random",
        "frequency_matched": "random_freq",
        "hmarl_permuted": "hmarl_perm",
        "hmarl_stratified_permuted": "hmarl_strat_perm",
    }

    if prefix is None:
        prefix = default_prefix.get(baseline_type)

    if prefix is None:
        raise ValueError(f"Unknown baseline_type: {baseline_type}")

    treatments = ["iv", "vaso", "s1", "s2", "diuretics", "dialysis"]
    output_cols = {t: f"{prefix}_{t}" for t in treatments}

    # ------------------------------------------------------------
    # 1. Uniform random baseline
    # ------------------------------------------------------------
    if baseline_type == "uniform_random":

        for t in ["iv", "vaso", "s1", "s2", "diuretics"]:
            df[output_cols[t]] = rng.integers(0, 5, len(df))

        df[output_cols["dialysis"]] = rng.integers(0, 2, len(df))

        return df

    # ------------------------------------------------------------
    # 2. Frequency-matched random baseline
    # ------------------------------------------------------------
    if baseline_type == "frequency_matched":

        for t in treatments:
            source_col = clinician_cols[t]

            if source_col not in df.columns:
                raise ValueError(f"Missing clinician column: {source_col}")

            values = df[source_col].dropna().astype(int)

            probs = values.value_counts(normalize=True).sort_index()

            df[output_cols[t]] = rng.choice(
                probs.index.to_numpy(),
                size=len(df),
                p=probs.to_numpy(),
            )

        return df

    # ------------------------------------------------------------
    # Helper: simple row-wise permutation
    # ------------------------------------------------------------
    def _rowwise_permute(target_mask=None):
        if target_mask is None:
            target_mask = np.ones(len(df), dtype=bool)

        idx = np.where(target_mask)[0]

        if len(idx) == 0:
            return

        perm_idx = rng.permutation(idx)

        for t in treatments:
            src_col = hmarl_cols[t]
            out_col = output_cols[t]

            if src_col not in df.columns:
                raise ValueError(f"Missing HMARL column: {src_col}")

            df.loc[idx, out_col] = df.loc[perm_idx, src_col].to_numpy()

    # ------------------------------------------------------------
    # Helper: stay-wise permutation
    # ------------------------------------------------------------
    def _staywise_permute(target_stays=None):
        if stay_col not in df.columns:
            raise ValueError(f"Missing stay column: {stay_col}")

        if target_stays is None:
            target_stays = df[stay_col].drop_duplicates().to_numpy()
        else:
            target_stays = np.asarray(target_stays)

        if len(target_stays) == 0:
            return

        permuted_stays = rng.permutation(target_stays)
        stay_map = dict(zip(target_stays, permuted_stays))

        target_mask = df[stay_col].isin(target_stays)

        source_stay = df.loc[target_mask, stay_col].map(stay_map)

        target_info = df.loc[target_mask, [stay_col]].copy()
        target_info["_source_stay"] = source_stay.to_numpy()
        target_info["_t"] = df.loc[target_mask].groupby(stay_col).cumcount().to_numpy()
        target_info["_row_id"] = df.index[target_mask].to_numpy()

        donor = df[[stay_col] + [hmarl_cols[t] for t in treatments]].copy()
        donor["_t"] = donor.groupby(stay_col).cumcount()
        donor = donor.rename(columns={stay_col: "_source_stay"})

        rename_dict = {
            hmarl_cols[t]: output_cols[t]
            for t in treatments
        }
        donor = donor.rename(columns=rename_dict)

        merged = target_info.merge(
            donor[["_source_stay", "_t"] + [output_cols[t] for t in treatments]],
            on=["_source_stay", "_t"],
            how="left",
        )

        # Assign matched rows
        for t in treatments:
            out_col = output_cols[t]
            df.loc[merged["_row_id"], out_col] = merged[out_col].to_numpy()

        # Fallback for unmatched rows due to unequal trajectory lengths
        missing_mask = df.loc[target_mask, [output_cols[t] for t in treatments]].isna().any(axis=1)

        if missing_mask.any():
            fallback_idx = df.index[target_mask][missing_mask.to_numpy()]
            source_pool_idx = df.index[df[stay_col].isin(target_stays)].to_numpy()
            perm_idx = rng.choice(source_pool_idx, size=len(fallback_idx), replace=True)

            for t in treatments:
                df.loc[fallback_idx, output_cols[t]] = df.loc[perm_idx, hmarl_cols[t]].to_numpy()

    # ------------------------------------------------------------
    # 3. HMARL permuted baseline
    # ------------------------------------------------------------
    if baseline_type == "hmarl_permuted":

        for t in treatments:
            df[output_cols[t]] = np.nan

        if permute_by_stay:
            _staywise_permute()
        else:
            _rowwise_permute()

        for t in treatments:
            df[output_cols[t]] = df[output_cols[t]].astype(int)

        return df

    # ------------------------------------------------------------
    # 4. HMARL stratified permutation baseline
    # ------------------------------------------------------------
    if baseline_type == "hmarl_stratified_permuted":

        if stratify_col not in df.columns:
            raise ValueError(f"Missing stratification column: {stratify_col}")

        if stay_col not in df.columns:
            raise ValueError(f"Missing stay column: {stay_col}")

        for t in treatments:
            df[output_cols[t]] = np.nan

        # Build one severity value per stay
        stay_severity = (
            df.groupby(stay_col)[stratify_col]
            .first()
            .reset_index()
            .dropna()
        )

        # Prefer qcut, but fall back to cut if duplicate bin edges are problematic
        try:
            stay_severity["_stratum"] = pd.qcut(
                stay_severity[stratify_col],
                q=n_strata,
                labels=False,
                duplicates="drop",
            )
        except ValueError:
            stay_severity["_stratum"] = pd.cut(
                stay_severity[stratify_col],
                bins=n_strata,
                labels=False,
            )

        for stratum, sub in stay_severity.groupby("_stratum"):
            stays_in_stratum = sub[stay_col].to_numpy()

            if len(stays_in_stratum) <= 1:
                # If only one stay in a stratum, keep its own HMARL policy
                mask = df[stay_col].isin(stays_in_stratum)
                for t in treatments:
                    df.loc[mask, output_cols[t]] = df.loc[mask, hmarl_cols[t]]
                continue

            if permute_by_stay:
                _staywise_permute(target_stays=stays_in_stratum)
            else:
                mask = df[stay_col].isin(stays_in_stratum).to_numpy()
                _rowwise_permute(target_mask=mask)

        # Fallback for rows with missing stratum due to missing severity
        missing_rows = df[[output_cols[t] for t in treatments]].isna().any(axis=1)

        if missing_rows.any():
            if permute_by_stay:
                missing_stays = df.loc[missing_rows, stay_col].drop_duplicates().to_numpy()
                if len(missing_stays) > 1:
                    _staywise_permute(target_stays=missing_stays)
                else:
                    for t in treatments:
                        df.loc[missing_rows, output_cols[t]] = df.loc[missing_rows, hmarl_cols[t]]
            else:
                _rowwise_permute(target_mask=missing_rows.to_numpy())

        for t in treatments:
            df[output_cols[t]] = df[output_cols[t]].astype(int)

        return df

    raise ValueError(
        "baseline_type must be one of: "
        "'uniform_random', 'frequency_matched', "
        "'hmarl_permuted', 'hmarl_stratified_permuted'"
    )



import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


def run_multi_policy_regression_table(
    df,
    policy_names,
    outcome_col,
    stay_col="stay_id",
    covariates=None,
    outcome_aggregation_type="first",
    zscore_distances=False,
    show_distance_results_only=True,
    distance_mode="joint",   # "joint" or "separate"
    level="stay",            # "stay" or "timestep"
):
    df = df.copy()

    if covariates is None:
        covariates = [
            "ori_age",
            "ori_sofa_24hours",
            "MechVent",
            "ori_gcs",
            "ori_shock_index",
            "ori_lactate",
            "ori_elixhauser",
            "ori_creatinine",
        ]

    clinician_cols = {
        "iv": "iv_quantile",
        "vaso": "vaso_quantile",
        "s1": "s1_quantile",
        "s2": "s2_quantile",
        "diuretics": "diuretics_quantile",
        "dialysis": "dialysis",
    }

    treatment_names = list(clinician_cols.keys())

    pretty_names = {
        "distance_iv": "IV Distance From Policy",
        "distance_vaso": "Vasopressor Distance From Policy",
        "distance_s1": "S1 Distance From Policy",
        "distance_s2": "S2 Distance From Policy",
        "distance_diuretics": "Diuretics Distance From Policy",
        "distance_dialysis": "Dialysis Distance From Policy",
        "distance_joint": "Joint Policy Distance",
    }

    results = {}
    models = {}
    datasets = {}
    distance_summary = []
    concordance_summary = []

    for policy_name in policy_names:

        df_temp = df.copy()

        treatment_pairs = []
        for treatment in treatment_names:
            clin_col = clinician_cols[treatment]
            policy_col = f"{policy_name}_{treatment}"
            dist_col = f"distance_{treatment}"
            concord_col = f"concord_{treatment}"

            if policy_col not in df_temp.columns:
                raise ValueError(f"Missing policy column: {policy_col}")

            if clin_col not in df_temp.columns:
                raise ValueError(f"Missing clinician column: {clin_col}")

            treatment_pairs.append((treatment, clin_col, policy_col, dist_col, concord_col))

        distance_cols = [x[3] for x in treatment_pairs]
        concord_cols = [x[4] for x in treatment_pairs]

        # --------------------------------------------
        # Distance and concordance calculation
        # --------------------------------------------
        for treatment, clin_col, policy_col, dist_col, concord_col in treatment_pairs:
            df_temp[clin_col] = pd.to_numeric(df_temp[clin_col], errors="coerce")
            df_temp[policy_col] = pd.to_numeric(df_temp[policy_col], errors="coerce")

            valid = df_temp[clin_col].notna() & df_temp[policy_col].notna()

            df_temp[dist_col] = np.nan
            df_temp.loc[valid, dist_col] = np.abs(
                df_temp.loc[valid, policy_col] - df_temp.loc[valid, clin_col]
            )

            df_temp[concord_col] = np.nan
            df_temp.loc[valid, concord_col] = (
                df_temp.loc[valid, policy_col] == df_temp.loc[valid, clin_col]
            ).astype(float)

        df_temp["distance_joint"] = np.sqrt(
            np.nansum(
                np.column_stack([
                    df_temp[col].to_numpy(dtype=float) ** 2
                    for col in distance_cols
                ]),
                axis=1,
            )
        )

        # If all component distances are missing for a row, set joint to NaN
        all_dist_missing = df_temp[distance_cols].isna().all(axis=1)
        df_temp.loc[all_dist_missing, "distance_joint"] = np.nan

        df_temp["concord_all_treatments"] = df_temp[concord_cols].mean(axis=1)

        # exact match across all treatment dimensions
        df_temp["concord_exact_all"] = (
            df_temp[concord_cols].sum(axis=1) == len(concord_cols)
        ).astype(float)

        df_temp.loc[df_temp[concord_cols].isna().any(axis=1), "concord_exact_all"] = np.nan

        # --------------------------------------------
        # Stay-level aggregation
        # --------------------------------------------
        if level == "stay":

            agg_dict = {
                "distance_joint": "mean",
                "concord_all_treatments": "mean",
                "concord_exact_all": "mean",
                outcome_col: outcome_aggregation_type,
            }

            for col in distance_cols:
                agg_dict[col] = "mean"

            for col in concord_cols:
                agg_dict[col] = "mean"

            for cov in covariates:
                if cov in df_temp.columns:
                    agg_dict[cov] = "first"

            df_model = (
                df_temp
                .groupby(stay_col)
                .agg(agg_dict)
                .reset_index()
            )

        elif level == "timestep":
            df_model = df_temp.copy()

        else:
            raise ValueError("level must be either 'stay' or 'timestep'.")

        # --------------------------------------------
        # Select model distance columns
        # --------------------------------------------
        if distance_mode == "joint":
            model_distance_cols = ["distance_joint"]
        elif distance_mode == "separate":
            model_distance_cols = distance_cols
        else:
            raise ValueError("distance_mode must be either 'joint' or 'separate'.")

        required_cols = model_distance_cols + covariates + [outcome_col]
        required_cols = [c for c in required_cols if c in df_model.columns]

        df_model = df_model.dropna(subset=required_cols)

        # --------------------------------------------
        # Distance summary, always stay-level
        # --------------------------------------------
        stay_distance_summary = (
            df_temp
            .groupby(stay_col)[distance_cols + ["distance_joint"]]
            .mean()
        )

        distance_row = {
            "policy": policy_name,
            "n": len(stay_distance_summary),
        }

        for col in distance_cols + ["distance_joint"]:
            distance_row[f"mean_{col}"] = stay_distance_summary[col].mean()
            distance_row[f"sd_{col}"] = stay_distance_summary[col].std()

        distance_summary.append(distance_row)

        # --------------------------------------------
        # Concordance summary, always stay-level
        # --------------------------------------------
        stay_concordance_summary = (
            df_temp
            .groupby(stay_col)[concord_cols + ["concord_all_treatments", "concord_exact_all"]]
            .mean()
        )

        concordance_row = {
            "policy": policy_name,
            "n": len(stay_concordance_summary),
        }

        for col in concord_cols + ["concord_all_treatments", "concord_exact_all"]:
            concordance_row[f"mean_{col}"] = stay_concordance_summary[col].mean()
            concordance_row[f"sd_{col}"] = stay_concordance_summary[col].std()

        concordance_summary.append(concordance_row)

        # --------------------------------------------
        # Optional z-scoring
        # --------------------------------------------
        if zscore_distances:
            for col in model_distance_cols:
                df_model[col + "_raw"] = df_model[col]

                mean_val = df_model[col].mean()
                sd_val = df_model[col].std()

                if sd_val == 0 or np.isnan(sd_val):
                    df_model[col] = 0.0
                else:
                    df_model[col] = (df_model[col] - mean_val) / sd_val

        # --------------------------------------------
        # Outcome transformation
        # --------------------------------------------
        outcome_var = outcome_col

        if "los" in outcome_col.lower():
            df_model["_log_outcome"] = np.log1p(df_model[outcome_col])
            outcome_var = "_log_outcome"

        # --------------------------------------------
        # Regression formula
        # --------------------------------------------
        covariates_existing = [c for c in covariates if c in df_model.columns]

        formula_terms = model_distance_cols + covariates_existing

        if len(formula_terms) == 0:
            raise ValueError("No valid predictors found for regression formula.")

        formula = (
            outcome_var
            + " ~ "
            + " + ".join(formula_terms)
        )

        # --------------------------------------------
        # Fit model
        # --------------------------------------------
        is_binary = df_model[outcome_col].nunique() == 2

        if is_binary:
            if level == "timestep":
                model = smf.logit(
                    formula,
                    data=df_model,
                ).fit(
                    disp=False,
                    cov_type="cluster",
                    cov_kwds={"groups": df_model[stay_col]},
                )
            else:
                model = smf.logit(
                    formula,
                    data=df_model,
                ).fit(
                    disp=False,
                    cov_type="HC3",
                )
        else:
            if level == "timestep":
                model = smf.ols(
                    formula,
                    data=df_model,
                ).fit(
                    cov_type="cluster",
                    cov_kwds={"groups": df_model[stay_col]},
                )
            else:
                model = smf.ols(
                    formula,
                    data=df_model,
                ).fit(
                    cov_type="HC3",
                )

        models[policy_name] = model
        datasets[policy_name] = df_model

        # --------------------------------------------
        # Extract regression results
        # --------------------------------------------
        summary_df = pd.DataFrame({
            "coef": model.params,
            "pval": model.pvalues,
        })

        ci = model.conf_int()
        ci.columns = ["ci_lower", "ci_upper"]
        summary_df = summary_df.join(ci)

        summary_df = summary_df.rename(index=pretty_names)

        results[policy_name] = summary_df

    # --------------------------------------------------
    # Combine regression tables
    # --------------------------------------------------
    final_table = pd.DataFrame()
    variables = results[policy_names[0]].index

    for var in variables:

        final_table.loc[var, "Variable"] = var

        for policy in policy_names:

            coef = results[policy].loc[var, "coef"]
            pval = results[policy].loc[var, "pval"]
            ci_lower = results[policy].loc[var, "ci_lower"]
            ci_upper = results[policy].loc[var, "ci_upper"]

            coef = round(float(coef), 2)
            ci_lower = round(float(ci_lower), 2)
            ci_upper = round(float(ci_upper), 2)

            stars = ""
            if pval < 0.001:
                stars = "***"
            elif pval < 0.01:
                stars = "**"
            elif pval < 0.05:
                stars = "*"

            beta_str = f"{coef} ({ci_lower}, {ci_upper}){stars}"

            final_table.loc[var, f"{policy} β (95% CI)"] = beta_str

    final_table.reset_index(drop=True, inplace=True)

    if show_distance_results_only:
        distance_vars = [
            "IV Distance From Policy",
            "Vasopressor Distance From Policy",
            "S1 Distance From Policy",
            "S2 Distance From Policy",
            "Diuretics Distance From Policy",
            "Dialysis Distance From Policy",
            "Joint Policy Distance",
        ]

        final_table = (
            final_table[
                final_table["Variable"].isin(distance_vars)
            ]
            .reset_index(drop=True)
        )

    distance_summary_df = pd.DataFrame(distance_summary)
    concordance_summary_df = pd.DataFrame(concordance_summary)
    
    
    final_table = final_table.round(3)
    concordance_summary_df = concordance_summary_df.round(3)
    distance_summary_df = distance_summary_df.round(3)

    return final_table, distance_summary_df, concordance_summary_df, models, datasets