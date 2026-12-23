"""Evaluation and comparison pipeline for XAI methods (CSV tables and PNG/PDF charts)."""

import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from ..methods import METHOD_COLORS, CONTINUOUS_METHODS, METHOD_ORDER
from .metrics import (
    bootstrap_ci,
    holm_correction,
    mann_whitney_cliff,
    paired_wilcoxon,
    save_figure,
    save_table,
    wilson_ci,
)


def generate_full_analysis(data: dict, output_dir: Path) -> None:
    """Generate all evaluation tables and comparison charts."""
    table_dir = output_dir / "tables"
    chart_dir = output_dir / "charts"

    inst_df = data["instances"]
    inst_an = inst_df[inst_df["Analyzed"]].copy()
    analyzed_ids = sorted(inst_an["Sample_Index"].tolist())
    analyzed_set = set(analyzed_ids)

    # ==========================================================================
    # 1. EXPERIMENTAL SAMPLE AND PREDICTIVE PERFORMANCE
    # ==========================================================================
    tab_sample = pd.DataFrame([
        {"Characteristic": "Initial instances", "Value": len(inst_df)},
        {"Characteristic": "Excluded instances (GT area > 50%)", "Value": int((~inst_df["Analyzed"]).sum())},
        {"Characteristic": "Analyzed instances", "Value": len(inst_an)},
        {"Characteristic": "5-option questions", "Value": int((inst_an["N_options"] == 5).sum())},
        {"Characteristic": "2-option questions", "Value": int((inst_an["N_options"] == 2).sum())},
        {"Characteristic": "Mean GT area analyzed (%)", "Value": round(inst_an["GT_area"].mean() * 100.0, 2)},
    ])
    save_table(tab_sample, table_dir, "01_experimental_sample")

    acc_rows = []
    for group_name, df_g in [
        ("Full dataset", inst_df),
        ("Analyzed sample", inst_an),
        ("5-option questions", inst_an[inst_an["N_options"] == 5]),
        ("2-option questions", inst_an[inst_an["N_options"] == 2]),
    ]:
        k = int(df_g["Correct"].sum())
        n = len(df_g)
        lo, hi = wilson_ci(k, n)
        acc_rows.append({
            "Sample": group_name, "N": n, "Correct_answers": k,
            "Accuracy_pct": 100.0 * k / n if n else np.nan,
            "CI95_Wilson_low_pct": 100.0 * lo, "CI95_Wilson_high_pct": 100.0 * hi,
            "Chance_baseline_pct": 100.0 * (1.0 / df_g["N_options"]).mean() if n else np.nan,
        })
    save_table(pd.DataFrame(acc_rows), table_dir, "02_medgemma_accuracy", nd=2)

    # ==========================================================================
    # 2. VISUAL CONSISTENCY WITH GROUND TRUTH: NATIVE AND TOP-10%
    # ==========================================================================
    vis_df = data["visual"]
    vis_an = vis_df[vis_df["Sample_Index"].isin(analyzed_set)].merge(
        inst_an[["Sample_Index", "Correct"]], on="Sample_Index"
    )

    gt_rows = []
    for m in METHOD_ORDER:
        g = vis_an[vis_an["Method"] == m]
        ne = g[~g["empty"]]
        lo, hi = bootstrap_ci(g["iou"])
        gt_rows.append({
            "Method": m,
            "N": len(g),
            "N_non_empty": len(ne),
            "Coverage_pct": g["coverage"].mean() * 100.0,
            "Precision_pct": ne["precision"].mean() * 100.0 if len(ne) else np.nan,
            "Recall_pct": g["recall"].mean() * 100.0,
            "IoU": g["iou"].mean(),
            "IoU_CI95_low": lo,
            "IoU_CI95_high": hi,
            "IoU_random": g["iou_random"].mean(),
        })
    save_table(pd.DataFrame(gt_rows), table_dir, "03_gt_consistency_native")

    # Area-normalized comparison (top-10% pixels)
    topq_df = data["topq"]
    topq_an = topq_df[topq_df["Sample_Index"].isin(analyzed_set) & ~topq_df["excessive_ties"]].merge(
        inst_an[["Sample_Index", "Correct"]], on="Sample_Index"
    )

    q10_rows = []
    for m in CONTINUOUS_METHODS:
        g = topq_an[topq_an["Method"] == m]
        q10_rows.append({
            "Method": m, "N_valid": len(g),
            "IoU_top10": g["iou"].mean(), "IoU_median": g["iou"].median(),
            "IoU_random": g["iou_random"].mean(), "IoU_excess": g["iou_excess"].mean(),
        })
    df_q10 = pd.DataFrame(q10_rows).sort_values("IoU_top10", ascending=False)
    save_table(df_q10, table_dir, "04_iou_top10")

    # Paired Wilcoxon tests (15 pairs across the 6 continuous methods) + Holm
    piv_q10 = topq_an.pivot(index="Sample_Index", columns="Method", values="iou")
    w_pairs = []
    for a, b in itertools.combinations(CONTINUOUS_METHODS, 2):
        if a in piv_q10 and b in piv_q10:
            res = paired_wilcoxon(piv_q10[a], piv_q10[b])
            w_pairs.append({"Method_A": a, "Method_B": b, **res})
    df_w = pd.DataFrame(w_pairs)
    if len(df_w):
        df_w["p_Holm"] = holm_correction(df_w["p_value"].fillna(1.0))
    save_table(df_w, table_dir, "04b_wilcoxon_top10", nd=4)

    # Chart: topq10_iou_boxplot
    fig, ax = plt.subplots(figsize=(9, 4.6))
    avail_m = [m for m in CONTINUOUS_METHODS if m in piv_q10]
    bp = ax.boxplot(
        [piv_q10[m].dropna().values for m in avail_m],
        tick_labels=[f"{m}\n(n={int(piv_q10[m].notna().sum())})" for m in avail_m],
        showfliers=False, patch_artist=True,
    )
    for box, m in zip(bp["boxes"], avail_m):
        box.set_facecolor(METHOD_COLORS[m])
        box.set_alpha(0.45)
    ch_ref = topq_an.groupby("Method")["iou_random"].mean().mean()
    ax.axhline(ch_ref, color="k", ls="--", label=f"Expected random IoU (~{ch_ref:.3f})")
    ax.set_ylabel("IoU with Ground Truth")
    ax.set_title("IoU with Ground Truth at Equal Selected Area (top-10% pixels)")
    ax.legend()
    fig.tight_layout()
    save_figure(fig, chart_dir, "topq10_iou_boxplot")

    # ==========================================================================
    # 3. ANALYSIS BY ANSWER CORRECTNESS
    # ==========================================================================
    gr_rows = []
    for flag, label in [(True, "Correct answer"), (False, "Incorrect answer")]:
        g = inst_an[inst_an["Correct"] == flag]
        gr_rows.append({
            "Outcome": label, "N": len(g), "Share_pct": 100.0 * len(g) / len(inst_an),
            "Mean_GT_area_pct": g["GT_area"].mean() * 100.0,
            "Mean_p_pred": g["p_pred"].mean(), "Median_p_pred": g["p_pred"].median(),
        })
    save_table(pd.DataFrame(gr_rows), table_dir, "05_correctness_groups")

    # Non-empty mask availability (Fisher + Holm)
    cov_rows = []
    for m in METHOD_ORDER:
        g = vis_an[vis_an["Method"] == m]
        gc, ge = g[g["Correct"]], g[~g["Correct"]]
        kc, nc = int((~gc["empty"]).sum()), len(gc)
        ke, ne = int((~ge["empty"]).sum()), len(ge)
        _, p_f = stats.fisher_exact([[kc, nc - kc], [ke, ne - ke]])
        cov_rows.append({
            "Method": m, "Non_empty_correct": kc, "Rate_correct_pct": 100.0 * kc / nc,
            "Non_empty_incorrect": ke, "Rate_incorrect_pct": 100.0 * ke / ne, "p_Fisher": p_f,
        })
    df_cov = pd.DataFrame(cov_rows)
    df_cov["p_Holm"] = holm_correction(df_cov["p_Fisher"])
    save_table(df_cov, table_dir, "05b_correctness_availability")

    # Mann-Whitney + Cliff's delta + Holm across 32 comparisons (8 methods x 4 metrics)
    mw_rows = []
    for m in METHOD_ORDER:
        for met in ["iou", "precision", "recall", "coverage"]:
            g = vis_an[vis_an["Method"] == m]
            if met == "precision":
                g = g[~g["empty"]]
            res = mann_whitney_cliff(g[g["Correct"]][met], g[~g["Correct"]][met])
            mw_rows.append({"Method": m, "Metric": met, **res})
    df_mw = pd.DataFrame(mw_rows)
    df_mw["p_Holm"] = holm_correction(df_mw["p_value"].fillna(1.0))
    save_table(df_mw, table_dir, "06_correctness_spatial_metrics")

    # Top-10% comparison by correctness
    q10_c_rows = []
    for m in CONTINUOUS_METHODS:
        g = topq_an[topq_an["Method"] == m]
        res = mann_whitney_cliff(g[g["Correct"]]["iou"], g[~g["Correct"]]["iou"])
        q10_c_rows.append({"Method": m, **res})
    df_q10_c = pd.DataFrame(q10_c_rows)
    df_q10_c["p_Holm"] = holm_correction(df_q10_c["p_value"].fillna(1.0))
    save_table(df_q10_c, table_dir, "06b_correctness_iou_top10")

    # Chart: correctness_visual_gt_comparison
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))
    pos = np.arange(len(METHOD_ORDER))
    outcome_colors = {True: "#2ca02c", False: "#d62728"}
    outcome_labels = {
        True: f"Correct answer (n={int(inst_an['Correct'].sum())})",
        False: f"Incorrect answer (n={int((~inst_an['Correct']).sum())})",
    }
    for ax, (col, ttl, non_empty_only) in zip(
        axes.ravel(),
        [
            ("iou", "IoU with GT", False),
            ("precision", "Precision (non-empty masks only)", True),
            ("recall", "Recall of GT", False),
            ("coverage", "Coverage (selected image fraction)", False),
        ],
    ):
        for k, flag in enumerate([True, False]):
            sub = vis_an[vis_an["Correct"] == flag]
            if non_empty_only:
                sub = sub[~sub["empty"]]
            vals = [sub[sub["Method"] == m][col].dropna().values for m in METHOD_ORDER]
            bp = ax.boxplot(vals, positions=pos + (k - 0.5) * 0.36, widths=0.32, patch_artist=True, showfliers=False)
            for b in bp["boxes"]:
                b.set_facecolor(outcome_colors[flag])
                b.set_alpha(0.5)
            for j, d_ in enumerate(vals):
                if len(d_):
                    ax.scatter(pos[j] + (k - 0.5) * 0.36, np.mean(d_), marker="D", color="k", s=16, zorder=4)
            ax.plot([], [], color=outcome_colors[flag], lw=6, alpha=0.5, label=outcome_labels[flag])
        ax.set_xticks(pos)
        ax.set_xticklabels(METHOD_ORDER, rotation=35, ha="right", fontsize=8)
        ax.set_ylabel("fraction [0-1]")
        ax.set_title(ttl)
    axes[0, 0].plot([], [], "kD", markersize=4, label="mean")
    axes[0, 0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Visual Consistency with Ground Truth by Answer Correctness", y=0.99)
    fig.tight_layout()
    save_figure(fig, chart_dir, "correctness_visual_gt_comparison")

    # ==========================================================================
    # 4. SPATIAL OVERLAP ACROSS METHODS
    # ==========================================================================
    def compute_overlap_matrices(masks_dict, methods_list, filter_ties=False):
        mat_iou = pd.DataFrame(np.nan, index=methods_list, columns=methods_list)
        mat_exc = pd.DataFrame(np.nan, index=methods_list, columns=methods_list)
        mat_n = pd.DataFrame(0, index=methods_list, columns=methods_list)
        for a, b in itertools.combinations(methods_list, 2):
            ious, excs = [], []
            for idx in analyzed_ids:
                if idx not in masks_dict[a] or idx not in masks_dict[b]:
                    continue
                if filter_ties and ((a, idx) in data["topq_ties"] or (b, idx) in data["topq_ties"]):
                    continue
                x, y = masks_dict[a][idx], masks_dict[b][idx]
                sa, sb = int(x.sum()), int(y.sum())
                if sa == 0 or sb == 0:
                    continue
                inter = int((x & y).sum())
                uni = sa + sb - inter
                iou_v = inter / uni
                ei = sa * sb / x.size
                rand_iou = ei / (sa + sb - ei)
                ious.append(iou_v)
                excs.append(iou_v - rand_iou)
            if ious:
                mat_iou.loc[a, b] = mat_iou.loc[b, a] = float(np.mean(ious))
                mat_exc.loc[a, b] = mat_exc.loc[b, a] = float(np.mean(excs))
                mat_n.loc[a, b] = mat_n.loc[b, a] = len(ious)
        for m in methods_list:
            mat_iou.loc[m, m] = 1.0
        return mat_iou, mat_exc, mat_n

    m_nat_iou, m_nat_exc, m_nat_n = compute_overlap_matrices(data["native_masks"], METHOD_ORDER, False)
    m_q10_iou, m_q10_exc, m_q10_n = compute_overlap_matrices(data["topq_masks"], CONTINUOUS_METHODS, True)
    save_table(m_q10_iou.reset_index().rename(columns={"index": "Method"}), table_dir, "07_overlap_top10_iou")

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    for r_idx, (m_iou, m_exc, m_n, cfg_lbl) in enumerate([
        (m_nat_iou, m_nat_exc, m_nat_n, "native masks"),
        (m_q10_iou, m_q10_exc, m_q10_n, "top-10% pixels (normalized area)"),
    ]):
        for c_idx, (mat, ttl, is_iou) in enumerate([
            (m_iou, "Mean IoU", True),
            (m_exc, "Mean IoU minus expected random IoU", False),
        ]):
            ax = axes[r_idx, c_idx]
            off_diag = mat.values[~np.eye(len(mat), dtype=bool)]
            vmax = float(np.nanmax(np.abs(off_diag))) if np.any(np.isfinite(off_diag)) else 1.0
            im = ax.imshow(
                mat.values,
                cmap="viridis" if is_iou else "RdBu_r",
                vmin=0.0 if is_iou else -vmax,
                vmax=vmax,
                aspect="equal",
            )
            ax.set_xticks(range(len(mat)))
            ax.set_xticklabels(mat.columns, rotation=45, ha="right")
            ax.set_yticks(range(len(mat)))
            ax.set_yticklabels(mat.index)
            for i_ in range(len(mat)):
                for j_ in range(len(mat)):
                    if i_ != j_ and not np.isnan(mat.values[i_, j_]):
                        ax.text(
                            j_, i_, f"{mat.values[i_, j_]:.3f}\n(n={int(m_n.values[i_, j_])})",
                            ha="center", va="center", fontsize=6.5, color="w" if is_iou else "k",
                        )
            ax.set_title(f"{ttl} — {cfg_lbl}")
            ax.grid(False)
            plt.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("Spatial Overlap Between XAI Method Explanations", y=0.98)
    fig.tight_layout()
    save_figure(fig, chart_dir, "method_overlap_heatmaps")

    # ==========================================================================
    # 5. TEXTUAL ATTRIBUTION AGREEMENT
    # ==========================================================================
    txt_df = data["text"]
    txt_an = txt_df[txt_df["Sample_Index"].isin(analyzed_set)].groupby(
        ["Stream", "Sample_Index", "Token"], as_index=False
    )["Score"].mean()

    streams = ["SHAP", "MultiSHAP", "MM-SHAP", "DIME UC", "DIME MI", "MMCE"]
    streams = [s for s in streams if s in txt_an["Stream"].unique()]
    rho_rows = []
    mat_rho = pd.DataFrame(np.nan, index=streams, columns=streams)
    mat_rho_n = pd.DataFrame(0, index=streams, columns=streams)

    for a, b in itertools.combinations(streams, 2):
        ga = txt_an[txt_an["Stream"] == a].set_index(["Sample_Index", "Token"])["Score"]
        gb = txt_an[txt_an["Stream"] == b].set_index(["Sample_Index", "Token"])["Score"]
        joined = pd.concat([ga.rename("a"), gb.rename("b")], axis=1, join="inner").reset_index()
        rhos = []
        for _, g_inst in joined.groupby("Sample_Index"):
            if len(g_inst) >= 5 and g_inst["a"].nunique() > 1 and g_inst["b"].nunique() > 1:
                rhos.append(float(stats.spearmanr(g_inst["a"], g_inst["b"])[0]))
        if rhos:
            mat_rho.loc[a, b] = mat_rho.loc[b, a] = float(np.mean(rhos))
            mat_rho_n.loc[a, b] = mat_rho_n.loc[b, a] = len(rhos)
            rho_rows.append({"Pair": f"{a} -- {b}", "Mean_Spearman_rho": float(np.mean(rhos)), "N": len(rhos)})
    for s in streams:
        mat_rho.loc[s, s] = 1.0
    save_table(pd.DataFrame(rho_rows).sort_values("Mean_Spearman_rho", ascending=False), table_dir, "08_textual_agreement")

    fig, ax = plt.subplots(figsize=(8.0, 6.8))
    im = ax.imshow(mat_rho.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(streams)))
    ax.set_xticklabels(streams, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(streams)))
    ax.set_yticklabels(streams, fontsize=8)
    for i_ in range(len(streams)):
        for j_ in range(len(streams)):
            if i_ != j_ and not np.isnan(mat_rho.values[i_, j_]):
                ax.text(j_, i_, f"{mat_rho.values[i_, j_]:.2f}\n(n={int(mat_rho_n.values[i_, j_])})",
                        ha="center", va="center", fontsize=7.5)
    ax.grid(False)
    plt.colorbar(im, ax=ax, fraction=0.04, label="Mean per-instance Spearman rho")
    ax.set_title("Textual Attribution Ranking Agreement (>= 5 common tokens)")
    fig.tight_layout()
    save_figure(fig, chart_dir, "textual_ranking_agreement")

    # ==========================================================================
    # 6. MULTIMODAL ANALYSIS
    # ==========================================================================
    mm_df = data["multimodal"]
    mm_an = mm_df[mm_df["Sample_Index"].isin(analyzed_set)].merge(inst_an[["Sample_Index", "Correct"]], on="Sample_Index")
    sp_df = data["specific"]
    sp_an = sp_df[sp_df["Sample_Index"].isin(analyzed_set)].merge(inst_an[["Sample_Index", "Correct"]], on="Sample_Index")

    lime_df = mm_an[mm_an["Method"] == "LIME"]
    shap_df = mm_an[mm_an["Method"] == "SHAP"]
    mmshap_df = mm_an[mm_an["Method"] == "MM-SHAP"]
    mshap_df = mm_an[mm_an["Method"] == "MultiSHAP"]
    mmce_df = mm_an[mm_an["Method"] == "MMCE"]
    rise_df = sp_an[sp_an["Method"] == "RISE"]

    mm_rows = [
        {"Method": "MM-SHAP", "Indicator": "Mean visual share (%)", "Result": mmshap_df["perc_img"].mean()},
        {"Method": "MM-SHAP", "Indicator": "Mean textual share (%)", "Result": mmshap_df["perc_txt"].mean()},
        {"Method": "LIME", "Indicator": "Mean visual ablation effect", "Result": lime_df["vis_reliance"].abs().mean()},
        {"Method": "LIME", "Indicator": "Mean textual ablation effect", "Result": lime_df["txt_reliance"].abs().mean()},
        {"Method": "SHAP", "Indicator": "Mean visual ablation effect", "Result": shap_df["vis_reliance"].abs().mean()},
        {"Method": "SHAP", "Indicator": "Mean textual ablation effect", "Result": shap_df["txt_reliance"].abs().mean()},
        {"Method": "MMCE", "Indicator": "Visual perturbation flip rate (%)", "Result": mmce_df["flip_vis"].mean() * 100.0},
        {"Method": "MMCE", "Indicator": "Textual perturbation flip rate (%)", "Result": mmce_df["flip_txt"].mean() * 100.0},
        {"Method": "RISE", "Indicator": "Top-10% visual ablation flip rate (%)", "Result": rise_df["flip"].mean() * 100.0},
    ]
    save_table(pd.DataFrame(mm_rows), table_dir, "09_multimodal_summary")

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes[0, 0].boxplot([lime_df["vis_reliance"], lime_df["txt_reliance"], lime_df["synergy"]],
                       tick_labels=["visual", "textual", "synergy"], showfliers=True, flierprops=dict(markersize=3))
    axes[0, 0].axhline(0, color="k", lw=0.8)
    axes[0, 0].set_yscale("symlog", linthresh=1e-4)
    axes[0, 0].set_ylabel("probability delta (symlog)")
    axes[0, 0].set_title(f"LIME — ablation (n={len(lime_df)})")

    axes[0, 1].boxplot([shap_df["vis_reliance"], shap_df["txt_reliance"]],
                       tick_labels=["visual", "textual"], showfliers=True, flierprops=dict(markersize=3))
    axes[0, 1].axhline(0, color="k", lw=0.8)
    axes[0, 1].set_yscale("symlog", linthresh=1e-4)
    axes[0, 1].set_ylabel("probability delta (symlog)")
    axes[0, 1].set_title(f"SHAP — ablation (n={len(shap_df)})")

    axes[0, 2].hist(mmshap_df["perc_img"], bins=np.linspace(0, 100, 21), color=METHOD_COLORS["MM-SHAP"], alpha=0.8)
    axes[0, 2].set_xlabel("MM-SHAP visual share (%)")
    axes[0, 2].set_ylabel("n. instances")
    axes[0, 2].set_title(f"MM-SHAP — visual share (mean {mmshap_df['perc_img'].mean():.1f}%)")

    axes[1, 0].boxplot([mshap_df["iccs_mean"], mshap_df["iccs_abs_mean"]],
                       tick_labels=["mean I_CCS", "mean |I_CCS|"], showfliers=True, flierprops=dict(markersize=3))
    axes[1, 0].axhline(0, color="k", lw=0.8)
    axes[1, 0].set_ylabel("I_CCS")
    axes[1, 0].set_title(f"MultiSHAP — interactions (n={len(mshap_df)})")

    axes[1, 1].boxplot([mmce_df["frac_sp_removed"], mmce_df["frac_pixels_modified"], mmce_df["frac_words_removed"]],
                       tick_labels=["superpixels\nremoved", "pixels\nmodified", "words\nremoved"],
                       showfliers=True, flierprops=dict(markersize=3))
    axes[1, 1].set_ylabel("fraction")
    axes[1, 1].set_title(f"MMCE — perturbation extent (n={len(mmce_df)})")

    vals_cf = [
        mmce_df["flip_vis"].mean(), mmce_df["flip_vis_to_target"].mean(),
        mmce_df["flip_txt"].mean(), mmce_df["flip_txt_to_target"].mean(),
    ]
    axes[1, 2].bar(range(4), vals_cf, color=METHOD_COLORS["MMCE"], alpha=0.8)
    axes[1, 2].set_xticks(range(4))
    axes[1, 2].set_xticklabels(["visual\nflip", "visual flip\n->target", "textual\nflip", "textual flip\n->target"], fontsize=8)
    for k_, v_ in enumerate(vals_cf):
        axes[1, 2].text(k_, v_ + 0.02, f"{v_:.2f}", ha="center")
    axes[1, 2].set_ylim(0, 1.05)
    axes[1, 2].set_ylabel("proportion")
    axes[1, 2].set_title("MMCE — counterfactual flip rate")

    fig.suptitle("Distribution of Multimodal Quantities per Method (native scales)", y=0.99)
    fig.tight_layout()
    save_figure(fig, chart_dir, "multimodal_distributions_per_method")

    # ==========================================================================
    # 7. EXECUTION TIMINGS
    # ==========================================================================
    df_t = data["timings"]
    if len(df_t):
        t_an = df_t[df_t["Sample_Index"].isin(analyzed_set)]
        t_rows = []
        for m in METHOD_ORDER:
            s = t_an[t_an["Method"] == m]["elapsed_seconds"]
            if len(s):
                t_rows.append({
                    "Method": m, "N": len(s),
                    "Median_min": s.median() / 60.0,
                    "Mean_min": s.mean() / 60.0,
                    "Min_min": s.min() / 60.0,
                    "Max_min": s.max() / 60.0,
                })
        save_table(pd.DataFrame(t_rows).sort_values("Median_min"), table_dir, "10_execution_timings", nd=2)

        fig, ax = plt.subplots(figsize=(9, 4.8))
        bp_data = [t_an[t_an["Method"] == m]["elapsed_seconds"].values / 60.0 for m in METHOD_ORDER]
        bp = ax.boxplot(bp_data, tick_labels=METHOD_ORDER, patch_artist=True, showfliers=True, flierprops=dict(markersize=3))
        for box, m in zip(bp["boxes"], METHOD_ORDER):
            box.set_facecolor(METHOD_COLORS[m])
            box.set_alpha(0.45)
        ax.set_yscale("log")
        ax.set_ylabel("time per instance (minutes, log scale)")
        ax.set_title("Observed Execution Times per XAI Method")
        fig.tight_layout()
        save_figure(fig, chart_dir, "execution_times_boxplot")
