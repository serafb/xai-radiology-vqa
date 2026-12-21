"""Pipeline di valutazione e confronto dei metodi XAI (tabelle CSV e grafici PNG/PDF)."""

import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from ..metodi import COLORI_METODI, METODI_CONTINUI, ORDINE_METODI
from .metriche import (
    correzione_holm,
    ic_bootstrap,
    ic_wilson,
    mann_whitney_cliff,
    salva_figura,
    salva_tabella,
    wilcoxon_appaiato,
)


def genera_analisi_completa(dati: dict, cartella_output: Path) -> None:
    """Genera tutte le tabelle e i grafici di valutazione e confronto."""
    tab_dir = cartella_output / "tabelle"
    graf_dir = cartella_output / "grafici"

    I = dati["istanze"]
    Ia = I[I["Analizzata"]].copy()
    ids_analizzate = sorted(Ia["Sample_Index"].tolist())
    set_analizzate = set(ids_analizzate)
    corr_map = Ia.set_index("Sample_Index")["Corretta"].to_dict()

    # ==========================================================================
    # 1. CAMPIONE SPERIMENTALE E PRESTAZIONI PREDITTIVE
    # ==========================================================================
    tab_campione = pd.DataFrame([
        {"Caratteristica": "Istanze iniziali", "Valore": len(I)},
        {"Caratteristica": "Istanze escluse (area GT > 50%)", "Valore": int((~I["Analizzata"]).sum())},
        {"Caratteristica": "Istanze analizzate", "Valore": len(Ia)},
        {"Caratteristica": "Quesiti a 5 opzioni", "Valore": int((Ia["N_opzioni"] == 5).sum())},
        {"Caratteristica": "Quesiti a 2 opzioni", "Valore": int((Ia["N_opzioni"] == 2).sum())},
        {"Caratteristica": "Area media GT analizzate (%)", "Valore": round(Ia["Area_GT"].mean() * 100.0, 2)},
    ])
    salva_tabella(tab_campione, tab_dir, "01_campione_sperimentale")

    righe_acc = []
    for nome_gruppo, df_g in [
        ("Dataset completo", I),
        ("Campione analizzato", Ia),
        ("Quesiti a 5 opzioni", Ia[Ia["N_opzioni"] == 5]),
        ("Quesiti a 2 opzioni", Ia[Ia["N_opzioni"] == 2]),
    ]:
        k = int(df_g["Corretta"].sum())
        n = len(df_g)
        lo, hi = ic_wilson(k, n)
        righe_acc.append({
            "Campione": nome_gruppo, "N": n, "Risposte_corrette": k,
            "Accuratezza_pct": 100.0 * k / n if n else np.nan,
            "IC95_Wilson_inf_pct": 100.0 * lo, "IC95_Wilson_sup_pct": 100.0 * hi,
            "Attesa_a_caso_pct": 100.0 * (1.0 / df_g["N_opzioni"]).mean() if n else np.nan,
        })
    salva_tabella(pd.DataFrame(righe_acc), tab_dir, "02_accuratezza_medgemma", nd=2)

    # ==========================================================================
    # 2. COERENZA VISUALE CON LA GROUND TRUTH: NATIVA E TOP-10%
    # ==========================================================================
    V = dati["visive"]
    Va = V[V["Sample_Index"].isin(set_analizzate)].merge(
        Ia[["Sample_Index", "Corretta"]], on="Sample_Index"
    )

    righe_gt = []
    for m in ORDINE_METODI:
        g = Va[Va["Metodo"] == m]
        ne = g[~g["vuota"]]
        lo, hi = ic_bootstrap(g["iou"])
        righe_gt.append({
            "Metodo": m,
            "N": len(g),
            "N_non_vuote": len(ne),
            "Coverage_pct": g["coverage"].mean() * 100.0,
            "Precision_pct": ne["precision"].mean() * 100.0 if len(ne) else np.nan,
            "Recall_pct": g["recall"].mean() * 100.0,
            "IoU": g["iou"].mean(),
            "IoU_IC95_inf": lo,
            "IoU_IC95_sup": hi,
            "IoU_caso": g["iou_caso"].mean(),
        })
    salva_tabella(pd.DataFrame(righe_gt), tab_dir, "03_coerenza_gt_nativa")

    # Confronto normalizzato a parita' di area (top-10%)
    Q = dati["topq"]
    Qa = Q[Q["Sample_Index"].isin(set_analizzate) & ~Q["ties_eccessivi"]].merge(
        Ia[["Sample_Index", "Corretta"]], on="Sample_Index"
    )

    righe_q10 = []
    for m in METODI_CONTINUI:
        g = Qa[Qa["Metodo"] == m]
        righe_q10.append({
            "Metodo": m, "N_valide": len(g),
            "IoU_top10": g["iou"].mean(), "IoU_mediana": g["iou"].median(),
            "IoU_caso": g["iou_caso"].mean(), "IoU_eccesso": g["iou_eccesso"].mean(),
        })
    df_q10 = pd.DataFrame(righe_q10).sort_values("IoU_top10", ascending=False)
    salva_tabella(df_q10, tab_dir, "04_iou_top10")

    # Test appaiati di Wilcoxon (15 coppie tra i 6 metodi continui) + Holm
    piv_q10 = Qa.pivot(index="Sample_Index", columns="Metodo", values="iou")
    coppie_w = []
    for a, b in itertools.combinations(METODI_CONTINUI, 2):
        if a in piv_q10 and b in piv_q10:
            res = wilcoxon_appaiato(piv_q10[a], piv_q10[b])
            coppie_w.append({"Metodo_A": a, "Metodo_B": b, **res})
    df_w = pd.DataFrame(coppie_w)
    if len(df_w):
        df_w["p_Holm"] = correzione_holm(df_w["p_value"].fillna(1.0))
    salva_tabella(df_w, tab_dir, "04b_wilcoxon_top10", nd=4)

    # Grafico: topq10_iou_boxplot
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ms_disp = [m for m in METODI_CONTINUI if m in piv_q10]
    bp = ax.boxplot(
        [piv_q10[m].dropna().values for m in ms_disp],
        tick_labels=[f"{m}\n(n={int(piv_q10[m].notna().sum())})" for m in ms_disp],
        showfliers=False, patch_artist=True,
    )
    for box, m in zip(bp["boxes"], ms_disp):
        box.set_facecolor(COLORI_METODI[m])
        box.set_alpha(0.45)
    ch_ref = Qa.groupby("Metodo")["iou_caso"].mean().mean()
    ax.axhline(ch_ref, color="k", ls="--", label=f"IoU attesa per caso (~{ch_ref:.3f})")
    ax.set_ylabel("IoU con la Ground Truth")
    ax.set_title("IoU con la Ground Truth a parità di area selezionata (top-10% pixel)")
    ax.legend()
    fig.tight_layout()
    salva_figura(fig, graf_dir, "topq10_iou_boxplot")

    # ==========================================================================
    # 3. ANALISI PER CORRETTEZZA DELLA RISPOSTA
    # ==========================================================================
    righe_gr = []
    for flag, etic in [(True, "Risposta corretta"), (False, "Risposta errata")]:
        g = Ia[Ia["Corretta"] == flag]
        righe_gr.append({
            "Esito": etic, "N": len(g), "Quota_pct": 100.0 * len(g) / len(Ia),
            "Area_GT_media_pct": g["Area_GT"].mean() * 100.0,
            "p_pred_media": g["p_pred"].mean(), "p_pred_mediana": g["p_pred"].median(),
        })
    salva_tabella(pd.DataFrame(righe_gr), tab_dir, "05_correttezza_gruppi")

    # Disponibilita' maschere non vuote (Fisher + Holm)
    righe_cov = []
    for m in ORDINE_METODI:
        g = Va[Va["Metodo"] == m]
        gc, ge = g[g["Corretta"]], g[~g["Corretta"]]
        kc, nc = int((~gc["vuota"]).sum()), len(gc)
        ke, ne = int((~ge["vuota"]).sum()), len(ge)
        _, p_f = stats.fisher_exact([[kc, nc - kc], [ke, ne - ke]])
        righe_cov.append({
            "Metodo": m, "Non_vuote_corr": kc, "Quota_corr_pct": 100.0 * kc / nc,
            "Non_vuote_err": ke, "Quota_err_pct": 100.0 * ke / ne, "p_Fisher": p_f,
        })
    df_cov = pd.DataFrame(righe_cov)
    df_cov["p_Holm"] = correzione_holm(df_cov["p_Fisher"])
    salva_tabella(df_cov, tab_dir, "05b_correttezza_copertura")

    # Mann-Whitney + Cliff's delta + Holm su 32 confronti (8 metodi x 4 metriche)
    righe_mw = []
    for m in ORDINE_METODI:
        for met in ["iou", "precision", "recall", "coverage"]:
            g = Va[Va["Metodo"] == m]
            if met == "precision":
                g = g[~g["vuota"]]
            res = mann_whitney_cliff(g[g["Corretta"]][met], g[~g["Corretta"]][met])
            righe_mw.append({"Metodo": m, "Metrica": met, **res})
    df_mw = pd.DataFrame(righe_mw)
    df_mw["p_Holm"] = correzione_holm(df_mw["p_value"].fillna(1.0))
    salva_tabella(df_mw, tab_dir, "06_correttezza_metriche_spaziali")

    # Confronto top-10% per correttezza
    righe_q10_c = []
    for m in METODI_CONTINUI:
        g = Qa[Qa["Metodo"] == m]
        res = mann_whitney_cliff(g[g["Corretta"]]["iou"], g[~g["Corretta"]]["iou"])
        righe_q10_c.append({"Metodo": m, **res})
    df_q10_c = pd.DataFrame(righe_q10_c)
    df_q10_c["p_Holm"] = correzione_holm(df_q10_c["p_value"].fillna(1.0))
    salva_tabella(df_q10_c, tab_dir, "06b_correttezza_iou_top10")

    # Grafico: correttezza_visuale_gt_confronto
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))
    pos = np.arange(len(ORDINE_METODI))
    colori_esito = {True: "#2ca02c", False: "#d62728"}
    etic_esito = {True: f"Risposta corretta (n={int(Ia['Corretta'].sum())})",
                  False: f"Risposta errata (n={int((~Ia['Corretta']).sum())})"}
    for ax, (col, ttl, solo_nv) in zip(
        axes.ravel(),
        [
            ("iou", "IoU con la GT", False),
            ("precision", "Precision (solo maschere non vuote)", True),
            ("recall", "Recall della GT", False),
            ("coverage", "Coverage (frazione immagine selezionata)", False),
        ],
    ):
        for k, flag in enumerate([True, False]):
            sub = Va[Va["Corretta"] == flag]
            if solo_nv:
                sub = sub[~sub["vuota"]]
            vals = [sub[sub["Metodo"] == m][col].dropna().values for m in ORDINE_METODI]
            bp = ax.boxplot(vals, positions=pos + (k - 0.5) * 0.36, widths=0.32, patch_artist=True, showfliers=False)
            for b in bp["boxes"]:
                b.set_facecolor(colori_esito[flag])
                b.set_alpha(0.5)
            for j, d_ in enumerate(vals):
                if len(d_):
                    ax.scatter(pos[j] + (k - 0.5) * 0.36, np.mean(d_), marker="D", color="k", s=16, zorder=4)
            ax.plot([], [], color=colori_esito[flag], lw=6, alpha=0.5, label=etic_esito[flag])
        ax.set_xticks(pos)
        ax.set_xticklabels(ORDINE_METODI, rotation=35, ha="right", fontsize=8)
        ax.set_ylabel("frazione [0-1]")
        ax.set_title(ttl)
    axes[0, 0].plot([], [], "kD", markersize=4, label="media")
    axes[0, 0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Coerenza visuale con la Ground Truth per correttezza della risposta", y=0.99)
    fig.tight_layout()
    salva_figura(fig, graf_dir, "correttezza_visuale_gt_confronto")

    # ==========================================================================
    # 4. SOVRAPPOSIZIONE SPAZIALE TRA METODI
    # ==========================================================================
    def calcola_matrici_overlap(maschere_dict, metodi_lista, usa_ties=False):
        mat_iou = pd.DataFrame(np.nan, index=metodi_lista, columns=metodi_lista)
        mat_exc = pd.DataFrame(np.nan, index=metodi_lista, columns=metodi_lista)
        mat_n = pd.DataFrame(0, index=metodi_lista, columns=metodi_lista)
        for a, b in itertools.combinations(metodi_lista, 2):
            ious, excs = [], []
            for idx in ids_analizzate:
                if idx not in maschere_dict[a] or idx not in maschere_dict[b]:
                    continue
                if usa_ties and ((a, idx) in dati["ties_topq"] or (b, idx) in dati["ties_topq"]):
                    continue
                x, y = maschere_dict[a][idx], maschere_dict[b][idx]
                sa, sb = int(x.sum()), int(y.sum())
                if sa == 0 or sb == 0:
                    continue
                inter = int((x & y).sum())
                uni = sa + sb - inter
                iou_v = inter / uni
                ei = sa * sb / x.size
                caso = ei / (sa + sb - ei)
                ious.append(iou_v)
                excs.append(iou_v - caso)
            if ious:
                mat_iou.loc[a, b] = mat_iou.loc[b, a] = float(np.mean(ious))
                mat_exc.loc[a, b] = mat_exc.loc[b, a] = float(np.mean(excs))
                mat_n.loc[a, b] = mat_n.loc[b, a] = len(ious)
        for m in metodi_lista:
            mat_iou.loc[m, m] = 1.0
        return mat_iou, mat_exc, mat_n

    m_nat_iou, m_nat_exc, m_nat_n = calcola_matrici_overlap(dati["maschere_native"], ORDINE_METODI, False)
    m_q10_iou, m_q10_exc, m_q10_n = calcola_matrici_overlap(dati["maschere_topq"], METODI_CONTINUI, True)
    salva_tabella(m_q10_iou.reset_index().rename(columns={"index": "Metodo"}), tab_dir, "07_sovrapposizione_top10_iou")

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    for r_idx, (m_iou, m_exc, m_n, cfg_lbl) in enumerate([
        (m_nat_iou, m_nat_exc, m_nat_n, "maschere native"),
        (m_q10_iou, m_q10_exc, m_q10_n, "top-10% pixel (area normalizzata)"),
    ]):
        for c_idx, (mat, ttl, is_iou) in enumerate([
            (m_iou, "IoU media", True),
            (m_exc, "IoU media meno IoU attesa per caso", False),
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
    fig.suptitle("Sovrapposizione spaziale tra le spiegazioni dei metodi XAI", y=0.98)
    fig.tight_layout()
    salva_figura(fig, graf_dir, "sovrapposizione_heatmap_metodi")

    # ==========================================================================
    # 5. CONFRONTO DELLE ATTRIBUZIONI TESTUALI
    # ==========================================================================
    T = dati["testo"]
    Ta = T[T["Sample_Index"].isin(set_analizzate)].groupby(
        ["Stream", "Sample_Index", "Parola"], as_index=False
    )["Score"].mean()

    streams = ["SHAP", "MultiSHAP", "MM-SHAP", "DIME UC", "DIME MI", "MMCE"]
    streams = [s for s in streams if s in Ta["Stream"].unique()]
    righe_rho = []
    mat_rho = pd.DataFrame(np.nan, index=streams, columns=streams)
    mat_rho_n = pd.DataFrame(0, index=streams, columns=streams)

    for a, b in itertools.combinations(streams, 2):
        ga = Ta[Ta["Stream"] == a].set_index(["Sample_Index", "Parola"])["Score"]
        gb = Ta[Ta["Stream"] == b].set_index(["Sample_Index", "Parola"])["Score"]
        joined = pd.concat([ga.rename("a"), gb.rename("b")], axis=1, join="inner").reset_index()
        rhos = []
        for _, g_inst in joined.groupby("Sample_Index"):
            if len(g_inst) >= 5 and g_inst["a"].nunique() > 1 and g_inst["b"].nunique() > 1:
                rhos.append(float(stats.spearmanr(g_inst["a"], g_inst["b"])[0]))
        if rhos:
            mat_rho.loc[a, b] = mat_rho.loc[b, a] = float(np.mean(rhos))
            mat_rho_n.loc[a, b] = mat_rho_n.loc[b, a] = len(rhos)
            righe_rho.append({"Confronto": f"{a} -- {b}", "Spearman_rho_medio": float(np.mean(rhos)), "N": len(rhos)})
    for s in streams:
        mat_rho.loc[s, s] = 1.0
    salva_tabella(pd.DataFrame(righe_rho).sort_values("Spearman_rho_medio", ascending=False), tab_dir, "08_accordo_testuale")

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
    plt.colorbar(im, ax=ax, fraction=0.04, label="Spearman rho medio per istanza")
    ax.set_title("Accordo tra ranking delle attribuzioni testuali (>= 5 token comuni)")
    fig.tight_layout()
    salva_figura(fig, graf_dir, "testo_accordo_ranking")

    # ==========================================================================
    # 6. ANALISI MULTIMODALE
    # ==========================================================================
    M = dati["multimodale"]
    Ma = M[M["Sample_Index"].isin(set_analizzate)].merge(Ia[["Sample_Index", "Corretta"]], on="Sample_Index")
    S_sp = dati["specifici"]
    Sa = S_sp[S_sp["Sample_Index"].isin(set_analizzate)].merge(Ia[["Sample_Index", "Corretta"]], on="Sample_Index")

    L_df = Ma[Ma["Metodo"] == "LIME"]
    S_df = Ma[Ma["Metodo"] == "SHAP"]
    MM_df = Ma[Ma["Metodo"] == "MM-SHAP"]
    MS_df = Ma[Ma["Metodo"] == "MultiSHAP"]
    C_df = Ma[Ma["Metodo"] == "MMCE"]
    R_df = Sa[Sa["Metodo"] == "RISE"]

    righe_mm = [
        {"Metodo": "MM-SHAP", "Indicatore": "Quota visuale media (%)", "Risultato": MM_df["perc_img"].mean()},
        {"Metodo": "MM-SHAP", "Indicatore": "Quota testuale media (%)", "Risultato": MM_df["perc_txt"].mean()},
        {"Metodo": "LIME", "Indicatore": "Effetto medio ablazione visuale", "Risultato": L_df["vis_reliance"].abs().mean()},
        {"Metodo": "LIME", "Indicatore": "Effetto medio ablazione testuale", "Risultato": L_df["txt_reliance"].abs().mean()},
        {"Metodo": "SHAP", "Indicatore": "Effetto medio ablazione visuale", "Risultato": S_df["vis_reliance"].abs().mean()},
        {"Metodo": "SHAP", "Indicatore": "Effetto medio ablazione testuale", "Risultato": S_df["txt_reliance"].abs().mean()},
        {"Metodo": "MMCE", "Indicatore": "Flip perturbazione visuale (%)", "Risultato": C_df["flip_vis"].mean() * 100.0},
        {"Metodo": "MMCE", "Indicatore": "Flip perturbazione testuale (%)", "Risultato": C_df["flip_txt"].mean() * 100.0},
        {"Metodo": "RISE", "Indicatore": "Flip rimozione top-10% visuale (%)", "Risultato": R_df["flip"].mean() * 100.0},
    ]
    salva_tabella(pd.DataFrame(righe_mm), tab_dir, "09_multimodale")

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes[0, 0].boxplot([L_df["vis_reliance"], L_df["txt_reliance"], L_df["synergy"]],
                       tick_labels=["visivo", "testuale", "sinergia"], showfliers=True, flierprops=dict(markersize=3))
    axes[0, 0].axhline(0, color="k", lw=0.8)
    axes[0, 0].set_yscale("symlog", linthresh=1e-4)
    axes[0, 0].set_ylabel("delta probabilità (symlog)")
    axes[0, 0].set_title(f"LIME — ablazione (n={len(L_df)})")

    axes[0, 1].boxplot([S_df["vis_reliance"], S_df["txt_reliance"]],
                       tick_labels=["visivo", "testuale"], showfliers=True, flierprops=dict(markersize=3))
    axes[0, 1].axhline(0, color="k", lw=0.8)
    axes[0, 1].set_yscale("symlog", linthresh=1e-4)
    axes[0, 1].set_ylabel("delta probabilità (symlog)")
    axes[0, 1].set_title(f"SHAP — ablazione (n={len(S_df)})")

    axes[0, 2].hist(MM_df["perc_img"], bins=np.linspace(0, 100, 21), color=COLORI_METODI["MM-SHAP"], alpha=0.8)
    axes[0, 2].set_xlabel("quota visuale MM-SHAP (%)")
    axes[0, 2].set_ylabel("n. istanze")
    axes[0, 2].set_title(f"MM-SHAP — quota visuale (media {MM_df['perc_img'].mean():.1f}%)")

    axes[1, 0].boxplot([MS_df["iccs_mean"], MS_df["iccs_abs_mean"]],
                       tick_labels=["I_CCS medio", "|I_CCS| medio"], showfliers=True, flierprops=dict(markersize=3))
    axes[1, 0].axhline(0, color="k", lw=0.8)
    axes[1, 0].set_ylabel("I_CCS")
    axes[1, 0].set_title(f"MultiSHAP — interazioni (n={len(MS_df)})")

    axes[1, 1].boxplot([C_df["frac_sp_removed"], C_df["frac_pixels_modified"], C_df["frac_words_removed"]],
                       tick_labels=["superpixel\nrimossi", "pixel\nmodificati", "parole\nrimosse"],
                       showfliers=True, flierprops=dict(markersize=3))
    axes[1, 1].set_ylabel("frazione")
    axes[1, 1].set_title(f"MMCE — estensione modifiche (n={len(C_df)})")

    vals_cf = [C_df["flip_vis"].mean(), C_df["flip_vis_to_target"].mean(),
               C_df["flip_txt"].mean(), C_df["flip_txt_to_target"].mean()]
    axes[1, 2].bar(range(4), vals_cf, color=COLORI_METODI["MMCE"], alpha=0.8)
    axes[1, 2].set_xticks(range(4))
    axes[1, 2].set_xticklabels(["flip\nvisivo", "flip visivo\n->target", "flip\ntestuale", "flip test.\n->target"], fontsize=8)
    for k_, v_ in enumerate(vals_cf):
        axes[1, 2].text(k_, v_ + 0.02, f"{v_:.2f}", ha="center")
    axes[1, 2].set_ylim(0, 1.05)
    axes[1, 2].set_ylabel("proporzione")
    axes[1, 2].set_title("MMCE — successo controfattuale")

    fig.suptitle("Distribuzione delle grandezze multimodali per metodo (scale native)", y=0.99)
    fig.tight_layout()
    salva_figura(fig, graf_dir, "multimodale_distribuzioni_per_metodo")

    # ==========================================================================
    # 7. TEMPI DI ESECUZIONE
    # ==========================================================================
    df_t = dati["tempi"]
    if len(df_t):
        Ta_t = df_t[df_t["Sample_Index"].isin(set_analizzate)]
        righe_t = []
        for m in ORDINE_METODI:
            s = Ta_t[Ta_t["Metodo"] == m]["elapsed_seconds"]
            if len(s):
                righe_t.append({
                    "Metodo": m, "N": len(s),
                    "Mediana_min": s.median() / 60.0,
                    "Media_min": s.mean() / 60.0,
                    "Min_min": s.min() / 60.0,
                    "Max_min": s.max() / 60.0,
                })
        salva_tabella(pd.DataFrame(righe_t).sort_values("Mediana_min"), tab_dir, "10_tempi_esecuzione", nd=2)

        fig, ax = plt.subplots(figsize=(9, 4.8))
        dati_bp = [Ta_t[Ta_t["Metodo"] == m]["elapsed_seconds"].values / 60.0 for m in ORDINE_METODI]
        bp = ax.boxplot(dati_bp, tick_labels=ORDINE_METODI, patch_artist=True, showfliers=True, flierprops=dict(markersize=3))
        for box, m in zip(bp["boxes"], ORDINE_METODI):
            box.set_facecolor(COLORI_METODI[m])
            box.set_alpha(0.45)
        ax.set_yscale("log")
        ax.set_ylabel("tempo per istanza (minuti, scala log)")
        ax.set_title("Tempi di esecuzione osservati per metodo XAI")
        fig.tight_layout()
        salva_figura(fig, graf_dir, "tempi_per_metodo_boxplot")
