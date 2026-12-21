"""Registro unificato degli 8 metodi XAI multimodali (import pigri per dipendenze pesanti)."""

import importlib

ORDINE_METODI = ["LIME", "Anchors", "MMCE", "SHAP", "MultiSHAP", "MM-SHAP", "RISE", "DIME"]
METODI_CONTINUI = ["LIME", "SHAP", "MultiSHAP", "MM-SHAP", "RISE", "DIME"]

COLORI_METODI = {
    "LIME": "#1f77b4",
    "Anchors": "#ff7f0e",
    "MMCE": "#2ca02c",
    "SHAP": "#d62728",
    "MultiSHAP": "#9467bd",
    "MM-SHAP": "#8c564b",
    "RISE": "#e377c2",
    "DIME": "#17becf",
}

# Mapping: nome metodo -> (sottocartella output, pattern file pkl, csv tempi, (modulo, funzione))
REGISTRO_METODI = {
    "LIME":      ("01-LIME",      "risultati_completi_lime_{i}.pkl", "lime_execution_times.csv",      ("src.metodi.lime_xai", "esegui_lime")),
    "Anchors":   ("02-Anchors",   "anchors_results_{i}.pkl",         "anchors_execution_times.csv",   ("src.metodi.anchors_xai", "esegui_anchors")),
    "MMCE":      ("03-MMCE",      "exp_med_v1_results_{i}.pkl",      "mmce_execution_times.csv",      ("src.metodi.mmce_xai", "esegui_mmce")),
    "SHAP":      ("04-SHAP",      "shap_results_{i}.pkl",            "shap_execution_times.csv",      ("src.metodi.shap_xai", "esegui_shap")),
    "MultiSHAP": ("05-MultiSHAP", "multishap_results_{i}.pkl",       "multishap_execution_times.csv", ("src.metodi.multishap_xai", "esegui_multishap")),
    "MM-SHAP":   ("06-MMSHAP",    "mmshap_results_{i}.pkl",          "mmshap_execution_times.csv",    ("src.metodi.mmshap_xai", "esegui_mmshap")),
    "RISE":      ("07-RISE",      "rise_results_{i}.pkl",            "rise_execution_times.csv",      ("src.metodi.rise_xai", "esegui_rise")),
    "DIME":      ("08-DIME",      "dime_results_{i}.pkl",            "dime_execution_times.csv",      ("src.metodi.dime_xai", "esegui_dime")),
}


def carica_funzione_metodo(metodo: str):
    """Importa su richiesta la funzione di esecuzione del metodo selezionato."""
    modulo_nome, fn_nome = REGISTRO_METODI[metodo][3]
    modulo = importlib.import_module(modulo_nome)
    return getattr(modulo, fn_nome)
