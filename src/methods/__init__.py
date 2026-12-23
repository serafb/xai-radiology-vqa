"""Unified registry of the 8 multimodal XAI methods (lazy imports for heavy dependencies)."""

import importlib

METHOD_ORDER = ["LIME", "Anchors", "MMCE", "SHAP", "MultiSHAP", "MM-SHAP", "RISE", "DIME"]
CONTINUOUS_METHODS = ["LIME", "SHAP", "MultiSHAP", "MM-SHAP", "RISE", "DIME"]

METHOD_COLORS = {
    "LIME": "#1f77b4",
    "Anchors": "#ff7f0e",
    "MMCE": "#2ca02c",
    "SHAP": "#d62728",
    "MultiSHAP": "#9467bd",
    "MM-SHAP": "#8c564b",
    "RISE": "#e377c2",
    "DIME": "#17becf",
}

# Mapping: method name -> (output subfolder, pkl filename pattern, timings csv, (module, function))
METHOD_REGISTRY = {
    "LIME":      ("01-LIME",      "risultati_completi_lime_{i}.pkl", "lime_execution_times.csv",      ("src.methods.lime_xai", "esegui_lime")),
    "Anchors":   ("02-Anchors",   "anchors_results_{i}.pkl",         "anchors_execution_times.csv",   ("src.methods.anchors_xai", "esegui_anchors")),
    "MMCE":      ("03-MMCE",      "exp_med_v1_results_{i}.pkl",      "mmce_execution_times.csv",      ("src.methods.mmce_xai", "esegui_mmce")),
    "SHAP":      ("04-SHAP",      "shap_results_{i}.pkl",            "shap_execution_times.csv",      ("src.methods.shap_xai", "esegui_shap")),
    "MultiSHAP": ("05-MultiSHAP", "multishap_results_{i}.pkl",       "multishap_execution_times.csv", ("src.methods.multishap_xai", "esegui_multishap")),
    "MM-SHAP":   ("06-MMSHAP",    "mmshap_results_{i}.pkl",          "mmshap_execution_times.csv",    ("src.methods.mmshap_xai", "esegui_mmshap")),
    "RISE":      ("07-RISE",      "rise_results_{i}.pkl",            "rise_execution_times.csv",      ("src.methods.rise_xai", "esegui_rise")),
    "DIME":      ("08-DIME",      "dime_results_{i}.pkl",            "dime_execution_times.csv",      ("src.methods.dime_xai", "esegui_dime")),
}


def load_method_function(method: str):
    """Lazily import and return the execution function for the selected XAI method."""
    module_name, fn_name = METHOD_REGISTRY[method][3]
    module = importlib.import_module(module_name)
    return getattr(module, fn_name)
