"""Surveillance statistique de dérive sur les scores d'anomalie."""
import numpy as np
from scipy.stats import ks_2samp

def population_stability_index(reference, current, bins=10, eps=1e-6):
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) < 2 or len(cur) < 2:
        raise ValueError("Il faut au moins deux scores valides dans chaque distribution.")
    if bins < 2:
        raise ValueError("bins doit être supérieur ou égal à 2.")
    quantiles = np.quantile(ref, np.linspace(0, 1, bins + 1))
    edges = np.unique(quantiles)
    if len(edges) < 3:
        lo, hi = float(ref.min()), float(ref.max())
        if hi <= lo:
            lo, hi = lo - 0.5, hi + 0.5
        edges = np.linspace(lo, hi, bins + 1)
    # Inclure les valeurs courantes hors de l'intervalle de référence.
    edges[0], edges[-1] = -np.inf, np.inf
    ref_hist, _ = np.histogram(ref, bins=edges)
    cur_hist, _ = np.histogram(cur, bins=edges)
    ref_pct = np.clip(ref_hist / max(ref_hist.sum(), 1), eps, None)
    cur_pct = np.clip(cur_hist / max(cur_hist.sum(), 1), eps, None)
    ref_pct /= ref_pct.sum()
    cur_pct /= cur_pct.sum()
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))

def detecter_derive(reference, current, psi_alert=0.20, ks_alpha=0.05):
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    psi = population_stability_index(ref, cur)
    ks = ks_2samp(ref, cur)
    alerte = bool(psi >= psi_alert or ks.pvalue < ks_alpha)
    return {
        "psi": float(psi),
        "ks_statistic": float(ks.statistic),
        "ks_pvalue": float(ks.pvalue),
        "drift_alert": alerte,
        "interpretation": "alerte" if alerte else "pas d'alerte statistique",
    }
