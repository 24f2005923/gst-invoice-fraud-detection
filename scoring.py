import numpy as np
from config import Config


def calculate_risk(if_scores, lof_scores, max_z, if_anom, lof_anom, z_anom):
    """Combine the three model outputs into a 0-100 risk score and a risk level."""
    if_s, lof, z = (np.asarray(a, dtype=float) for a in (if_scores, lof_scores, max_z))

    # Put each model's score on a 0-100 scale
    norm_if = (if_s - if_s.min()) / (if_s.max() - if_s.min() + 1e-6) * 100
    norm_lof = np.where(
        lof <= 1.0, np.clip((lof - 0.90) / 0.10 * 10, 0, 10),
        np.where(lof <= 2.5, 10 + (lof - 1.0) / 1.5 * 70,
                 80 + np.clip((lof - 2.5) / 5.0 * 20, 0, 20)))
    norm_z = np.where(z < 3.0, z / 3.0 * 35,
                      np.clip(50 + (z - 3.0) / 7.0 * 50, 50, 100))

    # Weighted sum
    score = (Config.WEIGHT_ISOLATION_FOREST * norm_if
             + Config.WEIGHT_LOF * norm_lof
             + Config.WEIGHT_ZSCORE * norm_z)

    # Adjust by how many models flagged the invoice
    votes = np.asarray(if_anom) + np.asarray(lof_anom) + np.asarray(z_anom)
    score = np.where(votes == 3, np.maximum(score, 75), score)
    score = np.where(votes == 2, np.maximum(score, 55), score)
    score = np.where(votes == 0, np.minimum(score, 35), score)
    score = np.clip(score, 0, 100).round(2)

    levels = np.select([score >= 70, score >= 40], ["High Risk", "Medium Risk"], "Low Risk")
    return score, levels
