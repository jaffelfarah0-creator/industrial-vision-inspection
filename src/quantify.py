# %% CELLULE 16
"""Post-traitement morphologique et quantification de surface défectueuse."""
import cv2
import numpy as np
from src.evaluate import K_BORD, iou_dice


def post_traiter_masque(
    pred_bin,
    obj,
    k_bord=K_BORD,
    taille_ouverture=3,
    taille_fermeture=5,
    aire_min_ratio=0.002,
):
    """Filtre hors-pièce, applique ouverture/fermeture et retire les petits artefacts."""
    pred_f = (pred_bin > 0).astype(np.uint8) & cv2.dilate(obj, k_bord)

    if taille_ouverture and taille_ouverture > 1:
        k_open = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (taille_ouverture, taille_ouverture)
        )
        pred_f = cv2.morphologyEx(pred_f, cv2.MORPH_OPEN, k_open)

    if taille_fermeture and taille_fermeture > 1:
        k_close = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (taille_fermeture, taille_fermeture)
        )
        pred_f = cv2.morphologyEx(pred_f, cv2.MORPH_CLOSE, k_close)

    # Re-contraindre à l'objet après fermeture morphologique
    pred_f = pred_f & obj

    # Suppression des composantes connexes trop petites par rapport à la surface de l'objet
    n_obj = float(obj.sum())
    if aire_min_ratio and aire_min_ratio > 0 and n_obj > 0:
        aire_min = max(1.0, aire_min_ratio * n_obj)
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            pred_f, connectivity=8
        )
        propre = np.zeros_like(pred_f)
        for lbl in range(1, n_labels):
            if stats[lbl, cv2.CC_STAT_AREA] >= aire_min:
                propre[labels == lbl] = 1
        pred_f = propre

    return pred_f


def quantifier_surface(pred_f, gt, obj):
    """Calcule IoU, Dice et pourcentages de surface défectueuse sur l'objet."""
    iou_p, dice_p = iou_dice(pred_f, gt)
    n_obj = float(obj.sum())
    gt_obj = (gt.astype(bool) & obj.astype(bool))
    pct_pred = float(100.0 * (pred_f.astype(bool) & obj.astype(bool)).sum() / n_obj) if n_obj > 0 else 0.0
    pct_gt = float(100.0 * gt_obj.sum() / n_obj) if n_obj > 0 else 0.0
    return dict(
        iou_post=iou_p,
        dice_post=dice_p,
        pct_pred_post=pct_pred,
        pct_gt=pct_gt,
        err_surface_pct=abs(pct_pred - pct_gt),
        pred_post=pred_f,
    )


def calibrer_post_traitement(calib_records, seuil_pix, grille_params=None):
    """Sélectionne les paramètres maximisant le Dice moyen sur les défauts de calib."""
    if grille_params is None:
        grille_params = [
            dict(taille_ouverture=0, taille_fermeture=0, aire_min_ratio=0.0),
            dict(taille_ouverture=3, taille_fermeture=5, aire_min_ratio=0.001),
            dict(taille_ouverture=3, taille_fermeture=5, aire_min_ratio=0.002),
            dict(taille_ouverture=5, taille_fermeture=7, aire_min_ratio=0.003),
        ]

    defectueux = [r for r in calib_records if r["label"] == 1]
    if seuil_pix is None or not np.isfinite(seuil_pix):
        raise ValueError("Le seuil pixel doit être un nombre fini.")
    if not defectueux:
        return grille_params[0], 0.0

    meilleur_params = grille_params[0]
    meilleur_dice = -1.0

    for params in grille_params:
        dices = []
        for r in defectueux:
            pred_bin = (r["hm"] > seuil_pix).astype(np.uint8)
            pred_p = post_traiter_masque(pred_bin, r["obj"], **params)
            _, d = iou_dice(pred_p, r["gt"])
            dices.append(d)
        moy_d = float(np.mean(dices))
        if moy_d > meilleur_dice:
            meilleur_dice = moy_d
            meilleur_params = params

    return meilleur_params, meilleur_dice
