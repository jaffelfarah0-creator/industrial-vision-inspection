# ══ MODULE DE POST-TRAITEMENT ET QUANTIFICATION (SRC/QUANTIFY.PY) ══
# RÔLE : Écrit le module qui nettoie le masque prédit et calcule la surface défectueuse.
# À DIRE : Le post-traitement supprime le bruit : ouverture, fermeture, puis suppression des petites zones.
# ──────────────────────────────
# %% CELLULE 16
"""Post-traitement morphologique et quantification de surface défectueuse."""
import cv2
import numpy as np

# Tolérance de bord et métriques : définies ici pour que le module soit autonome
K_BORD = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))


def iou_dice(a, b):
    a, b = np.asarray(a).astype(bool), np.asarray(b).astype(bool)
    inter, union, tot = (a & b).sum(), (a | b).sum(), a.sum() + b.sum()
    return (float(inter / union) if union else 1.0,
            float(2 * inter / tot) if tot else 1.0)


# Nettoie le masque prédit
def post_traiter_masque(
    pred_bin,
    obj,
    k_bord=K_BORD,
    taille_ouverture=3,
    taille_fermeture=5,
    aire_min_ratio=0.002,
):
    """Filtre hors-pièce, applique ouverture/fermeture et retire les petits artefacts."""
    # 1) Supprime ce qui est hors de la pièce
    pred_f = (pred_bin > 0).astype(np.uint8) & cv2.dilate(obj, k_bord)

    # 2) Ouverture : supprime les petits points isolés
    if taille_ouverture and taille_ouverture > 1:
        k_open = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (taille_ouverture, taille_ouverture)
        )
        pred_f = cv2.morphologyEx(pred_f, cv2.MORPH_OPEN, k_open)

    # 3) Fermeture : comble les petits trous
    if taille_fermeture and taille_fermeture > 1:
        k_close = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (taille_fermeture, taille_fermeture)
        )
        pred_f = cv2.morphologyEx(pred_f, cv2.MORPH_CLOSE, k_close)

    # Re-contraindre à l'objet après fermeture morphologique
    # Re-contraint à l'objet après la fermeture
    pred_f = pred_f & obj

    # Suppression des composantes connexes trop petites par rapport à la surface de l'objet
    n_obj = float(obj.sum())
    if aire_min_ratio and aire_min_ratio > 0 and n_obj > 0:
        # 4) Supprime les zones plus petites qu'un seuil d'aire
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


# IoU, Dice et % de surface défectueuse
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
        # Erreur de surface = |% prédit − % réel|
        err_surface_pct=abs(pct_pred - pct_gt),
        pred_post=pred_f,
    )


# Choisit, sur calib uniquement, les paramètres qui maximisent le Dice
def calibrer_post_traitement(calib_records, predire, grille_params=None):
    """predire(r) -> masque binaire de l'image r. Retourne (meilleurs paramètres, Dice calib)."""
    if grille_params is None:
        # 36 jeux testés ; le premier (0, 0, 0) = aucun post-traitement
        grille_params = [
            dict(taille_ouverture=o, taille_fermeture=f, aire_min_ratio=a)
            for o in (0, 3, 5) for f in (0, 5, 9) for a in (0.0, 0.001, 0.003, 0.006)
        ]
    defectueux = [r for r in calib_records if r["label"] == 1]
    if not defectueux:
        return grille_params[0], 0.0
    meilleur, meilleur_dice = grille_params[0], -1.0
    for params in grille_params:
        dices = [
            iou_dice(post_traiter_masque(predire(r), r["obj"], **params), r["gt"])[1]
            for r in defectueux
        ]
        moy_d = float(np.mean(dices))
        if moy_d > meilleur_dice:
            meilleur, meilleur_dice = params, moy_d
    return meilleur, meilleur_dice
