"""Fonctions métier pour inspection, quantification et journalisation."""
from pathlib import Path
import sqlite3
import yaml
import numpy as np
from datetime import datetime, timezone

def charger_regles(path):
    with open(path, "r", encoding="utf-8") as f:
        rules = yaml.safe_load(f)
    for section in ("surface_pct", "anomaly_score"):
        if not isinstance(rules, dict) or section not in rules or not isinstance(rules[section], dict):
            raise ValueError(f"Section manquante ou invalide dans les règles : {section}")
    for section, key in (("surface_pct", "conforme_max"), ("surface_pct", "mineur_max"),
                         ("anomaly_score", "conforme_max"), ("anomaly_score", "mineur_max")):
        if key not in rules[section] or not np.isfinite(float(rules[section][key])):
            raise ValueError(f"Seuil manquant ou invalide : {section}.{key}")
    return rules

def quantifier_surface(mask_pred, mask_obj):
    """Retourne surface défectueuse (%) parmi les pixels de l'objet."""
    pred = np.asarray(mask_pred) > 0
    obj = np.asarray(mask_obj) > 0
    if pred.shape != obj.shape:
        raise ValueError("Les masques prédits et objet doivent avoir la même taille.")
    aire_obj = int(obj.sum())
    if aire_obj == 0:
        return 0.0
    aire_defaut = int(np.logical_and(pred, obj).sum())
    return 100.0 * aire_defaut / aire_obj

def decider(score_anomalie, surface_pct, rules):
    """Décision déterministe à partir des seuils YAML."""
    s = rules["surface_pct"]
    a = rules["anomaly_score"]
    if surface_pct <= float(s["conforme_max"]) and score_anomalie <= float(a["conforme_max"]):
        return "Conforme"
    if surface_pct <= float(s["mineur_max"]) and score_anomalie <= float(a["mineur_max"]):
        return "Mineur"
    return "Non conforme"

def init_db(db_path):
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as con:
        con.execute("""
        CREATE TABLE IF NOT EXISTS inspections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp_utc TEXT NOT NULL,
            categorie TEXT NOT NULL,
            image_path TEXT,
            anomaly_score REAL NOT NULL,
            defect_surface_pct REAL NOT NULL,
            decision TEXT NOT NULL,
            model_name TEXT NOT NULL
        )
        """)
        con.commit()

def enregistrer_inspection(db_path, categorie, image_path, score, surface_pct, decision, model_name="PatchCore"):
    init_db(db_path)
    with sqlite3.connect(db_path) as con:
        cur = con.execute("""
        INSERT INTO inspections
        (timestamp_utc, categorie, image_path, anomaly_score, defect_surface_pct, decision, model_name)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (datetime.now(timezone.utc).isoformat(), str(categorie), str(image_path),
              float(score), float(surface_pct), str(decision), str(model_name)))
        con.commit()
        return cur.lastrowid
