"""API légère pour recevoir les résultats d'une inspection."""
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.inspection import charger_regles, decider, enregistrer_inspection

BASE = Path(__file__).resolve().parent
RULES = BASE / "configs" / "decision_rules.yaml"
DB = Path("/kaggle/working/inspection_db/inspections.sqlite")
app = FastAPI(title="Detection Defaults MVTec API", version="1.0.0")

class InspectionInput(BaseModel):
    categorie: str
    image_path: str = ""
    anomaly_score: float = Field(ge=0.0)
    defect_surface_pct: float = Field(ge=0.0, le=100.0)
    model_name: str = "PatchCore"

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/inspect")
def inspect(payload: InspectionInput):
    try:
        rules = charger_regles(RULES)
        decision = decider(payload.anomaly_score, payload.defect_surface_pct, rules)
        row_id = enregistrer_inspection(
            DB, payload.categorie, payload.image_path, payload.anomaly_score,
            payload.defect_surface_pct, decision, payload.model_name
        )
        return {"inspection_id": row_id, "decision": decision}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
