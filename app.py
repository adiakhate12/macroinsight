from fastapi import FastAPI

app = FastAPI()
from pydantic import BaseModel
import joblib
import numpy as np
import gradio as gr

def hello():
    return "MacroInsight fonctionne "

gr.Interface(fn=hello, inputs=[], outputs="text").launch()

app = FastAPI(title="MacroInsight AI API")

# Charger modèle ML
model = joblib.load("model.pkl")

# =========================
# INPUT DATA
# =========================
class InputData(BaseModel):
    usd: float
    m2: float
    taux: float
    petrole: float

# =========================
# PREDICTION PIB / INDICE
# =========================
@app.post("/predict")
def predict(data: InputData):

    X = np.array([[data.usd, data.m2, data.taux, data.petrole]])
    pred = float(model.predict(X)[0])

    variation = pred - 120

    # alert system
    if pred < 115:
        alert = "RISQUE ÉLEVÉ"
    elif pred > 130:
        alert = "CROISSANCE FORTE"
    else:
        alert = "STABLE"

    return {
        "prediction": pred,
        "variation": variation,
        "alert": alert
    }
