from fastapi import FastAPI
from pydantic import BaseModel
import joblib
from pathlib import Path
app = FastAPI()
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
model = joblib.load(MODEL_PATH)
class MachineData(BaseModel):
    air_temp_k: float
    process_temp_k: float
    rotational_speed_rpm: int
    torque_nm: float
    tool_wear_min: int
@app.get("/health")
def health():
    return {"status": "healthy"}
@app.post("/predict")
def predict(data: MachineData):
    input_data = [[
        data.air_temp_k,
        data.process_temp_k,
        data.rotational_speed_rpm,
        data.torque_nm,
        data.tool_wear_min
    ]]
    prediction = int(model.predict(input_data)[0])
    probability = float(model.predict_proba(input_data)[0][1])
    return {
        "machine_failure": prediction,
        "failure_probability": probability
    }
