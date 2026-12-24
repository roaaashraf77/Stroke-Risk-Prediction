from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI()

model = joblib.load('stroke_model.pkl')
scaler = joblib.load('scaler.pkl')

class PatientData(BaseModel):
    age: float
    hypertension: int
    heart_disease: int
    avg_glucose_level: float
    bmi: float
    gender: int
    ever_married: int
    work_type: int
    Residence_type: int
    smoking_status: int

@app.post("/predict")
def predict_stroke(data: PatientData):
    try:
        input_df = pd.DataFrame([data.dict()])
        
        if hasattr(scaler, 'feature_names_in_'):
            input_df = input_df[scaler.feature_names_in_]
        else:
            cols_order = ['age', 'hypertension', 'heart_disease', 'avg_glucose_level', 
                          'bmi', 'gender', 'ever_married', 'work_type', 
                          'Residence_type', 'smoking_status']
            input_df = input_df[cols_order]
        
        input_scaled = scaler.transform(input_df)
        prediction = model.predict(input_scaled)[0]
        prob = model.predict_proba(input_scaled)[0]
        
        return {
            "status": "Stroke Risk Detected" if prediction == 1 else "No Stroke Risk",
            "confidence": f"{prob[prediction]*100:.2f}%",
            "code": int(prediction)
        }
    except Exception as e:
        return {"error": f"Detailed Error: {str(e)}"}