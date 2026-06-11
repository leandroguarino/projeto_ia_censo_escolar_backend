from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np
import os

app = FastAPI(title="School Classification API", version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the model on startup
model_path = os.path.join(os.path.dirname(__file__), "dt_classifier.joblib")
model = joblib.load(model_path)


class SchoolFeatures(BaseModel):
    QT_MAT_BAS: float
    QT_MAT_INF: float
    QT_MAT_INF_CRE: float
    QT_MAT_INF_PRE: float
    QT_MAT_FUND: float
    QT_MAT_FUND_AI: float
    QT_MAT_FUND_AF: float
    QT_MAT_MED: float
    QT_MAT_PROF: float
    QT_MAT_PROF_TEC: float
    QT_MAT_EJA: float
    QT_DOC_INF: float
    QT_DOC_INF_CRE: float
    QT_DOC_INF_PRE: float
    QT_DOC_FUND: float
    QT_DOC_FUND_AI: float
    QT_DOC_FUND_AF: float
    QT_DOC_MED: float
    QT_DOC_PROF: float
    QT_DOC_PROF_TEC: float
    QT_DOC_EJA: float


@app.get("/")
def read_root():
    return {
        "message": "School Classification API",
        "model": "Decision Tree Classifier",
        "endpoint": "/predict",
        "method": "POST"
    }


@app.post("/predict")
def predict(features: SchoolFeatures):
    try:
        # Convert features to numpy array in the correct order
        feature_values = [
            features.QT_MAT_BAS,
            features.QT_MAT_INF,
            features.QT_MAT_INF_CRE,
            features.QT_MAT_INF_PRE,
            features.QT_MAT_FUND,
            features.QT_MAT_FUND_AI,
            features.QT_MAT_FUND_AF,
            features.QT_MAT_MED,
            features.QT_MAT_PROF,
            features.QT_MAT_PROF_TEC,
            features.QT_MAT_EJA,
            features.QT_DOC_INF,
            features.QT_DOC_INF_CRE,
            features.QT_DOC_INF_PRE,
            features.QT_DOC_FUND,
            features.QT_DOC_FUND_AI,
            features.QT_DOC_FUND_AF,
            features.QT_DOC_MED,
            features.QT_DOC_PROF,
            features.QT_DOC_PROF_TEC,
            features.QT_DOC_EJA
        ]
        
        # Reshape for prediction (1 sample, 21 features)
        features_array = np.array(feature_values).reshape(1, -1)
        
        # Make prediction
        prediction = model.predict(features_array)[0]
        
        return {
            "prediction": prediction,
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
