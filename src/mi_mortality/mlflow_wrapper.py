"""MLflow pyfunc wrapper for the joblib-serialized ensemble."""
from __future__ import annotations

import joblib
import mlflow.pyfunc
import pandas as pd


class JoblibVotingModel(mlflow.pyfunc.PythonModel):
    def __init__(self, threshold: float = 0.5):
        self.threshold = float(threshold)
        self.model = None

    def load_context(self, context):
        self.model = joblib.load(context.artifacts["model"])

    def predict(self, context, model_input, params=None):
        if isinstance(model_input, dict):
            frame = pd.DataFrame([model_input])
        elif isinstance(model_input, pd.DataFrame):
            frame = model_input
        else:
            frame = pd.DataFrame(model_input)
        proba = self.model.predict_proba(frame)[:, 1]
        pred = (proba >= self.threshold).astype(int)
        return pd.DataFrame({"prediction": pred, "probability": proba})
