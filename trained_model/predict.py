import argparse
import json
import sys

import numpy as np
import pandas as pd

from config.config import TARGET, MODEL_NAME
from processing import data_handling


def predict_one(features: dict):
    """Predict quality for a single wine (dict of column name -> value)."""
    trained_model = data_handling.load_model(MODEL_NAME)

    features = {k: v for k, v in features.items() if k != TARGET}
    X = pd.DataFrame([features])

    raw = float(trained_model.predict(X)[0])
    quality = int(np.clip(np.round(raw), 3, 8))
    return {"predicted_quality": quality, "raw_prediction": round(raw, 3)}


def predict_one_cli():
    """wine-predict-one '<json>'  or  wine-predict-one wine.json"""
    if len(sys.argv) < 2:
        print('Usage: wine-predict-one wine.json')
        sys.exit(1)

    arg = " ".join(sys.argv[1:]).strip()
    if arg.startswith("{"):
        features = json.loads(arg)
    else:
        with open(arg, encoding="utf-8") as f:
            features = json.load(f)

    print(json.dumps(predict_one(features), indent=2))


if __name__ == "__main__":
    # Development use: python -m processing.predict wine.json
    predict_one_cli()