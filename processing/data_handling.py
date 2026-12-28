import pandas as pd
import os
import joblib
from config import config

def load_dataset(dataset_url,separator=','):
    df = pd.read_csv(dataset_url, sep=separator)
    return df

# serialization
def save_model(modelname_to_save):
    model_path = config.SAVE_MODEL_PATH
    model_save_path = os.path.join(model_path, config.MODEL_NAME)
    joblib.dump(modelname_to_save, model_save_path)
    print(f"model is saved at {model_save_path}")

def load_model(modelname_load_path):
    model_path = config.SAVE_MODEL_PATH
    model_load_path = os.path.join(model_path, modelname_load_path)
    loaded_model = joblib.load(model_load_path)
    return loaded_model

