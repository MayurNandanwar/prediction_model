import pathlib
import os

PACKAGE_ROOT = pathlib.Path(__file__).resolve().parent.parent

ALPHA = 0.02
L1_RATIO = 0.1
TEST_SIZE = 0.2
TARGET = "quality"
DATASET_URL = r'C:\Users\Nandanwar\OneDrive\Documents\DataScienceProject\Single_model_webhook\wine_prediction\WineQT.csv'
SEPERATOR = ','
SAVE_MODEL_PATH = os.path.join(PACKAGE_ROOT, "trained_model")
MODEL_NAME = "wine_model.pkl"

# MODEL_PATH = pathlib.Path(__file__).resolve().parent.parent / "trained_model" / MODEL_NAME

# print(f"MODEL_PATH: {MODEL_PATH}")