import os

import streamlit as st

from config.config import MODEL_NAME, SAVE_MODEL_PATH
from trained_model.predict import predict_one

st.set_page_config(page_title="Wine Quality Predictor", page_icon="🍷", layout="centered")
st.title("🍷 Wine Quality Predictor")
st.write("Adjust the wine's chemical properties and click **Predict**.")

# name: (min, max, default) — taken from the WineQT dataset ranges
FEATURES = {
    "fixed acidity": (4.6, 15.9, 8.3),
    "volatile acidity": (0.12, 1.58, 0.53),
    "citric acid": (0.0, 1.0, 0.27),
    "residual sugar": (0.9, 15.5, 2.5),
    "chlorides": (0.012, 0.611, 0.087),
    "free sulfur dioxide": (1.0, 72.0, 15.0),
    "total sulfur dioxide": (6.0, 289.0, 46.0),
    "density": (0.990, 1.004, 0.996),
    "pH": (2.74, 4.01, 3.31),
    "sulphates": (0.33, 2.0, 0.66),
    "alcohol": (8.4, 14.9, 10.4),
}

model_file = os.path.join(SAVE_MODEL_PATH, MODEL_NAME)
if not os.path.exists(model_file):
    st.error(f"Trained model not found at `{model_file}`. Run `python -m trained_model.train` first.")
    st.stop()

# "busy" is True from the moment Predict is clicked until its answer is ready.
# While it is True the button is disabled. "outcome" keeps the last answer
# (("ok", result) or ("error", message)) so it survives the rerun below.
st.session_state.setdefault("busy", False)
st.session_state.setdefault("outcome", None)


def _start_prediction():
    st.session_state.busy = True


with st.form("predict_form"):
    values = {}
    cols = st.columns(2)
    for i, (name, (lo, hi, default)) in enumerate(FEATURES.items()):
        with cols[i % 2]:
            values[name] = st.number_input(
                name,
                min_value=float(lo),
                max_value=float(hi),
                value=float(default),
                step=(hi - lo) / 100,
                format="%.4f",
            )
    st.form_submit_button(
        "Predict",
        type="primary",
        disabled=st.session_state.busy,
        on_click=_start_prediction,
    )

if st.session_state.busy:
    try:
        # The model was trained with the dataset's "Id" column as a feature,
        # so it must be present at prediction time. The UI does not ask for it.
        features = {**values, "Id": 0}
        st.session_state.outcome = ("ok", predict_one(features))
    except Exception as e:
        st.session_state.outcome = ("error", str(e))
    finally:
        st.session_state.busy = False
    # Rerun so the Predict button is rendered enabled again with the answer shown.
    st.rerun()

if st.session_state.outcome is not None:
    kind, payload = st.session_state.outcome
    if kind == "ok":
        st.success(f"Predicted quality score: **{payload['predicted_quality']}**")
        st.caption(f"Raw model output: {payload['raw_prediction']}")
    else:
        st.error(f"Prediction failed: {payload}")
