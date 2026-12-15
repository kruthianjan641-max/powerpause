import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from schema import CATEGORY, ID, NUMERIC
from scoring import score
ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "artifacts/model.joblib"
METRICS = ROOT / "artifacts/metrics.json"
SAMPLE = ROOT / "data/sample_batch.csv"
@st.cache_resource
def load_model(path, version):
  return joblib.load(path)
@st.cache_data
def load_metrics(path, version):
  return json.loads(path.read_text())
@st.cache_data
def load_sample(path, version):
   return pd.read_csv(path, dtype={ID: "string"})
from policy import LIMIT, rank
st.set_page_config(page_title="PowerPause", layout="wide")
st.title("PowerPause")
st.caption("Spot equipment left on after hours")
if not all(path.exists() for path in (MODEL, METRICS, SAMPLE)):
   st.error("Run generate_data.py and train_model.py before starting the app.")
   st.stop()
model = load_model(MODEL, MODEL.stat().st_mtime_ns)
metrics = load_metrics(METRICS, METRICS.stat().st_mtime_ns)
cutoff = metrics["cutoff"]
single, batch, evaluation = st.tabs(["Single device", "Nightly queue", "Evaluation"])

with single:
   with st.form("device"):
     row = {ID: st.text_input("Equipment ID", "EQ-DEMO")}
     for column, (label, lo, hi, default) in NUMERIC.items():
        row[column] = st.number_input(label, lo, hi, default)
     for column, choices in CATEGORY.items():
      row[column] = st.selectbox(column.replace("_", " ").title(), choices)
     submitted = st.form_submit_button("Score device")
     if submitted:
      try:
          risk = score(pd.DataFrame([row]), model)["risk"].iat[0]
          st.metric("Model risk score", f"{risk:.1%}")
          st.write("Eligible for review" if risk >= cutoff else "Below cutoff")
          st.caption("Nightly rank determines whether a slot is available.")
      except ValueError as exc:
         st.error(str(exc))

with batch:
  st.write(f"Use one night per file. The queue holds up to {LIMIT} devices.")
  upload = st.file_uploader("Upload equipment CSV", type="csv")
  use_sample = st.checkbox("Score the built-in batch", value=True)
  if upload is not None or use_sample:
    try:
      frame = (pd.read_csv(upload, dtype={ID: "string"})
                if upload is not None else
                  load_sample(SAMPLE, SAMPLE.stat().st_mtime_ns))
      queue = rank(score(frame, model), cutoff)
      st.metric("Devices queued", len(queue))
      st.dataframe(queue, hide_index=True)
      st.download_button("Download inspection queue",
                          queue.to_csv(index=False), "inspection_queue.csv",
                            "text/csv")
    except (ValueError, UnicodeError) as exc:
      st.error(str(exc))

with evaluation:
  st.write(f"Selected model: {metrics['model']} | Cutoff: {cutoff:.2f}")
  st.metric("Holdout average precision", f"{metrics['test_ap']:.3f}")
  st.dataframe(pd.DataFrame({
     "Selected cutoff": metrics["selected_policy"],
       "Cutoff 0.50": metrics["fixed_0_50_policy"],
         }).round(3))
