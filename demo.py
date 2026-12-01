"""Streamlit demo for a trained ThermaFusion checkpoint."""
import io
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

from data import CLASSES, corrupt, crops, frames
from predict_refined import Predictor


@st.cache_resource
def load_model(path, device):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    return Predictor(path, device)


@st.cache_data
def demo_rows(root):
    images = frames(root, "test")
    if len(images) <= 24:
        return crops(images)
    candidates = crops(images[::8])
    return [row for label in range(len(CLASSES))
            for row in [r for r in candidates if r[-1] == label][:6]]


def preview(path, box, sensor, effect, severity):
    if effect == "missing":
        return None, None
    with Image.open(path) as source:
        image = source.convert(("RGB", "L")[sensor]).crop(box)
    raw = np.asarray(image, dtype=np.float32) / 255
    degraded = corrupt(raw, effect, severity, np.random.default_rng(42 + sensor))
    # Keep original input bytes so Predictor applies each degradation exactly once.
    encoded = io.BytesIO()
    image.save(encoded, format="PNG")
    encoded.seek(0)
    display = np.rint(255 * degraded).astype(np.uint8)
    return encoded, (np.asarray(image), display)


st.set_page_config(page_title="ThermaFusion", layout="wide")
st.title("ThermaFusion")
dataset = Path(st.sidebar.text_input("Dataset folder", "data/PST900_RGBT_Dataset"))
checkpoint = Path(st.sidebar.text_input("Checkpoint", "checkpoints/refined.pt"))
if not (dataset / "test" / "rgb").is_dir() or not checkpoint.is_file():
    st.info("Set the PST900 dataset and trained checkpoint paths in the sidebar.")
    st.stop()
device = "mps" if torch.backends.mps.is_available() else "cpu"
model = load_model(checkpoint, device)
rows = demo_rows(dataset)
index = st.selectbox("Object crop", range(len(rows)),
                     format_func=lambda i: f"{CLASSES[rows[i][-1]]} · {rows[i][0].stem}")
rgb, thermal, box, label = rows[index]
summary = st.container()
settings = ((None, "dark", "blur", "motion", "noise", "missing"),
            (None, "flat", "noise", "stripes", "missing"))
effects, paths, levels, sensor_panels = [], [], [], []
for i, (column, path, name) in enumerate(zip(st.columns(2), (rgb, thermal), ("RGB", "Thermal"))):
    with column:
        effect = st.selectbox(f"{name} degradation", settings[i],
                              format_func=lambda value: value or "Clean")
        severity = st.slider(f"{name} severity", 1, 3, 2, disabled=effect in (None, "missing"))
        levels.append(severity)
        encoded, pictures = preview(path, box, i, effect, severity)
        effects.append(effect)
        paths.append(encoded)
        if pictures is not None:
            st.image(list(pictures), caption=["Original crop", "Input"], width=175)
        else:
            with Image.open(path) as source:
                original = source.convert(("RGB", "L")[i]).crop(box)
            st.image(original, caption="Original crop", width=175)
        sensor_panels.append(st.container())
result = model.predict(paths, effects, levels, show_bands=True)
for panel, name, details, weight in zip(
    sensor_panels, ("RGB", "Thermal"), result["sensors"], result["weights"]
):
    if details is None:
        panel.metric(f"{name} camera prediction", "Unavailable")
        panel.caption("This camera contributes 0% to the final result.")
    else:
        scores = details["probabilities"]
        best = max(scores, key=scores.__getitem__)
        panel.metric(f"{name} camera prediction", best)
        panel.caption(f"Model score: {scores[best]:.1%} · Share of final result: {weight:.1%}")

with summary:
    if result["status"] == "no_input":
        st.warning("No prediction. Both cameras are unavailable.")
    else:
        adaptive = result["probabilities"]
        top = max(adaptive, key=adaptive.__getitem__)
        st.subheader(f"Final prediction: {top}")
        st.write(f"Model score: **{adaptive[top]:.1%}** · Dataset label: **{CLASSES[label]}**")
        available = [name for name, details in zip(("RGB", "thermal"), result["sensors"]) if details]
        if len(available) == 1:
            st.caption(f"The final prediction uses only the {available[0]} camera.")
        else:
            st.caption("The final prediction combines both cameras’ scores.")
        if result["status"] == "low_reliability":
            st.warning("The available camera inputs have low estimated reliability.")

if result["status"] == "no_input":
    st.stop()
fixed = result["fixed_probabilities"]
with st.expander("Scores by class"):
    st.table([
        {"Class": name, "Adaptive": f"{adaptive[name]:.1%}", "Fixed": f"{fixed[name]:.1%}"}
        for name in sorted(adaptive, key=adaptive.__getitem__, reverse=True)
    ])
with st.expander("Sensor diagnostics"):
    for column, name, details in zip(st.columns(2), ("RGB", "Thermal"), result["sensors"]):
        column.markdown(f"**{name}**")
        if details:
            column.json(details)
        else:
            column.caption("Sensor unavailable")
bands = result["thermal_bands"]
if bands is not None:
    scaled = [(band - band.min()) / max(1e-6, float(np.ptp(band))) for band in bands]
    st.image(scaled, caption=["Approximation", "X detail", "Y detail", "Diagonal"], width=130)
