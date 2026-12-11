"""Data Mining Mini-Project - Breast Cancer Diagnosis
Student: Abdallah Sayed Nagar (240394)

Streamlit page that loads model.joblib (saved by the Kaggle notebook) and predicts
whether a cell nucleus sample is Benign or Malignant.
"""

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.pipeline import Pipeline

MODEL_FILE = Path(__file__).with_name("model.joblib")

st.set_page_config(
    page_title="Breast Cancer Diagnosis | Data Mining Mini-Project",
    page_icon="🔬",
    layout="wide",
)

SUFFIX_LABEL = {"mean": "mean", "se": "standard error", "worst": "worst"}
NICE = {"se": "std error"}


@st.cache_resource
def load_bundle(path: str):
    return joblib.load(path)


def pretty(name: str) -> str:
    base, _, suffix = name.rpartition("_")
    return f"{base.replace('_', ' ').capitalize()} ({SUFFIX_LABEL.get(suffix, suffix)})"


def pct(p: float) -> str:
    """Readable percentage that does not pretend a 0.99998 is exactly 100%."""
    if p < 0.001:
        return "<0.1%"
    if p > 0.999:
        return ">99.9%"
    return f"{p:.1%}"


def fmt_for(name: str, ranges: dict) -> str:
    top = ranges[name]["max"]
    if top < 0.5:
        return "%.5f"
    if top < 100:
        return "%.3f"
    return "%.1f"


def group(names, suffix):
    return [n for n in names if n.endswith("_" + suffix)]


try:
    bundle = load_bundle(str(MODEL_FILE))
except FileNotFoundError:
    st.error(
        "model.joblib was not found next to app.py. Run the notebook first, then put "
        "model.joblib in the same folder as app.py."
    )
    st.stop()
except Exception as exc:  # a model saved by a much older scikit-learn
    st.error(f"Could not load model.joblib: {exc}")
    st.stop()

FEATURES = bundle["features"]
CLASSES = bundle["classes"]
RANGES = bundle["ranges"]
METRICS = bundle["metrics"]
MODELS = bundle["models"]
EXAMPLES = bundle["examples"]
PLOT = bundle["plot"]

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown(f"### {bundle['project']}")
    st.caption(f"Data Mining Mini-Project\n\n**{bundle['student']}**\n\nID: {bundle['student_id']}")
    st.divider()

    st.subheader("Model")
    model_name = st.radio(
        "Choose the model",
        list(MODELS.keys()),
        help="Logistic Regression uses scaled features, the Decision Tree does not.",
    )
    acc = METRICS[model_name]["accuracy"]
    st.caption(f"Test accuracy of the selected model: **{acc:.1%}**")

    st.divider()
    st.subheader("Example cases")
    st.caption("Fill the 30 boxes with a real case from the test set.")
    if st.button("Load a Benign example", width="stretch"):
        for feat, value in EXAMPLES["Benign"].items():
            st.session_state[f"in_{feat}"] = float(value)
    if st.button("Load a Malignant example", width="stretch"):
        for feat, value in EXAMPLES["Malignant"].items():
            st.session_state[f"in_{feat}"] = float(value)
    if st.button("Clear all boxes", width="stretch"):
        for feat in FEATURES:
            st.session_state[f"in_{feat}"] = None

    st.divider()
    st.caption(
        f"Dataset: {bundle['dataset']}\n\n"
        f"569 samples, 30 features, train/test = "
        f"{int((1 - bundle['test_size']) * 100)}/{int(bundle['test_size'] * 100)} "
        f"(random_state={bundle['random_state']})."
    )

# ---------------------------------------------------------------- header
st.title(f"{bundle['project']}")
st.markdown(
    f"**Data Mining Mini-Project** &nbsp;|&nbsp; **{bundle['student']}** &nbsp;|&nbsp; "
    f"ID {bundle['student_id']} &nbsp;|&nbsp; Model: **{model_name}**"
)
st.caption(
    "Enter the 30 measurements of a cell nucleus sample (fine needle aspirate). "
    "The page predicts Benign or Malignant and shows how confident the model is."
)

# ---------------------------------------------------------------- comparison table
with st.expander("Model comparison (2 models)", expanded=True):
    cols = [c for c in ["train_accuracy", "accuracy", "precision", "recall"] if c in pd.DataFrame(METRICS).T.columns]
    table = pd.DataFrame(METRICS).T[cols].astype(float)
    table.index.name = "model"
    table = table.rename(columns={"train_accuracy": "train acc.", "accuracy": "test acc."})
    def mark_selected(row):
        style = "background-color: #e8f5e9; font-weight: 600" if row.name == model_name else ""
        return [style] * len(row)

    st.dataframe(
        table.style.format("{:.2%}").apply(mark_selected, axis=1),
        width="stretch",
    )
    st.caption(
        f"Both models were trained on the same 455 rows and scored on the same 114 test rows. "
        f"Selected model: **{model_name}** ({acc:.1%} test accuracy)."
    )

# ---------------------------------------------------------------- input boxes
st.subheader("Patient measurements")
tabs = st.tabs(["Mean values", "Standard error", "Worst values"])
values = {}

for tab, suffix in zip(tabs, ["mean", "se", "worst"]):
    with tab:
        cols = st.columns(3)
        for i, feat in enumerate(group(FEATURES, suffix)):
            with cols[i % 3]:
                values[feat] = st.number_input(
                    pretty(feat),
                    value=None,
                    step=None,
                    format=fmt_for(feat, RANGES),
                    key=f"in_{feat}",
                    placeholder=f"e.g. {RANGES[feat]['mean']:.4g}",
                )

left, right = st.columns([1, 3])
with left:
    predict_clicked = st.button("Predict", type="primary", width="stretch")
with right:
    st.caption(
        "Every box must be filled. Values far outside the range seen in training are "
        "accepted but flagged, because the model is less reliable there."
    )

# ---------------------------------------------------------------- helpers
def top_factors(model_name_: str, row: pd.DataFrame):
    """The 3 features that moved this single prediction the most."""
    model = MODELS[model_name_]
    if isinstance(model, Pipeline):
        scaler = model.named_steps["scaler"]
        lr = model.named_steps["model"]
        scaled = scaler.transform(row)[0]
        contribution = lr.coef_[0] * scaled          # positive = pushes toward Malignant
        order = np.argsort(-np.abs(contribution))[:3]
        return [
            (FEATURES[i], float(row.iloc[0, i]), float(contribution[i]), "push toward Malignant")
            for i in order
        ]

    path = model.decision_path(row).indices
    used = [int(f) for f in model.tree_.feature[path] if f >= 0]
    importance = model.feature_importances_
    ranked = sorted(dict.fromkeys(used), key=lambda i: -importance[i])
    for i in np.argsort(-importance):
        if len(ranked) >= 3:
            break
        if int(i) not in ranked:
            ranked.append(int(i))
    return [
        (FEATURES[i], float(row.iloc[0, i]), float(importance[i]), "importance in this tree")
        for i in ranked[:3]
    ]


def chart(row: pd.DataFrame):
    x_user = float(row["radius_mean"].iloc[0])
    y_user = float(row["texture_mean"].iloc[0])
    labels = np.array(PLOT["label"])

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=140)
    for value, name, color in [(0, "Benign", "#2e7d32"), (1, "Malignant", "#c62828")]:
        mask = labels == value
        ax.scatter(
            np.array(PLOT["radius_mean"])[mask],
            np.array(PLOT["texture_mean"])[mask],
            s=14, alpha=0.45, color=color, label=f"{name} (training data)", edgecolors="none",
        )
    ax.scatter(
        [x_user], [y_user], s=230, marker="X", color="#1565c0",
        edgecolors="white", linewidths=1.4, zorder=5, label="Your case",
    )
    ax.annotate(
        "Your case", (x_user, y_user), textcoords="offset points", xytext=(10, 8),
        fontsize=9, color="#0d47a1", fontweight="bold",
    )
    ax.set_xlabel("radius_mean")
    ax.set_ylabel("texture_mean")
    ax.set_title("Where this case sits in the dataset (569 samples)")
    ax.legend(loc="upper right", fontsize=8, frameon=True)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def predict_frame(frame: pd.DataFrame, model_name_: str):
    model = MODELS[model_name_]
    pred = model.predict(frame)
    proba = model.predict_proba(frame)
    out = frame.copy()
    out["prediction"] = [CLASSES[int(p)] for p in pred]
    out["confidence"] = proba.max(axis=1).round(4)
    out["prob_malignant"] = proba[:, 1].round(4)
    return out


# ---------------------------------------------------------------- prediction
if predict_clicked:
    empty = [pretty(f) for f in FEATURES if values[f] is None]
    negative = [pretty(f) for f in FEATURES if values[f] is not None and values[f] < 0]
    outside = [
        pretty(f)
        for f in FEATURES
        if values[f] is not None and not (RANGES[f]["min"] <= values[f] <= RANGES[f]["max"])
    ]

    if empty:
        shown = ", ".join(empty[:6]) + (" ..." if len(empty) > 6 else "")
        st.error(
            f"{len(empty)} box(es) are empty: {shown}. "
            "Fill every measurement (or load an example case from the sidebar) and press Predict again."
        )
    elif negative:
        shown = ", ".join(negative[:6]) + (" ..." if len(negative) > 6 else "")
        st.error(f"These measurements cannot be negative: {shown}. Please check the numbers.")
    else:
        row = pd.DataFrame([{f: float(values[f]) for f in FEATURES}], columns=FEATURES)

        if outside:
            shown = ", ".join(outside[:5]) + (" ..." if len(outside) > 5 else "")
            st.warning(
                f"{len(outside)} value(s) are outside the range seen in training ({shown}). "
                "The prediction is still shown, but treat it as less reliable."
            )

        result = predict_frame(row, model_name).iloc[0]
        label = result["prediction"]
        confidence = float(result["confidence"])
        p_malignant = float(result["prob_malignant"])

        st.divider()
        res_col, prob_col = st.columns([1, 1])
        with res_col:
            st.markdown("#### Result")
            if label == "Malignant":
                st.error(f"**Malignant** — the model predicts a malignant sample.")
            else:
                st.success(f"**Benign** — the model predicts a benign sample.")
            st.metric("Confidence", pct(confidence))
            st.progress(confidence)
        with prob_col:
            st.markdown("#### Probability of each class")
            st.write(f"Malignant: **{pct(p_malignant)}**")
            st.progress(p_malignant)
            st.write(f"Benign: **{pct(1 - p_malignant)}**")
            st.progress(1 - p_malignant)
            st.caption(f"Probabilities from **{model_name}** on this single case.")

        st.markdown("#### Top 3 factors in this decision")
        factors = top_factors(model_name, row)
        if isinstance(MODELS[model_name], Pipeline):
            effect_name = "effect (positive = toward Malignant)"
            note = (
                "Logistic Regression: the effect is the signed push of that measurement on this "
                "case. Positive values push the answer toward Malignant, negative values toward Benign."
            )
        else:
            effect_name = "importance in this tree"
            note = (
                "Decision Tree: the effect is how much the tree relies on that measurement, counting "
                "only the measurements it actually used on the path taken for this case."
            )
        st.dataframe(
            pd.DataFrame(
                [{"factor": pretty(f), "your value": v, effect_name: e} for f, v, e, _ in factors]
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(note)

        st.markdown("#### Your case on the data")
        st.pyplot(chart(row))
        st.caption(
            "Each dot is one of the 569 samples in the dataset, coloured by the real diagnosis. "
            "The blue X is the case you entered."
        )

# ---------------------------------------------------------------- CSV batch
st.divider()
st.subheader("Batch prediction from a CSV file")
st.caption(
    "The file needs the same 30 columns as the dataset (radius_mean ... fractal_dimension_worst). "
    "An extra id column is fine and is kept in the results."
)

uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
if uploaded is not None:
    try:
        raw = pd.read_csv(uploaded)
    except Exception:
        st.error("That file could not be read as a CSV. Save it as CSV (comma separated) and try again.")
        raw = None

    if raw is not None:
        missing_cols = [c for c in FEATURES if c not in raw.columns]
        if missing_cols:
            shown = ", ".join(missing_cols[:6]) + (" ..." if len(missing_cols) > 6 else "")
            st.error(f"The file is missing {len(missing_cols)} column(s): {shown}")
        elif raw.empty:
            st.error("The file has no rows.")
        else:
            numeric = raw[FEATURES].apply(pd.to_numeric, errors="coerce")
            bad_cells = int(numeric.isna().sum().sum())
            usable = numeric.dropna()
            if bad_cells:
                st.warning(
                    f"{bad_cells} cell(s) are empty or not numbers; "
                    f"{len(raw) - len(usable)} row(s) were skipped."
                )
            if usable.empty:
                st.error("No row has all 30 numeric measurements, so nothing could be predicted.")
            else:
                out = predict_frame(usable, model_name)
                if "id" in raw.columns:
                    out.insert(0, "id", raw.loc[usable.index, "id"].values)
                st.success(f"Predicted {len(out)} row(s) with {model_name}.")

                head = [c for c in ["id", "prediction", "confidence", "prob_malignant"] if c in out.columns]
                preview = head + [c for c in ["radius_mean", "texture_mean", "area_mean"] if c in out.columns]
                st.dataframe(out[preview].head(100), hide_index=True, width="stretch")
                st.caption(
                    "Showing the prediction columns and 3 of the 30 measurements. "
                    "The downloaded CSV has every column of the file you uploaded plus prediction, "
                    "confidence and prob_malignant."
                )
                st.download_button(
                    "Download the results as CSV",
                    out.to_csv(index=False).encode("utf-8"),
                    file_name="predictions.csv",
                    mime="text/csv",
                    type="primary",
                )

st.divider()
st.caption(
    f"{bundle['project']} · {bundle['student']} ({bundle['student_id']}) · "
    f"models saved with joblib · dataset: {bundle['dataset']}"
)
