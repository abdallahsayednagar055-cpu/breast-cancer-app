"""Data Mining Mini-Project - Breast Cancer Diagnosis
Student: Abdallah Sayed Nagar (240394)

Streamlit page that loads model.joblib (saved by the Kaggle notebook) and predicts
whether a cell nucleus sample is Benign or Malignant.
"""

from base64 import b64encode
from html import escape
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

MODEL_FILE = Path(__file__).with_name("model.joblib")

st.set_page_config(
    page_title="Breast Cancer Diagnosis | Data Mining Mini-Project",
    page_icon="🔬",
    layout="wide",
)

# H&E-inspired palette shared by the result, class probabilities and chart.
INDIGO = "#35265E"
CLASS_COLORS = {"Benign": "#126B64", "Malignant": "#9F2349"}
CLASS_TINTS = {"Benign": "#EAF6F3", "Malignant": "#FCECF1"}

HE_CSS = f"""
<style>
.he-hero {{ position:relative; isolation:isolate; overflow:hidden;
    background:#23173F; color:#fff; border-radius:18px;
    padding:clamp(22px,3.5vw,42px); border:1px solid #58447C; }}
.he-hero::before {{ content:''; position:absolute; inset:0; z-index:-1;
    background:linear-gradient(90deg,#23173F 12%,#30204F 52%,#4B326C 100%); }}
.he-art {{ position:absolute; z-index:-1; right:0; top:0; height:100%; width:55%;
    opacity:.34; background-size:cover; background-position:right center; mask-image:linear-gradient(90deg,transparent,#000 40%); }}
.he-kicker {{ margin:0 0 12px; color:#F6BBD7; text-transform:uppercase;
    letter-spacing:.14em; font-size:.74rem; font-weight:700; }}
.he-hero h1 {{ color:#fff; padding:0; margin:0 0 14px;
    font-size:clamp(1.9rem,4vw,3.3rem); line-height:1.08; letter-spacing:-.035em;
    text-wrap:balance; max-width:16ch; }}
.he-byline {{ display:flex; flex-wrap:wrap; gap:4px 14px; margin:0 0 18px;
    color:#F7EDF9; font-size:.96rem; }}
.he-model {{ display:inline-block; padding:6px 11px; border:1px solid #BFA7DB;
    border-radius:9px; color:#FFF; background:#30204F; font-size:.83rem; }}
.he-model span {{ color:#E8D4F4; margin-right:.35em; }}
.he-callout {{ background:var(--tint); color:var(--class-color);
    border:1px solid var(--class-color); border-left:5px solid var(--class-color);
    padding:12px 15px; border-radius:9px; line-height:1.4; }}
.he-callout strong {{ display:block; font-size:1.12rem; }}
.he-callout small {{ color:#352946; font-size:.92rem; }}
.he-prob {{ margin:7px 0 11px; padding:8px 10px; border-radius:8px; background:var(--tint); }}
.he-prob-row {{ display:flex; gap:.7ch; justify-content:space-between; align-items:baseline;
    flex-wrap:wrap; margin-bottom:5px; color:var(--class-color); font-weight:650; }}
.he-track {{ height:9px; background:#E7DFF0; border-radius:10px; overflow:hidden; }}
.he-fill {{ display:block; background:var(--class-color); width:var(--amount); height:100%; }}
.he-compact-table {{ display:none; }}
[data-testid="stBaseButton-primary"] {{ background:{INDIGO}; color:white; border-color:{INDIGO}; }}
[data-testid="stBaseButton-primary"]:hover {{ background:#4D387A; color:white; border-color:#4D387A; }}
[data-testid="stBaseButton-primary"]:focus-visible {{ outline:3px solid #AF6C9D; outline-offset:2px; }}
/* Native selection markers in the pinned Streamlit release. */
[data-testid="stRadioOption"][data-selected="true"] > div > div:first-child {{
    background-color:{INDIGO} !important; border-color:{INDIGO} !important; }}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {{ color:{INDIGO}; font-weight:650; }}
[data-testid="stTabs"] .react-aria-SelectionIndicator {{ background-color:{INDIGO} !important; }}
@keyframes he-reveal {{
    from {{ opacity:0; transform:translateY(4px); }}
    to {{ opacity:1; transform:translateY(0); }}
}}
@keyframes he-fill {{ from {{ width:0; }} }}
@media (prefers-reduced-motion:no-preference) {{
    .he-callout {{ animation:he-reveal .22s ease-out both; }}
    .he-fill {{ animation:he-fill .38s ease-out both; }}
}}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{ color:#554961; opacity:1; }}
@media (max-width: 650px) {{
    .he-art {{ width:68%; opacity:.19; }}
    .he-hero::before {{ background:linear-gradient(90deg,#23173F 5%,#30204F 100%); }}
    .st-key-he_comparison {{ display:none; }}
    .he-compact-table {{ display:grid; gap:8px; }}
    .he-compact-row {{ border:1px solid #B4A4CA; border-radius:8px; padding:10px;
        background:#FBF8FE; color:#221832; }}
    .he-compact-row[data-selected] {{ background:#EEE8F8; border-color:#735C9A; }}
    .he-compact-row dl {{ display:grid; grid-template-columns:1fr auto; gap:2px 8px;
        margin:5px 0 0; font-size:.86rem; }}
    .he-compact-row dd {{ margin:0; font-weight:600; }}
}}
</style>
"""


def draw_cells():
    # Original, intentionally schematic H&E cell shapes, entirely embedded in the app.
    cells = [(-15, 35, .66, -62), (73, 120, .75, 32), (165, 37, .92, -16),
             (199, 197, 1.06, 33), (271, 123, .51, -76), (310, 25, .76, 21),
             (357, 200, .68, -15), (401, 95, 1.07, -23), (500, 17, .72, 24),
             (504, 170, .91, 37), (560, 82, .61, -30), (616, 203, 1.04, 32)]
    groups = ''.join(f'<g transform="translate({x} {y}) rotate({angle}) scale({size})">'
        '<path d="M-55,-11 C-49,-33 -26,-48 -3,-42 C17,-47 43,-34 50,-12 '
        'C59,12 43,40 16,41 C-8,49 -39,39 -52,20 C-60,9 -62,0 -55,-11Z" '
        'fill="#D988B1" stroke="#F3B5D5" stroke-width="2"/>'
        '<path d="M-42,-13 C-28,-33 -5,-36 12,-32 M20,30 Q39,24 43,7" '
        'fill="none" stroke="#F7C2DC" stroke-width="2" opacity=".64"/>'
        '<path d="M-18,-16 C-3,-22 17,-18 24,-4 C30,7 20,21 6,23 '
        'C-9,26 -24,19 -27,7 C-30,-2 -26,-11 -18,-16Z" '
        'fill="#35265E" stroke="#654383" stroke-width="2"/>'
        '<ellipse cx="5" cy="-2" rx="6" ry="4" fill="#9E6FAF"/>'
        '<circle cx="-11" cy="8" r="2.5" fill="#AB78BB"/>'
        '<circle cx="-37" cy="9" r="3" fill="#B56198"/>'
        '<circle cx="33" cy="-13" r="2.5" fill="#BB649B"/></g>'
        for x, y, size, angle in cells)
    return ('<svg viewBox="0 0 610 212" '
            'preserveAspectRatio="xMaxYMid slice" xmlns="http://www.w3.org/2000/svg">'
            f'{groups}</svg>')


def probability_bar(label, value, color, tint):
    percent = value * 100
    display = escape(pct(value))
    style = f"--class-color:{color};--tint:{tint};--amount:{percent:.6f}%"
    st.html(f'<div class="he-prob" style="{style}"><div class="he-prob-row">'
            f'<span>{escape(label)}</span><strong>{display}</strong></div>'
            f'<div class="he-track" role="meter" aria-label="{escape(label)}" aria-valuemin="0" '
            f'aria-valuemax="100" aria-valuenow="{percent:.6f}" aria-valuetext="{display}">'
            '<span class="he-fill"></span></div></div>')


SUFFIX_LABEL = {"mean": "mean", "se": "standard error", "worst": "worst"}


@st.cache_resource
def load_bundle(path: str):
    return joblib.load(path)


def pretty(name: str) -> str:
    base, _, suffix = name.rpartition("_")
    return f"{base.replace('_', ' ').capitalize()} ({SUFFIX_LABEL.get(suffix, suffix)})"


def pct(p: float) -> str:
    """Readable percentage that does not pretend a 0.99998 is exactly 100%."""
    if p in (0.0, 1.0):
        return f"{p:.0%}"
    if p < 0.001:
        return "<0.1%"
    if p > 0.999:
        return ">99.9%"
    return f"{p:.1%}"


def fmt_for(name: str, ranges: dict) -> str:
    top = ranges[name]["max"]
    if top < 0.1:
        return "%.5f"
    if top < 1:
        return "%.4f"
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

# Model predictions and case explanations
def top_factors(model, row):
    """Rank measurements for this case, using a model-specific explanation."""
    if isinstance(model, Pipeline) and isinstance(model.named_steps["model"], LogisticRegression):
        scaled = model.named_steps["scaler"].transform(row)[0]
        scores = model.named_steps["model"].coef_[0] * scaled
        note = ("Contribution is the effect on malignant log-odds relative to the training mean. "
                "Positive values push toward Malignant; negative values toward Benign.")
        candidates = range(len(FEATURES))
    elif isinstance(model, DecisionTreeClassifier):
        tree = model.tree_
        values = tree.value[:, 0, :]
        prob = values[:, 1] / values.sum(axis=1)
        path = model.decision_path(row).indices
        scores = np.zeros(len(FEATURES))
        candidates = []
        for parent, child in zip(path[:-1], path[1:]):
            i = int(tree.feature[parent])
            scores[i] += (prob[child] - prob[parent]) * 100
            if i not in candidates:
                candidates.append(i)
        note = ("Tree contribution is the change in malignant probability along this case's path "
                "(percentage points). Only measurements used on that path are shown.")
    else:
        # Re-score after replacing one feature at a time by its training mean.
        alternatives = pd.concat([row] * len(FEATURES), ignore_index=True)
        for i, feature in enumerate(FEATURES):
            alternatives.iat[i, i] = RANGES[feature]["mean"]
        scores = (model.predict_proba(row)[0, 1] - model.predict_proba(alternatives)[:, 1]) * 100
        candidates = range(len(FEATURES))
        note = ("KNN contribution is the change in malignant vote share (percentage points) versus "
                "replacing that measurement with its training mean. It is a sensitivity check, "
                "not an additive explanation. A zero means the vote share did not change.")
    top = sorted(candidates, key=lambda i: -abs(scores[i]))[:3]
    return [{"factor": pretty(FEATURES[i]), "your value": float(row.iat[0, i]),
             "contribution": float(scores[i])} for i in top], note


def chart(row: pd.DataFrame):
    x_user = float(row["radius_mean"].iloc[0])
    y_user = float(row["texture_mean"].iloc[0])
    labels = np.array(PLOT["label"])

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=140)
    for value, (name, marker) in enumerate([("Benign", "o"), ("Malignant", "^")]):
        mask = labels == value
        ax.scatter(
            np.array(PLOT["radius_mean"])[mask],
            np.array(PLOT["texture_mean"])[mask],
            s=19, alpha=0.62, color=CLASS_COLORS[name], marker=marker, label=name, edgecolors="none",
        )
    ax.scatter(
        [x_user], [y_user], s=230, marker="X", color=INDIGO,
        edgecolors="white", linewidths=1.4, zorder=5, label="Your case",
    )
    ax.annotate(
        "Your case", (x_user, y_user), textcoords="offset points", xytext=(10, 8),
        fontsize=9, color=INDIGO, fontweight="bold",
    )
    ax.set_xlabel("radius_mean")
    ax.set_ylabel("texture_mean")
    ax.set_title("Where this case sits in the dataset (569 samples)")
    ax.legend(loc="upper right", fontsize=8, frameon=True)
    ax.grid(color="#DCD4E8", alpha=0.55)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def predict_frame(frame: pd.DataFrame, model_name_: str):
    model = MODELS[model_name_]
    pred = model.predict(frame)
    proba = model.predict_proba(frame)
    out = frame.copy()
    out["prediction"] = [CLASSES[int(p)] for p in pred]
    out["confidence"] = proba.max(axis=1)
    out["prob_malignant"] = proba[:, 1]
    return out



# Page sections
def show_sidebar():
    example_buttons = {
        "Load a Benign example": EXAMPLES["Benign"],
        "Load a Malignant example": EXAMPLES["Malignant"],
        "Use mean values": {f: RANGES[f]["mean"] for f in FEATURES},
        "Clear all boxes": dict.fromkeys(FEATURES),
    }.items()
    with st.sidebar:
        st.markdown(f"### {bundle['project']}")
        st.caption(f"Data Mining Mini-Project\n\n**{bundle['student']}**\n\nID: {bundle['student_id']}")
        st.divider()

        st.subheader("Model")
        model_name = st.radio(
            "Choose the model",
            list(MODELS.keys()),
            help="Logistic Regression and KNN use scaled features. The trees use the original measurements.",
        )
        acc = METRICS[model_name]["accuracy"]
        st.caption(f"Test accuracy of the selected model: **{acc:.1%}**")

        st.divider()
        st.subheader("Example cases")
        st.caption("Fill the 30 boxes with a real case from the test set.")
        for label, defaults in example_buttons:
            if st.button(label, width="stretch"):
                for feature, value in defaults.items():
                    st.session_state[f"in_{feature}"] = value
        st.caption("Mean values are training-set averages, not a real case.")

        st.divider()
        st.caption(
            f"Dataset: {bundle['dataset']}\n\n"
            f"569 samples, 30 features, train/test = "
            f"{int((1 - bundle['test_size']) * 100)}/{int(bundle['test_size'] * 100)} "
            f"(random_state={bundle['random_state']})."
        )


    return model_name

def show_header(model_name):
    art = b64encode(draw_cells().encode("utf-8")).decode("ascii")
    st.html(HE_CSS + f'<style>.he-art {{background-image:url("data:image/svg+xml;base64,{art}");}}</style>')
    st.html(f"""
    <header class="he-hero">
        <div class="he-art" aria-hidden="true"></div>
        <p class="he-kicker">Data Mining Mini-Project</p>
        <h1>{escape(bundle['project'])}</h1>
        <p class="he-byline"><strong>{escape(bundle['student'])}</strong>
            <span>ID {escape(str(bundle['student_id']))}</span></p>
        <div class="he-model"><span>Selected model</span> <strong>{escape(model_name)}</strong></div>
    </header>
    """)
    st.warning("Educational demo only, not for medical use.")
    st.caption(
        "Enter the 30 measurements of a cell nucleus sample (fine needle aspirate). "
        "The page shows a model prediction and its estimated probability."
    )

def show_comparison(model_name):
    acc = METRICS[model_name]["accuracy"]

    with st.expander("Model comparison", expanded=True):
        cols = ["train_accuracy", "accuracy", "cv_mean", "cv_std", "recall"]
        table = pd.DataFrame(METRICS).T[cols].astype(float)
        table.index.name = "model"
        table = table.rename(columns={"train_accuracy": "Train acc.", "accuracy": "Test acc.",
                                      "cv_mean": "CV mean", "cv_std": "CV SD", "recall": "Malignant recall"})

        def mark_selected(row):
            style = "background-color: #EEE8F8; color: #281A44; font-weight: 600" if row.name == model_name else ""
            return [style] * len(row)

        def shown_metric(col, value):
            return f"{value * 100:.2f} pp" if col == "CV SD" else f"{value:.2%}"

        with st.container(key="he_comparison"):
            st.dataframe(
                table.style.format({**dict.fromkeys(table.columns, "{:.2%}"),
                                    "CV SD": lambda x: shown_metric("CV SD", x)}).apply(mark_selected, axis=1),
                width="stretch",
            )
        # Same metrics, stacked on narrow screens to avoid scrolling the grid sideways.
        cards = []
        for name, scores in table.iterrows():
            selected = ' data-selected="true"' if name == model_name else ''
            pairs = ''.join(f'<dt>{escape(col)}</dt><dd>{shown_metric(col, value)}</dd>'
                            for col, value in scores.items())
            cards.append(f'<div class="he-compact-row"{selected}><strong>{escape(name)}</strong>'
                         f'<dl>{pairs}</dl></div>')
        st.html('<div class="he-compact-table">' + ''.join(cards) + '</div>')
        st.caption(
            f"Five-fold CV used only the 455 training rows. Test accuracy uses 114 held-out rows. "
            f"Selected model: **{model_name}** ({acc:.1%} test accuracy)."
        )

def read_measurements():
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


    return values, predict_clicked

def show_prediction(values, clicked, model_name):
    if not clicked:
        return
    empty = [pretty(f) for f in FEATURES if values[f] is None]
    negative = [pretty(f) for f in FEATURES if values[f] is not None and (not np.isfinite(values[f]) or values[f] < 0)]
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
        st.error(f"These measurements must be finite and nonnegative: {shown}. Please check the numbers.")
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
            color, tint = CLASS_COLORS[label], CLASS_TINTS[label]
            st.html(f'<div class="he-callout" role="status" '
                    f'style="--class-color:{color};--tint:{tint}">'
                    f'<strong>{escape(label)}</strong>'
                    f'<small>The model predicts a {escape(label.lower())} sample.</small></div>')
            probability_bar("Confidence", confidence, color, tint)
        with prob_col:
            st.markdown("#### Probability of each class")
            for name, prob in [("Malignant", p_malignant), ("Benign", 1 - p_malignant)]:
                probability_bar(name, prob, CLASS_COLORS[name], CLASS_TINTS[name])
            st.caption(f"Model estimates from **{model_name}**, not clinical risk estimates.")

        st.markdown("#### Top 3 factors in this decision")
        factors, note = top_factors(MODELS[model_name], row)
        st.dataframe(pd.DataFrame(factors), hide_index=True, width="stretch")
        st.caption(note)

        st.markdown("#### Your case on the data")
        fig = chart(row)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "The chart shows all 569 samples: blue-green circles are benign and ruby triangles are malignant. "
            "The indigo X is the case you entered."
        )

def show_csv_predictions(model_name):
    st.divider()
    st.subheader("Batch prediction from a CSV file")
    st.caption(
        "The file needs the same 30 columns as the dataset (radius_mean ... fractal_dimension_worst). "
        "Use the supplied sample CSV to try it. Do not upload private patient data."
    )

    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded is None:
        return
    try:
        raw = pd.read_csv(uploaded)
    except Exception:
        st.error("That file could not be read as a CSV. Save it as CSV (comma separated) and try again.")
        raw = None

    if raw is None:
        return
    normalized = raw.rename(columns=lambda col: col.replace(" ", "_"))
    missing_cols = [c for c in FEATURES if c not in normalized.columns]
    if normalized.columns.duplicated().any():
        st.error("Use only one column per measurement (not both space and underscore variants).")
    elif missing_cols:
        shown = ", ".join(missing_cols[:6]) + (" ..." if len(missing_cols) > 6 else "")
        st.error(f"The file is missing {len(missing_cols)} column(s): {shown}")
    elif raw.empty:
        st.error("The file has no rows.")
    else:
        numeric = normalized[FEATURES].apply(pd.to_numeric, errors="coerce")
        invalid = ~np.isfinite(numeric) | (numeric < 0)
        bad_cells = int(invalid.to_numpy().sum())
        usable = numeric.loc[~invalid.any(axis=1)]
        if bad_cells:
            st.warning(
                f"{bad_cells} cell(s) are blank, nonnumeric, infinite, or negative; "
                f"{len(raw) - len(usable)} row(s) were skipped."
            )
        if usable.empty:
            st.error("No row has all 30 numeric measurements, so nothing could be predicted.")
        else:
            scored = predict_frame(usable, model_name)
            out = raw.loc[usable.index].copy()
            prediction_columns = []
            for key in ("prediction", "confidence", "prob_malignant"):
                col = key
                while col in out.columns:
                    col = "model_" + col
                out[col] = scored[key]
                prediction_columns.append(col)
            st.success(f"Predicted {len(out)} row(s) with {model_name}.")

            head = (["id"] if "id" in out.columns else []) + prediction_columns
            preview = head + [c for c in ["radius_mean", "texture_mean", "area_mean"] if c in out.columns]
            st.dataframe(out[preview].head(100), hide_index=True, width="stretch")
            st.caption(
                "Showing the prediction columns and selected measurements. "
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

# Streamlit runs the page from top to bottom after each user interaction.
selected_model = show_sidebar()
show_header(selected_model)
show_comparison(selected_model)
measurements, clicked = read_measurements()
show_prediction(measurements, clicked, selected_model)
show_csv_predictions(selected_model)

st.divider()
st.caption(
    f"{bundle['project']} · {bundle['student']} ({bundle['student_id']}) · "
    f"models saved with joblib · dataset: {bundle['dataset']}"
)
