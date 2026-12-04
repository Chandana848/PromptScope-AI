import json
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from analysis.improvement import improve_prompt
from analysis.weakness_detection import detect_weaknesses
from ml.predict import artifacts_available, predict_prompt
from ml.train_model import train_and_save
from nlp.text_analysis import analyse_text, validate_prompt
from scoring.quality_score import calculate_quality_score
from utils.helpers import build_json_report

st.set_page_config(page_title="PromptScope AI", page_icon="🔎", layout="wide")
st.markdown("<style>.stMetric{background:#f6f8fc;padding:12px;border-radius:8px} .block-container{max-width:1200px}</style>", unsafe_allow_html=True)
SAMPLES = {"Poor — vague": "help me write something better", "Average — basic task": "Explain photosynthesis in simple terms for a class assignment.", "Good — structured": "Act as a Python tutor. Explain recursion to a 14-year-old who knows functions. Use one analogy, an annotated factorial example, and three questions. Format with headings and keep it under 500 words."}

def gauge(score):
    return go.Figure(go.Indicator(mode="gauge+number", value=score, number={"suffix":"/100"}, gauge={"axis":{"range":[0,100]},"bar":{"color":"#4f46e5"},"steps":[{"range":[0,40],"color":"#fee2e2"},{"range":[40,70],"color":"#fef3c7"},{"range":[70,100],"color":"#dcfce7"}]})).update_layout(height=260, margin=dict(l=20,r=20,t=25,b=10))

def run_analysis(prompt):
    text = validate_prompt(prompt)
    score = calculate_quality_score(text)
    result = {"prompt": text, "nlp_statistics": analyse_text(text), "quality": score, "weaknesses": detect_weaknesses(text, score["features"]), "improvement": improve_prompt(text)}
    result["ml_prediction"] = predict_prompt(text)
    improved = result["improvement"]["improved_prompt"]
    result["improved_quality"] = calculate_quality_score(improved) if improved != text else score
    return result

if "history" not in st.session_state: st.session_state.history = []
st.title("PromptScope AI")
st.caption("Explainable prompt evaluation using linguistic heuristics and a small educational TF-IDF classifier. It does not use an external LLM.")
with st.sidebar:
    st.header("Try a sample")
    selected = st.selectbox("Sample prompt", list(SAMPLES))
    if st.button("Load sample"): st.session_state.prompt_box = SAMPLES[selected]
    if st.button("Reset current analysis"):
        st.session_state.pop("result", None)
        st.session_state.prompt_box = ""
        st.rerun()
    if st.button("Clear session history"): st.session_state.history = []

if not artifacts_available():
    with st.spinner("Training the local classifier for first use..."): train_and_save()
prompt = st.text_area("Prompt to evaluate", height=190, key="prompt_box", placeholder="Describe the task, audience, constraints, and desired output format.")
if st.button("Analyze Prompt", type="primary", use_container_width=True):
    try:
        with st.spinner("Analysing linguistic features and evaluating the local model..."):
            st.session_state.result = run_analysis(prompt)
            st.session_state.history.append({"prompt": prompt[:100], "score": st.session_state.result["quality"]["overall_score"], "category": st.session_state.result["ml_prediction"]["label"]})
    except (ValueError, FileNotFoundError) as error: st.error(str(error))

if "result" in st.session_state:
    r = st.session_state.result; q = r["quality"]; stats = r["nlp_statistics"]; pred = r["ml_prediction"]
    left, right = st.columns([1, 1.5]); left.plotly_chart(gauge(q["overall_score"]), use_container_width=True)
    with right:
        st.subheader(q["interpretation"])
        st.metric("ML classification", pred["label"], f"{pred['confidence']:.0%} model confidence")
        st.caption("Classifier confidence reflects this small dataset, not real-world prompt quality certainty.")
        st.write("Category probabilities: " + " · ".join(f"{k}: {v:.0%}" for k,v in pred["probabilities"].items()))
    st.subheader("Dimension scores")
    dims = pd.DataFrame({"Dimension": [x.replace("_", " ").title() for x in q["dimension_scores"]], "Score": list(q["dimension_scores"].values())})
    st.plotly_chart(go.Figure(go.Bar(x=dims.Score, y=dims.Dimension, orientation="h", marker_color="#4f46e5")).update_layout(xaxis_range=[0,100], height=310, margin=dict(l=10,r=10,t=10,b=20)), use_container_width=True)
    st.subheader("Linguistic statistics")
    keys = [("Words", "word_count"), ("Characters", "character_count"), ("Sentences", "sentence_count"), ("Paragraphs", "paragraph_count"), ("Vocabulary diversity", "vocabulary_diversity"), ("Keywords", "keyword_count")]
    cols = st.columns(3)
    for i, (label, key) in enumerate(keys): cols[i % 3].metric(label, stats[key])
    st.caption("Instruction detected: " + (", ".join(stats["instruction_words"]) or "none") + " · Top keywords: " + (", ".join(stats["top_keywords"]) or "none"))
    st.subheader("Weakness analysis")
    if r["weaknesses"]:
        for issue in r["weaknesses"]:
            with st.expander(issue["issue"]): st.write(issue["why_it_matters"]); st.info(issue["recommendation"])
    else: st.success("No major heuristic gaps were detected.")
    st.subheader("Before and after")
    c1, c2 = st.columns(2)
    c1.text_area("Original prompt", r["prompt"], height=220, disabled=True)
    c2.text_area("Improved prompt", r["improvement"]["improved_prompt"], height=220, disabled=True)
    st.write(f"Original score: **{q['overall_score']}/100** · Independently evaluated improved score: **{r['improved_quality']['overall_score']}/100**")
    st.caption("A revised prompt is not guaranteed to score higher; both are evaluated with the same transparent rules.")
    report = build_json_report(r)
    st.download_button("Download JSON report", report, "promptscope_analysis.json", "application/json")
if st.session_state.history:
    with st.expander("Session analysis history"):
        st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)
