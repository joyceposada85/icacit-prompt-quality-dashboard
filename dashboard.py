"""
dashboard.py
Dashboard interactivo Streamlit: el usuario pega un prompt de codigo y ve
EN PARALELO:
  - El score real del LLM-as-a-Judge (Gemini API, en vivo)
  - La prediccion del modelo ML tradicional (Random Forest, entrenado offline)

Requiere que ya existan (generados por train_models.py):
  - random_forest_model.joblib
  - tfidf_vectorizer.joblib
  - structural_features.joblib

USO:
  set GEMINI_API_KEY=tu_api_key_aqui   (Windows cmd)
  streamlit run dashboard.py
"""

import os
import re
import json
import time

import numpy as np
import pandas as pd
import streamlit as st
import joblib
from google import genai
from google.genai import types

# ---------------------------------------------------------------------------
# Configuracion de pagina
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="LLM vs ML: Prompt Quality Evaluator",
    page_icon="🧪",
    layout="wide",
)

MODEL_NAME = "gemini-2.5-flash-lite"

JUDGE_SYSTEM_INSTRUCTION = """You are an expert software engineering instructor evaluating \
the quality of prompts that students write to ask an AI coding assistant to generate code.

You must score the prompt on FOUR dimensions, each from 1 (very poor) to 10 (excellent):

1. specificity: How precisely does the prompt describe the exact functionality requested \
(function names, types, expected behavior)?
2. context: How much relevant technical context is provided (programming language, \
framework/library, version, runtime environment)?
3. constraints: How clearly are edge cases, input/output formats, and error-handling \
expectations specified?
4. examples: How helpful and clear are any input/output examples provided (0 if none)?

Respond ONLY with a valid JSON object, no extra text, no markdown fences, in this exact \
format:
{"specificity": <int>, "context": <int>, "constraints": <int>, "examples": <int>}
"""

GENERATE_CONFIG = types.GenerateContentConfig(
    system_instruction=JUDGE_SYSTEM_INSTRUCTION,
    temperature=0.1,
)


# ---------------------------------------------------------------------------
# Carga de modelos (cacheada para no recargar en cada interaccion)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    rf_model = joblib.load("random_forest_model.joblib")
    tfidf = joblib.load("tfidf_vectorizer.joblib")
    structural_features = joblib.load("structural_features.joblib")
    return rf_model, tfidf, structural_features


@st.cache_resource
def load_gemini_client():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return None
    return genai.Client(api_key=api_key)


# ---------------------------------------------------------------------------
# Feature engineering (debe ser IDENTICO a train_models.py)
# ---------------------------------------------------------------------------
def has_code_block(text: str) -> int:
    return int("```" in text or bool(re.search(r"`\w+`", text)))


def count_examples_markers(text: str) -> int:
    return len(re.findall(r"(?i)example", text))


def count_constraint_markers(text: str) -> int:
    markers = ["must", "should", "raise", "error", "edge case", "handle", "if "]
    return sum(text.lower().count(m) for m in markers)


def extract_features(prompt_text, tfidf, structural_features):
    row = {}
    row["length_chars"] = len(prompt_text)
    row["length_words"] = len(prompt_text.split())
    row["n_sentences"] = max(1, len(re.findall(r"[.!?]+", prompt_text)))
    row["avg_sentence_len"] = row["length_words"] / row["n_sentences"]
    row["has_code_block"] = has_code_block(prompt_text)
    row["n_example_markers"] = count_examples_markers(prompt_text)
    row["n_constraint_markers"] = count_constraint_markers(prompt_text)
    row["has_examples_bin"] = int("example" in prompt_text.lower())

    X_structural = np.array([[row[f] for f in structural_features]])
    X_tfidf = tfidf.transform([prompt_text]).toarray()
    X = np.hstack([X_structural, X_tfidf])
    return X


def score_with_gemini(client, prompt_text):
    user_message = f"Evaluate the following prompt:\n\n---\n{prompt_text}\n---"
    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=user_message,
            config=GENERATE_CONFIG,
        )
        raw = response.text.strip()
        raw = re.sub(r"^```(json)?", "", raw).strip()
        raw = re.sub(r"```$", "", raw).strip()
        data = json.loads(raw)
        composite = sum(data[k] for k in ["specificity", "context", "constraints", "examples"]) / 4
        return data, composite, None
    except Exception as e:
        return None, None, str(e)


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.title("🧪 LLM-as-a-Judge vs. Traditional ML: Prompt Quality Evaluator")
st.caption(
    "Case study on code generation prompts — ICACIT 2026. "
    "Compare a real-time Gemini judge score against a Random Forest "
    "model trained to approximate it."
)

try:
    rf_model, tfidf, structural_features = load_artifacts()
except FileNotFoundError:
    st.error(
        "No se encontraron los archivos del modelo (random_forest_model.joblib, "
        "tfidf_vectorizer.joblib, structural_features.joblib). "
        "Corre primero `python train_models.py` en esta misma carpeta."
    )
    st.stop()

client = load_gemini_client()
if client is None:
    st.warning(
        "No se encontro GEMINI_API_KEY en las variables de entorno. "
        "El score de Gemini en vivo no estara disponible, pero la prediccion "
        "del modelo ML si funcionara."
    )

st.divider()

default_prompt = (
    "Please implement a function `sort_and_filter(items: list[int], threshold: int) "
    "-> list[int]` in Python 3.11 that filters out values less than or equal to "
    "`threshold` and sorts the remaining values in descending order.\n\n"
    "Constraints: It must handle an empty list (returning `[]`), a list with "
    "duplicate values (preserving duplicates), and raise a `ValueError` if "
    "`threshold` is not an integer.\n\n"
    "Example:\nInput: items=[3, 9, 1, 9, 4], threshold=3\nOutput: [9, 9, 4]"
)

prompt_text = st.text_area(
    "Paste a code generation prompt to evaluate:",
    value=default_prompt,
    height=200,
)

col1, col2 = st.columns(2)

if st.button("Evaluate prompt", type="primary"):
    if not prompt_text.strip():
        st.error("Please enter a prompt first.")
    else:
        with col1:
            st.subheader("🤖 LLM-as-a-Judge (Gemini, live)")
            if client is None:
                st.info("Gemini API key not configured.")
            else:
                with st.spinner("Calling Gemini API..."):
                    start = time.time()
                    dims, composite, error = score_with_gemini(client, prompt_text)
                    elapsed = time.time() - start
                if dims is None:
                    st.error(f"Gemini call failed: {error}")
                else:
                    st.metric("Composite score", f"{composite:.2f} / 10")
                    st.caption(f"Response time: {elapsed:.2f}s")
                    st.write(pd.DataFrame([dims]).T.rename(columns={0: "score"}))

        with col2:
            st.subheader("⚡ Traditional ML model (Random Forest, instant)")
            with st.spinner("Extracting features and predicting..."):
                start = time.time()
                X = extract_features(prompt_text, tfidf, structural_features)
                ml_score = rf_model.predict(X)[0]
                elapsed = time.time() - start
            st.metric("Predicted score", f"{ml_score:.2f} / 10")
            st.caption(f"Response time: {elapsed:.4f}s (no LLM call needed)")

        st.divider()
        st.caption(
            "This dashboard accompanies the paper *'Approximating LLM-Based Prompt "
            "Quality Evaluation Using Traditional Machine Learning: A Case Study on "
            "Code Generation Prompts'* (ICACIT 2026)."
        )
