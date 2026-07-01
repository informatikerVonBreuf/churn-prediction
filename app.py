from __future__ import annotations

from io import StringIO
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from churn_model.config import DEFAULT_ARTIFACT_PATH  # noqa: E402
from churn_model.predict import load_artifact, predict_dataframe  # noqa: E402


ARTIFACT_PATH = ROOT / DEFAULT_ARTIFACT_PATH


@st.cache_resource
def cached_artifact() -> dict:
    return load_artifact(ARTIFACT_PATH)


def make_single_client_frame() -> pd.DataFrame:
    left, right = st.columns(2)
    with left:
        credit_score = st.slider("Credit score", 300, 900, 650, 1)
        geography = st.selectbox("Pays", ["France", "Germany", "Spain"])
        gender = st.selectbox("Genre", ["Female", "Male"])
        age = st.number_input("Age", min_value=18, max_value=100, value=40, step=1)
        tenure = st.slider("Anciennete", 0, 10, 5, 1)
    with right:
        balance = st.number_input("Solde", min_value=0.0, value=60000.0, step=1000.0)
        products = st.slider("Nombre de produits", 1, 4, 2, 1)
        has_card = st.checkbox("Carte bancaire", value=True)
        active = st.checkbox("Client actif", value=True)
        salary = st.number_input(
            "Salaire estime",
            min_value=0.0,
            value=100000.0,
            step=1000.0,
        )

    return pd.DataFrame(
        [
            {
                "CreditScore": credit_score,
                "Geography": geography,
                "Gender": gender,
                "Age": age,
                "Tenure": tenure,
                "Balance": balance,
                "NumOfProducts": products,
                "HasCrCard": int(has_card),
                "IsActiveMember": int(active),
                "EstimatedSalary": salary,
            }
        ]
    )


def main() -> None:
    st.set_page_config(page_title="Churn Caixa Banco", layout="wide")
    st.title("Prediction du churn client")

    if not ARTIFACT_PATH.exists():
        st.error("Modele non entraine.")
        st.code('python scripts\\train_model.py --data "data\\Caixa Banco.csv"')
        st.stop()

    artifact = cached_artifact()
    threshold = float(artifact.get("threshold", 0.5))

    tab_single, tab_batch = st.tabs(["Client", "CSV"])

    with tab_single:
        client_df = make_single_client_frame()
        if st.button("Predire le risque", type="primary"):
            result = predict_dataframe(client_df, artifact).iloc[0]
            probability = float(result["churn_probability"])
            prediction = int(result["churn_prediction"])

            col_prob, col_threshold, col_priority = st.columns(3)
            col_prob.metric("Probabilite churn", f"{probability:.1%}")
            col_threshold.metric("Seuil", f"{threshold:.2f}")
            col_priority.metric("Priorite", str(result["retention_priority"]))

            if prediction == 1:
                st.warning("Client a traiter en retention.")
            else:
                st.success("Client sous le seuil de churn.")

    with tab_batch:
        uploaded = st.file_uploader("Fichier CSV", type=["csv"])
        if uploaded is not None:
            data = pd.read_csv(uploaded)
            scored = predict_dataframe(data, artifact)
            st.dataframe(scored, use_container_width=True)

            csv_buffer = StringIO()
            scored.to_csv(csv_buffer, index=False)
            st.download_button(
                "Telecharger le scoring",
                data=csv_buffer.getvalue(),
                file_name="scoring_churn.csv",
                mime="text/csv",
            )


if __name__ == "__main__":
    main()

