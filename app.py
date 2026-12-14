import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from utils import clean_text, combine_fields

st.set_page_config(page_title="Fake Job Posting Detector", page_icon="🕵️", layout="wide")


@st.cache_resource
def load_artifacts():
    art = joblib.load("model.joblib")
    return art["vectorizer"], art["model"]


@st.cache_data
def load_metrics():
    with open("metrics.json") as f:
        return json.load(f)


vec, model = load_artifacts()
metrics = load_metrics()
feature_names = np.array(vec.get_feature_names_out())
coefs = model.coef_[0]

EXAMPLES = {
    "Suspicious posting": dict(
        title="Work From Home - Earn $5000/week, No Experience Needed!",
        company="",
        description="Immediate hiring! Just send your bank details to get started today. Urgent, limited positions available. Earn money fast from home.",
        requirements="No experience required. Must be 18+.",
        benefits="Flexible hours, unlimited earning potential",
    ),
    "Legitimate posting": dict(
        title="Senior Backend Engineer",
        company="We are a 200-person fintech company based in Bangalore, founded in 2015, building payment infrastructure for small businesses.",
        description="We are looking for a backend engineer with 5+ years of experience in Python and distributed systems to join our payments team and own services end to end.",
        requirements="5+ years experience, strong knowledge of Python, SQL, and system design. B.Tech in CS or related field.",
        benefits="Health insurance, stock options, hybrid work policy",
    ),
}

for key in ["title", "company", "description", "requirements", "benefits"]:
    st.session_state.setdefault(key, "")


def load_example(name):
    for k, v in EXAMPLES[name].items():
        st.session_state[k] = v


st.title("🕵️ Fake Job Posting Detector")
st.caption("Paste a job posting and a machine learning model (TF-IDF + Logistic Regression) estimates whether it is fraudulent.")

tab_detect, tab_model, tab_about = st.tabs(["🔍 Detect", "📊 Model performance", "ℹ️ How it works"])

# ---------------- DETECT ----------------
with tab_detect:
    c1, c2, _ = st.columns([1, 1, 4])
    c1.button("Try suspicious example", on_click=load_example, args=("Suspicious posting",))
    c2.button("Try legitimate example", on_click=load_example, args=("Legitimate posting",))

    left, right = st.columns([3, 2], gap="large")

    with left:
        st.text_input("Job title", key="title")
        st.text_area("Company profile", key="company", height=90)
        st.text_area("Job description", key="description", height=160)
        st.text_area("Requirements", key="requirements", height=90)
        st.text_area("Benefits", key="benefits", height=70)
        analyze = st.button("Analyze posting", type="primary")

    with right:
        st.subheader("Result")
        if analyze:
            raw = combine_fields(st.session_state.title, st.session_state.company,
                                 st.session_state.description, st.session_state.requirements,
                                 st.session_state.benefits)
            cleaned = clean_text(raw)
            if len(cleaned.split()) < 5:
                st.warning("Please enter more text (at least a few words) for a meaningful prediction.")
            else:
                x = vec.transform([cleaned])
                p_fraud = float(model.predict_proba(x)[0][1])
                if p_fraud >= 0.5:
                    st.error(f"🚩 Likely FRAUDULENT  ({p_fraud:.1%} fraud probability)")
                else:
                    st.success(f"✅ Likely LEGITIMATE  ({1 - p_fraud:.1%} confidence)")
                st.progress(min(max(p_fraud, 0.0), 1.0), text=f"Fraud probability: {p_fraud:.1%}")

                # Explain: contribution of each word present in this posting
                contrib = x.multiply(coefs).toarray()[0]
                idx = np.argsort(contrib)
                top_fraud = [(feature_names[i], contrib[i]) for i in idx[::-1][:8] if contrib[i] > 0]
                top_legit = [(feature_names[i], contrib[i]) for i in idx[:8] if contrib[i] < 0]

                st.markdown("**Words pushing toward fraud**")
                if top_fraud:
                    st.dataframe(pd.DataFrame(top_fraud, columns=["Word / phrase", "Influence"]),
                                 hide_index=True, width="stretch")
                else:
                    st.caption("None found.")
                st.markdown("**Words pushing toward legitimate**")
                if top_legit:
                    st.dataframe(pd.DataFrame(top_legit, columns=["Word / phrase", "Influence"]),
                                 hide_index=True, width="stretch")
                else:
                    st.caption("None found.")
                st.caption("This is a statistical estimate, not proof. Always verify employers independently.")
        else:
            st.info("Fill in the posting (or load an example) and click **Analyze posting**.")

# ---------------- MODEL ----------------
with tab_model:
    st.subheader("Held-out test set results")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy", f"{metrics['accuracy']:.1%}")
    m2.metric("Precision (fraud)", f"{metrics['precision']:.1%}")
    m3.metric("Recall (fraud)", f"{metrics['recall']:.1%}")
    m4.metric("F1-score", f"{metrics['f1']:.1%}")
    m5.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")

    cm = metrics["confusion"]
    cm_df = pd.DataFrame(
        [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
        index=["Actual: Legitimate", "Actual: Fraudulent"],
        columns=["Predicted: Legitimate", "Predicted: Fraudulent"])
    st.markdown("**Confusion matrix**")
    st.dataframe(cm_df, width="stretch")
    st.caption(f"Trained on {metrics['n_train']:,} postings, tested on {metrics['n_test']:,}. "
               "Only ~5% of postings are fraudulent, so accuracy alone is misleading; recall and F1 on the fraud class matter more.")

    st.subheader("Most predictive words")
    a, b = st.columns(2)
    top_f = np.argsort(coefs)[::-1][:15]
    top_l = np.argsort(coefs)[:15]
    a.markdown("**Toward fraudulent**")
    a.dataframe(pd.DataFrame({"Word / phrase": feature_names[top_f], "Weight": coefs[top_f].round(2)}),
                hide_index=True, width="stretch")
    b.markdown("**Toward legitimate**")
    b.dataframe(pd.DataFrame({"Word / phrase": feature_names[top_l], "Weight": coefs[top_l].round(2)}),
                hide_index=True, width="stretch")

# ---------------- ABOUT ----------------
with tab_about:
    st.markdown(f"""
### Pipeline
1. **Data:** 17,880 job postings (EMSCAD / Kaggle "Real or Fake Job Posting Prediction"), ~4.8% fraudulent.
2. **Preprocessing:** title, company profile, description, requirements and benefits are merged; text is lowercased and stripped of URLs, HTML, punctuation and stopwords.
3. **Features:** TF-IDF with unigrams + bigrams (top 5,000 terms).
4. **Model:** Logistic Regression with balanced class weights, tuned with 5-fold GridSearchCV (best C = {metrics['best_C']}).
5. **Comparison:** Naive Bayes, Linear SVM and Random Forest were also evaluated during development.

### Limitations
- **Concept drift:** scammers change their wording, so the model needs periodic retraining.
- **Text-only:** it does not verify employers, domains or posting history.
- **False positives:** about {metrics['confusion']['fp']} legitimate postings were flagged in the test set, so flagged posts should go to human review.
- **Language:** trained mostly on English postings.
- **Adversarial:** a deliberate scammer could avoid trigger words.

Built by **Bhavesh Vijay Verma** · AI & ML Internship project.
""")
