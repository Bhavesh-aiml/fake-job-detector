# Fake Job Posting Detector

Streamlit app that classifies a job posting as fraudulent or legitimate using TF-IDF + Logistic Regression
(trained on the EMSCAD / Kaggle "Real or Fake Job Posting Prediction" dataset).

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Retrain (optional)
Place `fake_job_postings.csv` in this folder and run `python train_model.py`.

Built by Bhavesh Vijay Verma - AI & ML Internship project.
