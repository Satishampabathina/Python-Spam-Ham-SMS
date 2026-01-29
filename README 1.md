This project improves an SMS spam detection system by upgrading the ML model to TF-IDF + Logistic Regression and adding a full MLOps pipeline.

The pipeline trains a new model, evaluates it using F1-score, and compares it against the current production baseline stored in a model registry (production.json). Only if the new model meets or exceeds the baseline performance is it automatically promoted to production and used by the live Flask inference API.

To run:
1. python spam-sms.py   (train + evaluate)
2. python spam.py       (run web app)

Limitation: This pipeline uses local files for model registry instead of cloud-based tools like MLflow.

I used ChatGPT to accelerate debugging, data parsing, and pipeline design. It helped significantly in converting a basic ML project into an MLOps-style system with versioning, evaluation, and promotion logic. Occasionally the assistant made incorrect assumptions about dataset format, which required manual verification. It was most useful for designing the model promotion logic and structuring the MLOps workflow, and least useful when guessing CSV formats.