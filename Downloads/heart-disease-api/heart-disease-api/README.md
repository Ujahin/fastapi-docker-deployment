# Heart Disease Prediction API

FastAPI + scikit-learn, Dockerized, deployable to Render.

## 1. Train the model
Download `heart.csv` from https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset
and place it at `data/heart.csv`. Then (Python 3.11 recommended, to match the Docker image):

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    python train.py

This writes `model/heart_model.joblib`. **Commit it** — the Docker build copies it.

## 2. Run with Docker
    docker-compose build
    docker-compose up
Swagger UI: http://localhost:8000/docs

## 3. Try it
    curl http://localhost:8000/health
    curl http://localhost:8000/info
    curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
      -d '{"age":58,"sex":1,"cp":0,"trestbps":140,"chol":240,"fbs":0,"restecg":1,"thalach":120,"exang":1,"oldpeak":2.0,"slope":1,"ca":2,"thal":3}'

## 4. Deploy on Render
New + > Web Service > connect GitHub repo > Language: **Docker** > Root Directory blank
(Dockerfile at repo root) > Health Check Path: `/health` > Create. Render sets `$PORT`, which the
Dockerfile CMD already honors.
