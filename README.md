# Titanic MLOps Pipeline

An end-to-end pipeline around a small classifier: versioned data, automated retraining, a containerised app and a Kubernetes deployment.

## How it works

1. The Titanic dataset and trained model are tracked with DVC and stored in AWS S3.
2. Each push to `main` runs GitHub Actions, which pulls the data, runs `train.py` and copies the new model to S3.
3. The Streamlit app (`app.py`) downloads the model from S3 at startup and serves predictions.
4. The app runs as a Docker image, deployed to Kubernetes with 2 replicas.

| Path | Purpose |
| --- | --- |
| `train.py` | Preprocesses the data, trains a Random Forest and saves the model |
| `app.py` | Streamlit prediction app |
| `Dockerfile` | Builds the app image (no data, model or credentials inside) |
| `.github/workflows/ml.yml` | Retraining workflow |
| `k8s/` | Kubernetes Deployment and NodePort Service |
| `*.dvc`, `.dvc/config` | DVC pointers and S3 remote |

## Train locally

The S3 bucket is private. Without access to it, download the [Titanic dataset](https://www.kaggle.com/datasets/yasserh/titanic-dataset) and save it as `data/raw/Titanic-Dataset.csv`.

```bash
pip install -r requirements.txt
python train.py
```

This writes `models/model.joblib` and prints the test accuracy.

## Run the app

```bash
streamlit run app.py
```

The app uses `models/model.joblib` if it exists, and otherwise downloads it using `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`.

## Deploy to Minikube

```bash
minikube start --driver=docker
kubectl create secret generic aws-credentials \
  --from-literal=access-key=YOUR_KEY_ID \
  --from-literal=secret-key=YOUR_SECRET
kubectl apply -f k8s/
minikube service titanic-service --url
```
