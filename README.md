FastAPI ML & LLM Inference on Kubernetes

This repository contains a production-style MLOps project where both Machine Learning (ML) and Large Language Model (LLM) services are:

Trained / prepared locally

Served via FastAPI

Containerized using Docker

Deployed on Kubernetes (Minikube)

Persisting results into PostgreSQL

The project reflects real-world ML/LLM deployment challenges and solutions, not a toy setup.

🧠 Project Architecture
                    ┌──────────────────────────────┐
                    │        Local Machine          │
                    │                              │
                    │  ML Training (scikit-learn)  │
                    │  └── train_iris.py           │
                    │                              │
                    │  Trained Models              │
                    │  └── saved_models_ml/*.pkl  │
                    └───────────────┬──────────────┘
                                    │
                         Docker Build (Inference)
                                    │
        ┌───────────────────────────▼───────────────────────────┐
        │                      Docker Images                     │
        │                                                       │
        │   ml-api (FastAPI)          llm-api (FastAPI)         │
        │   ├── /health               ├── /health               │
        │   ├── /prediction/iris      ├── /product-review       │
        │   └── scikit-learn model    └── LLM (LangChain)       │
        └───────────────┬───────────────────┬──────────────────┘
                        │                   │
                 Kubernetes (Minikube Cluster)
                        │
        ┌───────────────▼──────────────────────────────────────┐
        │                    Kubernetes                        │
        │                                                      │
        │  Deployments:                                        │
        │   - ml-api                                          │
        │   - llm-api                                         │
        │                                                      │
        │  Services (NodePort):                                 │
        │   - ml-api :8000                                     │
        │   - llm-api :8000                                    │
        │                                                      │
        │  PostgreSQL (Stateful Service)                        │
        │   - Stores predictions & LLM results                 │
        └──────────────────────────────────────────────────────┘

#####################################################################
.
├── main_ml.py                # FastAPI ML app
├── main_llm.py               # FastAPI LLM app
├── routers/
│   ├── iris.py               # ML endpoint
│   └── llm.py                # LLM endpoint
├── models.py                 # SQLModel & Pydantic schemas
├── database.py               # DB connection & session
├── train_iris.py             # Local ML training
├── saved_models_ml/          # Trained ML models (.pkl)
├── requirements-ml.txt       # ML API dependencies
├── requirements-llm.txt      # LLM API dependencies
├── Dockerfile.ml             # ML API Dockerfile
├── Dockerfile.llm            # LLM API Dockerfile
├── yaml/                     # Kubernetes manifests
└── README.md
#####################################################################

ML Model Training (Local Only)

ML models are trained locally, not inside Docker (best practice).

python train_iris.py

🐳 Docker Build (Minikube)
Use Minikube Docker daemon
eval $(minikube docker-env)

Build ML API
docker build --no-cache -t ml-api:v3 -f Dockerfile.ml .

Build LLM API
docker build --no-cache -t llm-api:v1 -f Dockerfile.llm .

☸️ Kubernetes Deployment
Apply all manifests
kubectl apply -f yaml/

Verify pods
kubectl get pods -n mlops

🔌 Access Services
Port-forward ML API
kubectl port-forward -n mlops svc/ml-api 8001:8000

Port-forward LLM API
kubectl port-forward -n mlops svc/llm-api 8002:8000

❤️ Health Checks
curl http://localhost:8001/health
curl http://localhost:8002/health


Response:

{"status": "ok"}

🔮 ML Prediction API
curl -X POST http://localhost:8001/prediction/iris \
  -H "Content-Type: application/json" \
  -d '{
    "SepalLengthCm": 5.1,
    "SepalWidthCm": 3.5,
    "PetalLengthCm": 1.4,
    "PetalWidthCm": 0.2
  }'


Response:

{
  "prediction": 0,
  "confidence": 1.0,
  "db_record_id": 1
}

🤖 LLM API Example
curl -X POST http://localhost:8002/product-review \
  -H "Content-Type: application/json" \
  -d '{
    "product": "Wireless Headphones",
    "review": "Great sound quality but battery life is short."
  }'

🗄️ Database Access
kubectl exec -it -n mlops postgres-5bbdc6bcfb-4bfmg -- \
psql -U train -d traindb

\dt
SELECT * FROM iris;

🛡️ Key Engineering Decisions

Models trained outside containers

Lightweight inference images

Lazy model loading

Explicit NumPy → Python casting

Kubernetes readiness & liveness probes

Stateful DB, stateless APIs