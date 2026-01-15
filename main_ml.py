from fastapi import FastAPI
from database import create_db_and_tables
from routers import iris, advertising, tensorflow_fastapi

# 🔑 Ingress için root_path EKLENDİ
app = FastAPI(
    title="ML API"
)

@app.on_event("startup")
def startup():
    create_db_and_tables()

# 🔑 Health endpoint (readiness / liveness için ideal)
@app.get("/health")
def health():
    return {"status": "ok"}

# Router'lar
app.include_router(iris.router)
app.include_router(advertising.router)
app.include_router(tensorflow_fastapi.router)
