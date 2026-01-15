from fastapi import FastAPI
from routers import product_review_llm

# 🔑 Ingress için root_path EKLENDİ
app = FastAPI(
    title="LLM API"
)

# 🔑 Health endpoint (readiness için kullanılıyor)
@app.get("/health")
def health():
    return {"status": "ok"}

# Router
app.include_router(product_review_llm.router)
