from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routers import predict_router, metrics_router

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Deep learning system that predicts whether a transaction is likely fraudulent.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten this in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(predict_router.router)
app.include_router(metrics_router.router)


@app.get("/")
def root():
    return {"status": "ok", "service": "Credit Card Fraud Detection API"}


@app.get("/api/health")
def health_check():
    return {"status": "healthy"}
