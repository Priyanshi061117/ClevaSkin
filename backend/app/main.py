from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.app.config import APP_NAME, APP_VERSION, APP_DESCRIPTION, API_PREFIX
from backend.app.database import engine, Base
from backend.app import models  # Register all SQLAlchemy tables before create_all.
from backend.app.routers.ml import router as ml_router
from backend.app.routers.rag import router as rag_router
from backend.app.routers.assessment import router as assessment_router
from backend.app.routers.auth import router as auth_router
from backend.app.routers.profile import router as profile_router
from backend.app.routers.history import router as history_router
from backend.app.routers.routine import router as routine_router
from backend.app.routers.products import router as products_router

app = FastAPI(title=APP_NAME, version=APP_VERSION, description=APP_DESCRIPTION)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def initialize_database():
    Base.metadata.create_all(bind=engine)


app.include_router(ml_router)
app.include_router(rag_router)
app.include_router(assessment_router)
app.include_router(auth_router)
app.include_router(profile_router)
app.include_router(history_router)
app.include_router(routine_router)
app.include_router(products_router)


@app.get("/")
def root():
    return {"message": "Welcome to ClevaSkin AI", "application": APP_NAME, "version": APP_VERSION, "status": "running"}


@app.get(f"{API_PREFIX}/health")
def health_check():
    return {"status": "healthy", "application": APP_NAME, "version": APP_VERSION}
