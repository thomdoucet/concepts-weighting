from fastapi import FastAPI
from concept_weighting.routers import weighting_router
from concept_weighting.config.settings import API_HOST, API_PORT
from concept_weighting.config.logging_config import setup_logging

# Initialize logging
setup_logging()

app = FastAPI(title="Concept Weighting API")

app.include_router(weighting_router.router, prefix="/api/v1", tags=["weighting"])

@app.get("/health")
def health_check():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("concept_weighting.main:app", host=API_HOST, port=API_PORT, reload=True)
