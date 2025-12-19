from fastapi import FastAPI
from ponderation_concept.routers import weighting_router

app = FastAPI(title="Concept Weighting API")

app.include_router(weighting_router.router, prefix="/api/v1", tags=["weighting"])

@app.get("/health")
def health_check():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("ponderation_concept.main:app", host="0.0.0.0", port=8000, reload=True)
