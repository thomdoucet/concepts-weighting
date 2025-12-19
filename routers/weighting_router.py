from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Optional
from ponderation_concept.config.settings import AGG_CONFIG
from ponderation_concept.service.weighting_service import get_weighting_service, WeightingService

router = APIRouter()

class WeightingRequest(BaseModel):
    prompt: str
    concepts: List[str]
    config: Optional[Dict] = None

class WeightingResponse(BaseModel):
    weights: Dict[str, float]

@router.post("/weight", response_model=WeightingResponse)
async def compute_weights(
    request: WeightingRequest,
    service: WeightingService = Depends(get_weighting_service)
):
    """
    Computes concept weights based on the provided prompt and concepts.
    Uses the default configuration unless overridden in the request.
    """
    if not request.concepts:
        return {"weights": {}}
        
    config = request.config if request.config else AGG_CONFIG
    
    try:
        weights = service.compute_aggregated_importance(
            request.prompt,
            request.concepts,
            config
        )
        return {"weights": weights}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
