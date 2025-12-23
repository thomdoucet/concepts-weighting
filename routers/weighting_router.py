from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Optional
from concept_weighting.config.settings import AGG_CONFIG
from concept_weighting.service.weighting_service import get_weighting_service, WeightingService

router = APIRouter()

class WeightingRequest(BaseModel):
    """
    Request model for concept weighting.
    """
    prompt: str
    concepts: List[str]
    config: Optional[Dict] = None

class WeightingResponse(BaseModel):
    """
    Response model containing calculated weights.
    """
    weights: Dict[str, float]

@router.post("/weight-concepts", response_model=WeightingResponse)
async def compute_weights(
    request: WeightingRequest,
    service: WeightingService = Depends(get_weighting_service)
):
    """
    Computes concept weights based on the provided prompt and concepts.
    
    This endpoint allows clients to calculate the importance of each concept within a prompt
    using various weighting methods (e.g., Hybrid Rarity, Reconstruction, Shapley Light).
    
    Args:
        request (WeightingRequest): The request body containing the prompt, concepts, and optional configuration.
        service (WeightingService): The weighting service instance (injected).
        
    Returns:
        WeightingResponse: A dictionary mapping concepts to their calculated importance weights.
        
    Raises:
        HTTPException: If an error occurs during computation.
    """
    if not request.concepts:
        return {"weights": {}}
        
    # Use provided config or fallback to default AGG_CONFIG
    config = request.config if request.config else AGG_CONFIG
    
    try:
        weights = service.compute_aggregated_importance(
            request.prompt,
            request.concepts,
            config
        )
        return {"weights": weights}
    except Exception as e:
        # Log the error here if logging is configured
        raise HTTPException(status_code=500, detail=f"Error computing weights: {str(e)}")
