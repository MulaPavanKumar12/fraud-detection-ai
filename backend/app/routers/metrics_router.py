from fastapi import APIRouter, HTTPException

from app.services import model_service

router = APIRouter(prefix="/api/metrics", tags=["metrics"])


@router.get("")
def get_metrics():
    try:
        return model_service.get_metrics()
    except model_service.ModelNotTrainedError as e:
        raise HTTPException(status_code=404, detail=str(e))
