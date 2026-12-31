"""AI Optimization, Telemetry, Semantic Cache & Benchmark Comparison APIs."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.security import get_current_user
from app.db.models import User
from app.db.session import get_db
from app.services.optimization_service import get_telemetry_summary, run_optimization_comparison
from app.services.semantic_cache import clear_cache

router = APIRouter(prefix="/api/optimization", tags=["Optimization & Analytics"])


@router.get("/telemetry")
def telemetry(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return get_telemetry_summary(db)


@router.post("/compare")
def compare(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return run_optimization_comparison(db, user=current_user)


@router.delete("/cache")
def purge_cache(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    removed = clear_cache(db)
    return {"cleared_entries": removed}
