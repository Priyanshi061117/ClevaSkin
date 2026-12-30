from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from backend.app.database import get_db
from backend.app.models import User, SkinProfile, Routine
from backend.app.security import get_current_user
from backend.app.schemas.routine import RoutineResponse, RoutineListItem
from backend.app.services.routine_service import generate_routine

router = APIRouter(prefix="/api/routines", tags=["Routine Generation"])


@router.post("/generate", response_model=RoutineResponse)
def create_routine(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    profile = db.query(SkinProfile).filter(SkinProfile.user_id == current_user.id).first()
    if profile is None:
        raise HTTPException(status_code=400, detail="Save your skin profile before generating a routine.")
    try:
        routine_data = generate_routine(profile.profile_id, profile.allergens or [])
        record = Routine(user_id=current_user.id, profile_id=profile.profile_id, routine_json=routine_data)
        db.add(record)
        db.commit()
        db.refresh(record)
        return {"id": record.id, "profile_id": record.profile_id, "routine_json": record.routine_json, "created_at": record.created_at}
    except FileNotFoundError as exc:
        db.rollback()
        raise HTTPException(status_code=503, detail=str(exc))
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Routine generation failed: {type(exc).__name__}")


@router.get("", response_model=list[RoutineListItem])
def list_routines(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return db.query(Routine).filter(Routine.user_id == current_user.id).order_by(Routine.created_at.desc()).limit(50).all()


@router.get("/latest", response_model=RoutineResponse)
def get_latest_routine(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    record = db.query(Routine).filter(Routine.user_id == current_user.id).order_by(Routine.created_at.desc()).first()
    if record is None:
        raise HTTPException(status_code=404, detail="No routine has been generated yet.")
    return {"id": record.id, "profile_id": record.profile_id, "routine_json": record.routine_json, "created_at": record.created_at}


@router.get("/{routine_id}", response_model=RoutineResponse)
def get_routine(routine_id: int, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    record = db.query(Routine).filter(Routine.id == routine_id, Routine.user_id == current_user.id).first()
    if record is None:
        raise HTTPException(status_code=404, detail="Routine not found.")
    return {"id": record.id, "profile_id": record.profile_id, "routine_json": record.routine_json, "created_at": record.created_at}
