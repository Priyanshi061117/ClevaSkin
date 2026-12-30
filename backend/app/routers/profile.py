from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from backend.app.database import get_db
from backend.app.models import User, SkinProfile
from backend.app.security import get_current_user
from backend.app.schemas.profile import SkinProfileRequest, SkinProfileResponse
from backend.app.services.skin_profile_service import assign_profile

router = APIRouter(prefix="/api/profile", tags=["Skin Profile"])


@router.get("", response_model=SkinProfileResponse | None)
def get_skin_profile(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return db.query(SkinProfile).filter(SkinProfile.user_id == current_user.id).first()


@router.put("", response_model=SkinProfileResponse)
def save_skin_profile(request: SkinProfileRequest, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    profile = db.query(SkinProfile).filter(SkinProfile.user_id == current_user.id).first()
    clean_allergens = list(dict.fromkeys(x.strip() for x in request.allergens if x and x.strip()))
    clean_secondary = list(dict.fromkeys(x.strip() for x in request.secondary_concerns if x and x.strip()))

    # The client submits questionnaire answers only. ClevaSkin assigns the
    # closest supported model profile on the server.
    try:
        assignment = assign_profile(request.skin_type, request.primary_concern, request.sensitivity)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    if profile is None:
        profile = SkinProfile(user_id=current_user.id, profile_id=assignment["profile_id"])
        db.add(profile)

    profile.profile_id = assignment["profile_id"]
    profile.profile_name = assignment["profile_name"]
    profile.allergens = clean_allergens
    profile.skin_type = request.skin_type
    profile.primary_concern = request.primary_concern
    profile.secondary_concerns = clean_secondary
    profile.sensitivity = request.sensitivity
    profile.profile_version = assignment["profile_version"]
    profile.profile_mapping_note = assignment["profile_mapping_note"]

    db.commit()
    db.refresh(profile)
    return profile


@router.delete("", status_code=204)
def delete_skin_profile(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    profile = db.query(SkinProfile).filter(SkinProfile.user_id == current_user.id).first()
    if profile is not None:
        db.delete(profile)
        db.commit()
    return None
