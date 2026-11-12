"""The Health Picture and the health profile behind it.

``GET /picture`` reads the newest saved result of each check and the person's health profile,
and returns the Level 1 heads-ups and the Level 2 future-risk cards (see :mod:`ml.outlook`).
It writes nothing and runs none of the three HealthLens models: the check results are the
ones already saved, as they were saved.

``GET /profile`` / ``PATCH /profile`` read and write the profile. A PATCH replaces the fields
it sends (``null`` clears one) and leaves the rest alone.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session as DbSession

from backend.db import get_db
from backend.routes.deps import require_user
from backend.schemas.picture import PictureResponse, ProfileResponse, ProfileValues
from backend.tables import Analysis, HealthProfile, User, as_utc, utcnow
from ml.outlook import picture

router = APIRouter(tags=["health picture"])

DISEASES = ("heart", "kidney", "diabetes")


def _latest(db: DbSession, user: User) -> dict[str, picture.Saved | None]:
    out: dict[str, picture.Saved | None] = {}
    for disease in DISEASES:
        row = db.scalars(
            select(Analysis)
            .where(Analysis.user_id == user.id, Analysis.disease == disease)
            .order_by(Analysis.created_at.desc())
            .limit(1)
        ).first()
        out[disease] = None if row is None else picture.Saved(
            id=row.id, disease=disease, band=row.band_label, probability=row.probability,
            created_at=row.created_at, features=dict(row.features or {}),
        )
    return out


def _profile(db: DbSession, user: User) -> HealthProfile | None:
    return db.get(HealthProfile, user.id)


@router.get("/picture", response_model=PictureResponse, summary="Your health picture")
def get_picture(user: User = Depends(require_user), db: DbSession = Depends(get_db)):
    saved = _latest(db, user)
    prof = _profile(db, user)
    result = picture.build(saved, prof.values if prof else {}, prof.updated_at if prof else None)
    for check in result["checks"].values():
        if check is not None:
            check["saved_at"] = as_utc(check["saved_at"])
    return PictureResponse(**result,
                           profile_updated_at=as_utc(prof.updated_at) if prof else None)


def _profile_response(db: DbSession, user: User) -> ProfileResponse:
    prof = _profile(db, user)
    known = picture.resolve(_latest(db, user), {}, None)  # checks only, without the profile
    return ProfileResponse(
        values=ProfileValues(**(prof.values if prof else {})),
        updated_at=as_utc(prof.updated_at) if prof else None,
        known_from_checks={k: {"value": v.value, "source": v.source} for k, v in known.items()},
    )


@router.get("/profile", response_model=ProfileResponse, summary="Your health profile")
def get_profile(user: User = Depends(require_user), db: DbSession = Depends(get_db)):
    return _profile_response(db, user)


@router.patch("/profile", response_model=ProfileResponse, summary="Update your health profile")
def update_profile(body: ProfileValues, user: User = Depends(require_user),
                   db: DbSession = Depends(get_db)):
    prof = _profile(db, user)
    if prof is None:
        prof = HealthProfile(user_id=user.id, values={})
        db.add(prof)
    values = dict(prof.values or {})
    for key, value in body.model_dump(exclude_unset=True).items():
        if value is None:
            values.pop(key, None)
        else:
            values[key] = value
    prof.values = values
    prof.updated_at = utcnow()
    db.commit()
    return _profile_response(db, user)
