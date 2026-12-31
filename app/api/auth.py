"""Authentication & user profile REST API."""

from __future__ import annotations

from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import bearer_scheme, create_access_token, get_current_user, hash_password, verify_password
from app.db.models import Department, Faculty, SemanticCache, Student, User
from app.db.session import get_db
from app.services.supabase_auth import auth_request

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


class LoginRequest(BaseModel):
    email: str
    password: str


class RegisterRequest(BaseModel):
    email: str
    password: str = Field(min_length=6)
    full_name: str = Field(min_length=2)
    role: str = "student"  # student | faculty
    department_code: str = "CS"
    semester: int = 1
    section: str = "A"


class PreferencesRequest(BaseModel):
    theme_pref: Optional[str] = None
    full_name: Optional[str] = None


class ProfileUpdateRequest(BaseModel):
    full_name: Optional[str] = Field(default=None, min_length=2, max_length=160)
    department_code: Optional[str] = Field(default=None, max_length=16)
    # Student-specific fields
    roll_number: Optional[str] = Field(default=None, max_length=40)
    program: Optional[str] = Field(default=None, max_length=120)
    semester: Optional[int] = Field(default=None, ge=1, le=8)
    section: Optional[str] = Field(default=None, max_length=16)
    batch: Optional[str] = Field(default=None, max_length=32)
    # Faculty-specific fields
    employee_id: Optional[str] = Field(default=None, max_length=40)
    designation: Optional[str] = Field(default=None, max_length=120)
    office_room: Optional[str] = Field(default=None, max_length=64)
    specialization: Optional[str] = Field(default=None, max_length=200)


class RefreshRequest(BaseModel):
    refresh_token: str = Field(min_length=1)


def _serialize_user(user: User, db: Session) -> dict:
    profile: dict = {}
    profile_complete = user.role == "admin"
    if user.role == "student":
        st = db.query(Student).filter(Student.user_id == user.id).first()
        if st:
            dept = db.get(Department, st.department_id)
            programs = list(dept.programs_json or []) if dept else []
            resolved_program = (st.program or "").strip() or (programs[0] if programs else "")
            profile = {
                "roll_number": st.roll_number,
                "department": dept.code if dept else "CS",
                "department_name": dept.name if dept else "",
                "department_head": dept.head_name if dept else "",
                "dean_name": dept.dean_name if dept else "",
                "program": resolved_program,
                "semester": st.semester,
                "section": st.section,
                "batch": st.batch,
                "cgpa": st.cgpa,
            }
            profile_complete = bool(dept and st.semester >= 1)
    elif user.role == "faculty":
        fac = db.query(Faculty).filter(Faculty.user_id == user.id).first()
        if fac:
            dept = db.get(Department, fac.department_id)
            profile = {
                "employee_id": fac.employee_id,
                "department": dept.code if dept else "CS",
                "department_name": dept.name if dept else "",
                "department_head": dept.head_name if dept else "",
                "dean_name": dept.dean_name if dept else "",
                "designation": fac.designation,
                "office_room": fac.office_room,
                "specialization": fac.specialization,
            }
            profile_complete = bool(dept and (fac.designation or "").strip())
    return {
        "id": user.id,
        "email": user.email,
        "full_name": user.full_name,
        "role": user.role,
        "avatar_initials": user.avatar_initials,
        "theme_pref": user.theme_pref,
        "profile_complete": profile_complete,
        "profile": profile,
    }


def _sync_supabase_profile(
    auth_user: dict,
    db: Session,
    *,
    role: Optional[str] = None,
    full_name: Optional[str] = None,
) -> User:
    try:
        auth_user_id = UUID(str(auth_user["id"]))
    except (KeyError, ValueError, TypeError) as exc:
        raise HTTPException(status_code=502, detail="Supabase Auth returned an invalid user ID.") from exc

    email = str(auth_user.get("email") or "").strip().lower()
    if not email:
        raise HTTPException(status_code=502, detail="Supabase Auth returned a user without an email address.")

    user = db.query(User).filter(User.supabase_auth_id == auth_user_id).first()
    if user:
        user.email = email
        return user

    metadata = auth_user.get("user_metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    metadata_name = metadata.get("full_name")
    display_name = (full_name or (metadata_name if isinstance(metadata_name, str) else "") or email.split("@", 1)[0]).strip()
    initials = "".join(part[0].upper() for part in display_name.split()[:2]) or "UI"
    user = User(
        supabase_auth_id=auth_user_id,
        email=email,
        hashed_password=None,
        full_name=display_name,
        role=role or "student",
        avatar_initials=initials,
        theme_pref="dark",
    )
    db.add(user)
    db.flush()
    return user


def _auth_session_response(auth_result: dict, user: User, db: Session) -> dict:
    access_token = auth_result.get("access_token")
    if not access_token:
        return {
            "confirmation_required": True,
            "message": "Check your email to confirm your account before signing in.",
            "user": _serialize_user(user, db),
        }
    return {
        "access_token": access_token,
        "refresh_token": auth_result.get("refresh_token"),
        "token_type": auth_result.get("token_type", "bearer"),
        "expires_in": auth_result.get("expires_in"),
        "user": _serialize_user(user, db),
    }


@router.post("/login")
def login(payload: LoginRequest, db: Session = Depends(get_db)):
    settings = get_settings()
    clean_email = payload.email.strip().lower()
    user = db.query(User).filter(func.lower(User.email) == clean_email).first()

    # 1. Fast local bcrypt + JWT authentication (works for any registered Gmail/UIT account)
    if user and user.hashed_password:
        if not verify_password(payload.password, user.hashed_password):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password.")
        if not user.is_active:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="This account is inactive.")
        token = create_access_token(subject=str(user.id), role=user.role, extra_claims={"email": user.email})
        return {"access_token": token, "token_type": "bearer", "user": _serialize_user(user, db)}

    # 2. Seamless Supabase Auth fallback for pre-existing Supabase accounts (migrates hash locally on success)
    if settings.supabase_auth_enabled:
        try:
            auth_result = auth_request(
                "token?grant_type=password",
                payload={"email": clean_email, "password": payload.password},
            )
        except HTTPException as exc:
            detail_lower = str(exc.detail or "").lower()
            if "not confirmed" in detail_lower:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Email confirmation is pending on the legacy account. Please use Create Account with a fresh email or contact admin.",
                ) from exc
            if exc.status_code in (400, 401):
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Invalid email or password.",
                ) from exc
            raise
        auth_user = auth_result.get("user")
        if not isinstance(auth_user, dict):
            raise HTTPException(status_code=502, detail="Supabase Auth did not return a user.")
        synced = _sync_supabase_profile(auth_user, db)
        # Cache bcrypt password hash locally so future logins are instant and immune to Supabase outages
        synced.hashed_password = hash_password(payload.password)
        db.commit()
        db.refresh(synced)
        token = create_access_token(subject=str(synced.id), role=synced.role, extra_claims={"email": synced.email})
        return {"access_token": token, "token_type": "bearer", "user": _serialize_user(synced, db)}

    raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password.")


@router.post("/register", status_code=status.HTTP_201_CREATED)
def register(payload: RegisterRequest, db: Session = Depends(get_db)):
    email = payload.email.strip().lower()
    if "@" not in email:
        raise HTTPException(status_code=400, detail="Valid email address is required.")
    role = payload.role.lower()
    if role != "student":
        raise HTTPException(status_code=403, detail="Self-registration is limited to student accounts.")
    if db.query(User.id).filter(func.lower(User.email) == email).first():
        raise HTTPException(status_code=409, detail="Email is already registered.")

    settings = get_settings()
    # Use direct bcrypt + JWT registration so any Gmail/UIT user can sign up and access
    # the chatbot immediately without hitting Supabase free-tier email-confirmation limits.
    if settings.supabase_auth_enabled and settings.SUPABASE_DATABASE_URL.strip():
        auth_result = auth_request(
            "signup",
            payload={
                "email": email,
                "password": payload.password,
                "data": {
                    "full_name": payload.full_name.strip(),
                    "role": "student",
                },
            },
        )
        auth_user = auth_result.get("user") or auth_result
        if not isinstance(auth_user, dict):
            raise HTTPException(status_code=502, detail="Supabase Auth did not return a user.")
        try:
            user = _sync_supabase_profile(auth_user, db, role="student", full_name=payload.full_name.strip())
            user.hashed_password = hash_password(payload.password)
            db.commit()
        except IntegrityError as exc:
            db.rollback()
            if db.query(User.id).filter(func.lower(User.email) == email).first():
                raise HTTPException(status_code=409, detail="Email is already registered.") from exc
            raise
        db.refresh(user)
        token = create_access_token(subject=str(user.id), role=user.role, extra_claims={"email": user.email})
        return {"access_token": token, "token_type": "bearer", "user": _serialize_user(user, db)}

    initials = "".join(p[0].upper() for p in payload.full_name.split()[:2]) or "UI"
    user = User(
        email=email,
        hashed_password=hash_password(payload.password),
        full_name=payload.full_name.strip(),
        role=role,
        avatar_initials=initials,
        theme_pref="dark",
    )
    db.add(user)
    db.flush()

    dept = db.query(Department).filter(Department.code == payload.department_code.upper()).first()
    if not dept:
        dept = db.query(Department).first()

    if role == "student" and dept:
        db.add(Student(
            user_id=user.id,
            roll_number=f"26B-{user.id:03d}-{dept.code}",
            department_id=dept.id,
            semester=max(1, min(payload.semester, 8)),
            section=payload.section.upper()[:2],
            batch="Fall-2026",
            cgpa=0.0,
        ))
    elif role == "faculty" and dept:
        db.add(Faculty(
            user_id=user.id,
            employee_id=f"FAC-{2000 + user.id}",
            department_id=dept.id,
            designation="Lecturer",
            office_room="AB-100",
            specialization="Computer Science",
        ))
    db.commit()
    db.refresh(user)
    token = create_access_token(subject=str(user.id), role=user.role, extra_claims={"email": user.email})
    return {"access_token": token, "token_type": "bearer", "user": _serialize_user(user, db)}


@router.post("/refresh")
def refresh_session(payload: RefreshRequest):
    if not get_settings().supabase_auth_enabled:
        raise HTTPException(status_code=400, detail="Session refresh is only available with Supabase Auth.")
    auth_result = auth_request(
        "token?grant_type=refresh_token",
        payload={"refresh_token": payload.refresh_token},
    )
    if not auth_result.get("access_token") or not auth_result.get("refresh_token"):
        raise HTTPException(status_code=502, detail="Supabase Auth returned an incomplete refreshed session.")
    return auth_result


@router.post("/logout")
def logout(credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme)):
    if get_settings().supabase_auth_enabled and credentials:
        try:
            auth_request("logout", method="POST", access_token=credentials.credentials)
        except HTTPException:
            pass
    return {"logged_out": True}


@router.get("/me")
def get_me(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return _serialize_user(current_user, db)


@router.get("/departments")
def list_departments_for_profile(
    _current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    rows = db.query(Department).order_by(Department.code).all()
    return [
        {
            "id": d.id,
            "code": d.code,
            "name": d.name,
            "head_name": d.head_name,
            "dean_name": d.dean_name,
            "building": d.building,
            "programs": d.programs_json or [],
        }
        for d in rows
    ]


@router.patch("/profile")
def update_profile(
    payload: ProfileUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if payload.full_name and len(payload.full_name.strip()) >= 2:
        current_user.full_name = payload.full_name.strip()
        current_user.avatar_initials = "".join(p[0].upper() for p in current_user.full_name.split()[:2]) or "UI"

    dept: Optional[Department] = None
    if payload.department_code:
        code = payload.department_code.strip().upper()
        dept = db.query(Department).filter(func.upper(Department.code) == code).first()
        if not dept:
            raise HTTPException(status_code=400, detail=f"Unknown UIT department code '{code}'.")

    if current_user.role == "student":
        st = db.query(Student).filter(Student.user_id == current_user.id).first()
        if not st:
            target_dept = dept or db.query(Department).order_by(Department.id).first()
            if not target_dept:
                raise HTTPException(status_code=400, detail="No UIT departments are configured yet.")
            roll = (payload.roll_number or "").strip() or f"UIT-{current_user.id:04d}-{target_dept.code}"
            st = Student(
                user_id=current_user.id,
                roll_number=roll,
                department_id=target_dept.id,
                program=(payload.program or "").strip() or ((target_dept.programs_json or [""])[0]),
                semester=payload.semester or 1,
                section=(payload.section or "A").strip().upper()[:16] or "A",
                batch=(payload.batch or "Fall-2026").strip()[:32] or "Fall-2026",
                cgpa=0.0,
            )
            db.add(st)
        else:
            if dept:
                st.department_id = dept.id
            if payload.roll_number is not None and payload.roll_number.strip():
                candidate_roll = payload.roll_number.strip()
                conflict = (
                    db.query(Student.id)
                    .filter(Student.roll_number == candidate_roll, Student.user_id != current_user.id)
                    .first()
                )
                if conflict:
                    raise HTTPException(status_code=409, detail="Roll number is already assigned to another student.")
                st.roll_number = candidate_roll
            if payload.program is not None:
                st.program = payload.program.strip()
            if payload.semester is not None:
                st.semester = payload.semester
            if payload.section is not None and payload.section.strip():
                st.section = payload.section.strip().upper()[:16]
            if payload.batch is not None and payload.batch.strip():
                st.batch = payload.batch.strip()[:32]
    elif current_user.role == "faculty":
        fac = db.query(Faculty).filter(Faculty.user_id == current_user.id).first()
        if not fac:
            target_dept = dept or db.query(Department).order_by(Department.id).first()
            if not target_dept:
                raise HTTPException(status_code=400, detail="No UIT departments are configured yet.")
            emp_id = (payload.employee_id or "").strip() or f"FAC-{2000 + current_user.id}"
            fac = Faculty(
                user_id=current_user.id,
                employee_id=emp_id,
                department_id=target_dept.id,
                designation=(payload.designation or "Lecturer").strip() or "Lecturer",
                office_room=(payload.office_room or "").strip(),
                specialization=(payload.specialization or "").strip(),
            )
            db.add(fac)
        else:
            if dept:
                fac.department_id = dept.id
            if payload.employee_id is not None and payload.employee_id.strip():
                candidate_emp = payload.employee_id.strip()
                conflict = (
                    db.query(Faculty.id)
                    .filter(Faculty.employee_id == candidate_emp, Faculty.user_id != current_user.id)
                    .first()
                )
                if conflict:
                    raise HTTPException(status_code=409, detail="Employee ID is already assigned to another faculty member.")
                fac.employee_id = candidate_emp
            if payload.designation is not None and payload.designation.strip():
                fac.designation = payload.designation.strip()
            if payload.office_room is not None:
                fac.office_room = payload.office_room.strip()
            if payload.specialization is not None:
                fac.specialization = payload.specialization.strip()

    # Clear user-scoped semantic cache so agent answers immediately reflect updated profile
    db.query(SemanticCache).filter(
        SemanticCache.user_scope == f"{current_user.role}:{current_user.id}"
    ).delete(synchronize_session=False)

    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(status_code=409, detail="Profile identifier is already in use.") from exc
    db.refresh(current_user)
    return _serialize_user(current_user, db)


@router.patch("/preferences")
def update_preferences(
    payload: PreferencesRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if payload.theme_pref in ("dark", "light"):
        current_user.theme_pref = payload.theme_pref
    if payload.full_name and len(payload.full_name.strip()) >= 2:
        current_user.full_name = payload.full_name.strip()
        current_user.avatar_initials = "".join(p[0].upper() for p in current_user.full_name.split()[:2]) or "UI"
    db.commit()
    db.refresh(current_user)
    return _serialize_user(current_user, db)
