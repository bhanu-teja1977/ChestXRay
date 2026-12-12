"""Patient management schemas."""

from __future__ import annotations

import uuid
from datetime import date, datetime

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

from app.db.models import PatientSex


class PatientCreate(BaseModel):
    mrn: str = Field(min_length=2, max_length=64, pattern=r"^[A-Za-z0-9\-_]+$")
    full_name: str = Field(min_length=2, max_length=200)
    date_of_birth: date
    sex: PatientSex = PatientSex.U
    contact_phone: str | None = Field(default=None, max_length=40)
    contact_email: EmailStr | None = None
    clinical_notes: str | None = Field(default=None, max_length=4000)

    @field_validator("date_of_birth")
    @classmethod
    def dob_not_in_future(cls, val: date) -> date:
        if val > date.today():
            raise ValueError("Date of birth cannot be in the future.")
        return val


class PatientUpdate(BaseModel):
    full_name: str | None = Field(default=None, min_length=2, max_length=200)
    date_of_birth: date | None = None
    sex: PatientSex | None = None
    contact_phone: str | None = Field(default=None, max_length=40)
    contact_email: EmailStr | None = None
    clinical_notes: str | None = Field(default=None, max_length=4000)

    @field_validator("date_of_birth")
    @classmethod
    def dob_not_in_future(cls, val: date | None) -> date | None:
        if val is not None and val > date.today():
            raise ValueError("Date of birth cannot be in the future.")
        return val


class PatientResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    mrn: str
    full_name: str
    date_of_birth: date
    sex: PatientSex
    contact_phone: str | None = None
    contact_email: EmailStr | None = None
    clinical_notes: str | None = None
    created_by_id: uuid.UUID
    created_at: datetime
    updated_at: datetime
