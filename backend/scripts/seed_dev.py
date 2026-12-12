"""CLI script to provision an initial ADMIN or HEALTHCARE_PROFESSIONAL account.

Credentials must be passed explicitly via CLI arguments or environment variables;
no hardcoded passwords exist in application source code.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.security import hash_password
from app.db.models import User, UserRole
from app.db.session import SessionLocal
from sqlalchemy import select


def main() -> None:
    parser = argparse.ArgumentParser(description="Provision a local platform user account.")
    parser.add_argument("--email", default=os.getenv("SEED_USER_EMAIL"))
    parser.add_argument("--password", default=os.getenv("SEED_USER_PASSWORD"))
    parser.add_argument("--full-name", default=os.getenv("SEED_USER_FULL_NAME", "Clinical Operator"))
    parser.add_argument(
        "--role",
        choices=[r.value for r in UserRole],
        default=os.getenv("SEED_USER_ROLE", UserRole.HEALTHCARE_PROFESSIONAL.value),
    )
    parser.add_argument("--department", default=os.getenv("SEED_USER_DEPARTMENT", "Radiology"))
    parser.add_argument("--license", default=os.getenv("SEED_USER_LICENSE"))
    args = parser.parse_args()

    if not args.email or not args.password:
        raise SystemExit(
            "Both --email and --password (or SEED_USER_EMAIL / SEED_USER_PASSWORD) are required."
        )

    email = args.email.strip().lower()
    with SessionLocal() as db:
        existing = db.execute(select(User).where(User.email == email)).scalar_one_or_none()
        if existing is not None:
            print(f"User already exists: {email} (role={existing.role.value})")
            return

        user = User(
            email=email,
            full_name=args.full_name.strip(),
            hashed_password=hash_password(args.password),
            role=UserRole(args.role),
            department=args.department,
            license_number=args.license,
            is_active=True,
        )
        db.add(user)
        db.commit()
        print(f"Created user: {user.email} (role={user.role.value}, id={user.id})")


if __name__ == "__main__":
    main()
