"""Integration tests for authentication, JWT refresh rotation, logout revocation, and RBAC."""

from __future__ import annotations

from app.db.models import User
from fastapi.testclient import TestClient


def test_login_me_refresh_logout_and_revocation(
    integration_client: TestClient,
    clinician_account: tuple[User, str],
) -> None:
    user, password = clinician_account

    # Invalid password rejected
    bad_res = integration_client.post(
        "/api/v1/auth/login",
        json={"email": user.email, "password": "wrong-password"},
    )
    assert bad_res.status_code == 401

    # Unauthenticated protected route rejected
    assert integration_client.get("/api/v1/auth/me").status_code == 401
    assert integration_client.get("/api/v1/patients").status_code == 401

    # Valid login
    login_res = integration_client.post(
        "/api/v1/auth/login",
        json={"email": user.email, "password": password},
    )
    assert login_res.status_code == 200
    tokens = login_res.json()
    access = tokens["access_token"]
    refresh = tokens["refresh_token"]
    assert tokens["user"]["email"] == user.email
    assert tokens["user"]["role"] == "HEALTHCARE_PROFESSIONAL"

    # Access /me
    me_res = integration_client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {access}"},
    )
    assert me_res.status_code == 200
    assert me_res.json()["id"] == str(user.id)

    # Refresh rotation
    ref_res = integration_client.post(
        "/api/v1/auth/refresh",
        json={"refresh_token": refresh},
    )
    assert ref_res.status_code == 200
    new_tokens = ref_res.json()
    assert new_tokens["refresh_token"] != refresh

    # Reusing old refresh token must fail
    reuse_res = integration_client.post(
        "/api/v1/auth/refresh",
        json={"refresh_token": refresh},
    )
    assert reuse_res.status_code == 401

    # Logout revokes current access + refresh tokens
    logout_res = integration_client.post(
        "/api/v1/auth/logout",
        json={"refresh_token": new_tokens["refresh_token"]},
        headers={"Authorization": f"Bearer {new_tokens['access_token']}"},
    )
    assert logout_res.status_code == 200

    # Revoked access token immediately rejected
    after_logout_me = integration_client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {new_tokens['access_token']}"},
    )
    assert after_logout_me.status_code == 401


def test_rbac_admin_only_user_creation(
    integration_client: TestClient,
    clinician_account: tuple[User, str],
    admin_account: tuple[User, str],
) -> None:
    clinician, clinician_pw = clinician_account
    admin, admin_pw = admin_account

    c_token = integration_client.post(
        "/api/v1/auth/login",
        json={"email": clinician.email, "password": clinician_pw},
    ).json()["access_token"]

    # Clinician cannot create users
    forbidden = integration_client.post(
        "/api/v1/auth/users",
        headers={"Authorization": f"Bearer {c_token}"},
        json={
            "email": "new.doc@example.org",
            "full_name": "New Doc",
            "password": "StrongPassword!123",
            "role": "HEALTHCARE_PROFESSIONAL",
        },
    )
    assert forbidden.status_code == 403

    a_token = integration_client.post(
        "/api/v1/auth/login",
        json={"email": admin.email, "password": admin_pw},
    ).json()["access_token"]

    created = integration_client.post(
        "/api/v1/auth/users",
        headers={"Authorization": f"Bearer {a_token}"},
        json={
            "email": "new.doc@example.org",
            "full_name": "New Doc",
            "password": "StrongPassword!123",
            "role": "HEALTHCARE_PROFESSIONAL",
        },
    )
    assert created.status_code == 201
    assert created.json()["email"] == "new.doc@example.org"
