"""API integration tests for live DB disease analytics, research summary, and plots."""

from __future__ import annotations

import pytest
from app.db.models import User
from app.ml.constants import CHEXPERT_LABELS
from app.services.research_service import ResearchArtifactsUnavailableError
from fastapi.testclient import TestClient
from tests.fixtures.synthetic_images import make_synthetic_png_bytes


def _auth_headers(client: TestClient, email: str, password: str) -> dict[str, str]:
    res = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert res.status_code == 200
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def test_dashboard_live_disease_distribution_empty_and_populated(
    integration_client: TestClient,
    clinician_account: tuple[User, str],
) -> None:
    user, pw = clinician_account
    headers = _auth_headers(integration_client, user.email, pw)

    # Empty database baseline must return canonical 14 zero-count distribution rows cleanly
    empty_res = integration_client.get("/api/v1/dashboard/summary", headers=headers)
    assert empty_res.status_code == 200
    empty_data = empty_res.json()
    assert empty_data["completed_predictions"] == 0
    assert empty_data["model_usage"] == []
    assert [row["disease_label"] for row in empty_data["disease_distribution"]] == CHEXPERT_LABELS
    assert all(row["total_evaluated"] == 0 for row in empty_data["disease_distribution"])
    assert all(row["positive_count"] == 0 for row in empty_data["disease_distribution"])

    # Register synthetic patient, upload X-ray, and run compare (2 completed predictions: DenseNet + Swin)
    patient_res = integration_client.post(
        "/api/v1/patients",
        headers=headers,
        json={
            "mrn": "SYN-DASH-001",
            "full_name": "Dashboard Analytics Synthetic",
            "date_of_birth": "1981-07-04",
            "sex": "F",
        },
    )
    assert patient_res.status_code == 201
    upload_res = integration_client.post(
        "/api/v1/xrays/upload",
        headers=headers,
        data={"patient_id": patient_res.json()["id"], "view_position": "PA"},
        files={"file": ("dash.png", make_synthetic_png_bytes(256, 256), "image/png")},
    )
    assert upload_res.status_code == 201
    cmp_res = integration_client.post(
        "/api/v1/predictions/compare",
        headers=headers,
        json={"xray_image_id": upload_res.json()["id"]},
    )
    assert cmp_res.status_code == 201

    populated_res = integration_client.get("/api/v1/dashboard/summary", headers=headers)
    assert populated_res.status_code == 200
    pop = populated_res.json()
    assert pop["total_predictions"] == 2
    assert pop["completed_predictions"] == 2
    assert len(pop["disease_distribution"]) == 14
    for row in pop["disease_distribution"]:
        assert row["total_evaluated"] == 2
        assert row["positive_count"] + row["negative_count"] == 2
        assert 0.0 <= row["positive_rate"] <= 1.0
        assert 0.0 <= row["mean_confidence"] <= 1.0

    usage_by_arch = {item["architecture"]: item for item in pop["model_usage"]}
    assert set(usage_by_arch.keys()) == {"densenet121", "swin_t"}
    assert usage_by_arch["densenet121"]["prediction_count"] == 1
    assert usage_by_arch["swin_t"]["prediction_count"] == 1


def test_research_summary_and_allowlisted_plots_endpoints(
    integration_client: TestClient,
    clinician_account: tuple[User, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Unauthenticated access must be blocked
    assert integration_client.get("/api/v1/models/research-summary").status_code == 401
    assert integration_client.get("/api/v1/models/research-plots/densenet_roc_curves").status_code == 401

    user, pw = clinician_account
    headers = _auth_headers(integration_client, user.email, pw)

    res = integration_client.get("/api/v1/models/research-summary", headers=headers)
    assert res.status_code == 200
    body = res.json()
    assert body["dataset_counts"]["official_validation_records"] == 202
    assert [m["architecture"] for m in body["models"]] == ["densenet121", "swin_t"]
    assert body["models"][0]["provenance_verified"] is True
    assert body["models"][1]["provenance_verified"] is True
    assert body["manuscript"]["available"] is False
    assert body["manuscript"]["url"] is None

    # Allowlisted plots stream valid PNG bytes cleanly
    for key in ("densenet_roc_curves", "swin_training_loss"):
        plot_res = integration_client.get(f"/api/v1/models/research-plots/{key}", headers=headers)
        assert plot_res.status_code == 200
        assert plot_res.headers["content-type"] == "image/png"
        assert plot_res.content.startswith(b"\x89PNG\r\n\x1a\n")

    # Unknown or traversal plot identifiers must be rejected safely
    assert (
        integration_client.get(
            "/api/v1/models/research-plots/unknown_plot_key", headers=headers
        ).status_code
        == 404
    )
    assert (
        integration_client.get(
            "/api/v1/models/research-plots/..%2F..%2F.env", headers=headers
        ).status_code
        in (404, 422)
    )

    # Unavailable research artifact error handling (503, never fabricated data)
    from app.api.v1 import models as models_router

    def _raise_unavailable(*_args, **_kwargs):
        raise ResearchArtifactsUnavailableError("Test simulated missing research report.")

    monkeypatch.setattr(models_router, "get_research_summary", _raise_unavailable)
    err_res = integration_client.get("/api/v1/models/research-summary", headers=headers)
    assert err_res.status_code == 503
    assert err_res.json()["error_code"] == "RESEARCH_ARTIFACTS_UNAVAILABLE"
