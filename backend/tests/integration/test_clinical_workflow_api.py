"""End-to-end backend API integration tests across PostgreSQL, storage, ML, Grad-CAM, reports."""

from __future__ import annotations

from collections.abc import Generator
from io import BytesIO
from pathlib import Path

import pytest
from app.api.deps import get_inference_engine, get_settings, get_storage_service
from app.core.config import PROJECT_ROOT, Settings
from app.db.models import User
from app.db.session import get_db
from app.main import create_app
from app.ml.constants import CHEXPERT_LABELS
from app.ml.inference_service import InferenceEngine
from app.services.storage_service import PrivateStorageService
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy.orm import Session
from tests.fixtures.synthetic_images import (
    make_synthetic_dicom_bytes,
    make_synthetic_png_bytes,
)


def _auth_headers(client: TestClient, email: str, password: str) -> dict[str, str]:
    res = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert res.status_code == 200
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def test_strict_mode_refuses_to_fabricate_predictions_without_weights(
    strict_mode_client: TestClient,
    clinician_account: tuple[User, str],
) -> None:
    user, pw = clinician_account
    headers = _auth_headers(strict_mode_client, user.email, pw)

    status_res = strict_mode_client.get("/api/v1/models/status", headers=headers)
    assert status_res.status_code == 200
    primary = status_res.json()["primary_model"]
    assert primary["inference_available"] is False
    assert primary["is_trained"] is False
    assert primary["status_code"] == "UNAVAILABLE_NO_TRAINED_CHECKPOINT"

    patient_res = strict_mode_client.post(
        "/api/v1/patients",
        headers=headers,
        json={
            "mrn": "SYN-STRICT-01",
            "full_name": "Strict Mode Synthetic Patient",
            "date_of_birth": "1985-06-15",
            "sex": "M",
        },
    )
    assert patient_res.status_code == 201
    patient_id = patient_res.json()["id"]

    upload_res = strict_mode_client.post(
        "/api/v1/xrays/upload",
        headers=headers,
        data={"patient_id": patient_id, "view_position": "PA"},
        files={"file": ("phantom.png", make_synthetic_png_bytes(), "image/png")},
    )
    assert upload_res.status_code == 201
    xray_id = upload_res.json()["id"]

    pred_res = strict_mode_client.post(
        "/api/v1/predictions",
        headers=headers,
        json={"xray_image_id": xray_id},
    )
    assert pred_res.status_code == 503
    assert pred_res.json()["error_code"] == "MODEL_UNAVAILABLE"


def test_full_clinical_api_workflow_and_rejection_flow(
    integration_client: TestClient,
    clinician_account: tuple[User, str],
) -> None:
    user, pw = clinician_account
    headers = _auth_headers(integration_client, user.email, pw)

    health = integration_client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json()["database"] == "connected"

    # 1. Patient registration, duplicate protection, search, update
    p1 = integration_client.post(
        "/api/v1/patients",
        headers=headers,
        json={
            "mrn": "SYN-INT-001",
            "full_name": "Synthetic Integration One",
            "date_of_birth": "1979-02-20",
            "sex": "F",
            "clinical_notes": "Initial test note",
        },
    )
    assert p1.status_code == 201
    p1_id = p1.json()["id"]

    dup = integration_client.post(
        "/api/v1/patients",
        headers=headers,
        json={
            "mrn": "SYN-INT-001",
            "full_name": "Duplicate",
            "date_of_birth": "1979-02-20",
            "sex": "F",
        },
    )
    assert dup.status_code == 409

    search = integration_client.get("/api/v1/patients?q=SYN-INT-001", headers=headers)
    assert search.status_code == 200
    assert search.json()["total"] == 1

    patched = integration_client.patch(
        f"/api/v1/patients/{p1_id}",
        headers=headers,
        json={"clinical_notes": "Updated clinical note"},
    )
    assert patched.status_code == 200
    assert patched.json()["clinical_notes"] == "Updated clinical note"

    # 2. Invalid file rejection + valid PNG & DICOM upload + private media protection
    invalid_upload = integration_client.post(
        "/api/v1/xrays/upload",
        headers=headers,
        data={"patient_id": p1_id},
        files={"file": ("fake.png", b"NOT_A_PNG_CONTENT", "image/png")},
    )
    assert invalid_upload.status_code == 400

    xray_res = integration_client.post(
        "/api/v1/xrays/upload",
        headers=headers,
        data={
            "patient_id": p1_id,
            "view_position": "PA",
            "clinical_indication": "Synthetic integration screening",
        },
        files={"file": ("thorax_phantom.png", make_synthetic_png_bytes(280, 240), "image/png")},
    )
    assert xray_res.status_code == 201
    xray_data = xray_res.json()
    assert xray_data["width"] == 280
    assert xray_data["height"] == 240

    # Private image must fail without auth, succeed with auth
    assert integration_client.get(xray_data["image_url"]).status_code == 401
    img_bytes_res = integration_client.get(xray_data["image_url"], headers=headers)
    assert img_bytes_res.status_code == 200
    assert img_bytes_res.headers["content-type"] == "image/png"

    # Also verify DICOM upload + PNG browser rendering
    dcm_res = integration_client.post(
        "/api/v1/xrays/upload",
        headers=headers,
        data={"patient_id": p1_id},
        files={"file": ("phantom.dcm", make_synthetic_dicom_bytes(256, 256), "application/dicom")},
    )
    assert dcm_res.status_code == 201
    dcm_img_res = integration_client.get(dcm_res.json()["image_url"], headers=headers)
    assert dcm_img_res.status_code == 200
    assert dcm_img_res.headers["content-type"] == "image/png"

    # 3. Prediction execution + status + results
    pred_res = integration_client.post(
        "/api/v1/predictions",
        headers=headers,
        json={"xray_image_id": xray_data["id"]},
    )
    assert pred_res.status_code == 201
    pred_data = pred_res.json()
    pred_id = pred_data["id"]
    assert pred_data["status"] == "COMPLETED"
    assert pred_data["is_mock_or_test_mode"] is True
    assert pred_data["model_version"] == "densenet121-test-double-v1"
    assert len(pred_data["results"]) == 14

    status_check = integration_client.get(f"/api/v1/predictions/{pred_id}/status", headers=headers)
    assert status_check.status_code == 200
    assert status_check.json()["status"] == "COMPLETED"

    results_check = integration_client.get(
        f"/api/v1/predictions/{pred_id}/results", headers=headers
    )
    assert results_check.status_code == 200
    assert len(results_check.json()) == 14

    # 4. Grad-CAM explainability generation & image verification
    expl_res = integration_client.post(
        f"/api/v1/predictions/{pred_id}/explanations",
        headers=headers,
        json={"disease_label": "Cardiomegaly"},
    )
    assert expl_res.status_code == 201
    expl_data = expl_res.json()
    assert expl_data["disease_label"] == "Cardiomegaly"
    assert expl_data["is_test_artifact"] is True
    assert (expl_data["heatmap_width"], expl_data["heatmap_height"]) == (280, 240)

    heatmap_bin = integration_client.get(expl_data["heatmap_image_url"], headers=headers)
    overlay_bin = integration_client.get(expl_data["overlay_image_url"], headers=headers)
    assert heatmap_bin.status_code == 200
    assert overlay_bin.status_code == 200
    assert Image.open(BytesIO(heatmap_bin.content)).size == (280, 240)
    assert Image.open(BytesIO(overlay_bin.content)).size == (280, 240)

    # 5. Structured report generation, edit, approval, and post-approval lock
    rep_res = integration_client.post(f"/api/v1/predictions/{pred_id}/reports", headers=headers)
    assert rep_res.status_code == 201
    rep_data = rep_res.json()
    rep_id = rep_data["id"]
    assert rep_data["is_ai_generated_draft"] is True
    assert rep_data["review_status"] == "PENDING_REVIEW"

    patch_rep = integration_client.patch(
        f"/api/v1/reports/{rep_id}",
        headers=headers,
        json={"professional_observations": "Confirmed phantom test observation."},
    )
    assert patch_rep.status_code == 200
    assert patch_rep.json()["professional_observations"] == "Confirmed phantom test observation."

    approve_res = integration_client.post(
        f"/api/v1/reports/{rep_id}/review",
        headers=headers,
        json={"decision": "APPROVED", "comments": "Approved in integration test."},
    )
    assert approve_res.status_code == 200
    approved = approve_res.json()
    assert approved["review_status"] == "APPROVED"
    assert approved["is_ai_generated_draft"] is False
    assert approved["reviews"][0]["reviewer_email"] == user.email

    # Editing an approved report must be rejected
    edit_after_approve = integration_client.patch(
        f"/api/v1/reports/{rep_id}",
        headers=headers,
        json={"professional_observations": "Should be blocked"},
    )
    assert edit_after_approve.status_code == 409

    # 6. Separate patient rejection workflow & history isolation
    p2 = integration_client.post(
        "/api/v1/patients",
        headers=headers,
        json={
            "mrn": "SYN-INT-002",
            "full_name": "Synthetic Integration Two",
            "date_of_birth": "1990-11-11",
            "sex": "M",
        },
    ).json()
    xray2 = integration_client.post(
        "/api/v1/xrays/upload",
        headers=headers,
        data={"patient_id": p2["id"]},
        files={"file": ("p2.png", make_synthetic_png_bytes(256, 256), "image/png")},
    ).json()
    pred2 = integration_client.post(
        "/api/v1/predictions",
        headers=headers,
        json={"xray_image_id": xray2["id"]},
    ).json()
    rep2 = integration_client.post(f"/api/v1/predictions/{pred2['id']}/reports", headers=headers).json()
    reject_res = integration_client.post(
        f"/api/v1/reports/{rep2['id']}/review",
        headers=headers,
        json={"decision": "REJECTED", "comments": "Rejected in integration test."},
    )
    assert reject_res.status_code == 200
    assert reject_res.json()["review_status"] == "REJECTED"

    # Patient history isolation check
    hist1 = integration_client.get(f"/api/v1/patients/{p1_id}/history", headers=headers)
    assert hist1.status_code == 200
    h1_data = hist1.json()
    assert h1_data["total_xrays"] == 2
    assert all(entry["xray_image"]["patient_id"] == p1_id for entry in h1_data["entries"])

    # 7. Dashboard summary accuracy check
    dash = integration_client.get("/api/v1/dashboard/summary", headers=headers)
    assert dash.status_code == 200
    d_data = dash.json()
    assert d_data["total_patients"] == 2
    assert d_data["total_xray_images"] == 3
    assert d_data["total_analyzed_images"] == 2
    assert d_data["approved_reports"] == 1
    assert d_data["rejected_reports"] == 1
    assert d_data["pending_reports"] == 0


def test_strict_mode_api_prediction_and_gradcam_with_colab_checkpoint(
    test_settings: Settings,
    db_session: Session,
    test_storage: PrivateStorageService,
    clinician_account: tuple[User, str],
) -> None:
    ckpt_path = PROJECT_ROOT / "backend" / "ml" / "checkpoints" / "densenet121_full_unweighted.pt"
    if not ckpt_path.exists():
        pytest.skip(f"Integrated checkpoint not present locally: {ckpt_path}")

    strict_settings = test_settings.model_copy(
        update={
            "MODEL_RUNTIME_MODE": "strict",
            "MODEL_CHECKPOINT_PATH": str(ckpt_path),
            "MODEL_DEVICE": "auto",
        }
    )
    app = create_app(custom_settings=strict_settings)
    engine = InferenceEngine(strict_settings)

    def _override_db() -> Generator[Session]:
        yield db_session

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_settings] = lambda: strict_settings
    app.dependency_overrides[get_storage_service] = lambda: test_storage
    app.dependency_overrides[get_inference_engine] = lambda: engine

    user, pw = clinician_account
    with TestClient(app) as client:
        headers = _auth_headers(client, user.email, pw)

        status_res = client.get("/api/v1/models/status", headers=headers)
        assert status_res.status_code == 200
        primary = status_res.json()["primary_model"]
        assert primary["inference_available"] is True
        assert primary["is_trained"] is True
        assert primary["status_code"] == "TRAINED_CHECKPOINT_READY"
        assert primary["labels"] == CHEXPERT_LABELS
        assert "intermediate research checkpoint" in primary["message"]

        patient_res = client.post(
            "/api/v1/patients",
            headers=headers,
            json={
                "mrn": "SYN-COLAB-01",
                "full_name": "Colab Checkpoint Verify Patient",
                "date_of_birth": "1980-04-12",
                "sex": "F",
            },
        )
        assert patient_res.status_code == 201
        patient_id = patient_res.json()["id"]

        upload_res = client.post(
            "/api/v1/xrays/upload",
            headers=headers,
            data={"patient_id": patient_id, "view_position": "PA"},
            files={"file": ("colab_check.png", make_synthetic_png_bytes(320, 256), "image/png")},
        )
        assert upload_res.status_code == 201
        xray_id = upload_res.json()["id"]

        pred_res = client.post(
            "/api/v1/predictions",
            headers=headers,
            json={"xray_image_id": xray_id},
        )
        assert pred_res.status_code == 201
        pred = pred_res.json()
        assert pred["status"] == "COMPLETED"
        assert pred["is_trained_model"] is True
        assert pred["is_mock_or_test_mode"] is False
        assert len(pred["results"]) == 14
        assert {item["disease_label"] for item in pred["results"]} == set(CHEXPERT_LABELS)

        cam_res = client.post(
            f"/api/v1/predictions/{pred['id']}/explanations",
            headers=headers,
            json={"disease_label": "Cardiomegaly"},
        )
        assert cam_res.status_code == 201
        cam = cam_res.json()
        assert cam["disease_label"] == "Cardiomegaly"
        assert cam["target_layer"] == "features.norm5_post_relu"
        assert (cam["heatmap_width"], cam["heatmap_height"]) == (320, 256)

        hm_res = client.get(cam["heatmap_image_url"], headers=headers)
        ov_res = client.get(cam["overlay_image_url"], headers=headers)
        assert hm_res.status_code == 200
        assert ov_res.status_code == 200
        assert Image.open(BytesIO(hm_res.content)).size == (320, 256)
        assert Image.open(BytesIO(ov_res.content)).size == (320, 256)


def test_model_selection_compare_and_architecture_matched_gradcam(
    integration_client: TestClient,
    clinician_account: tuple[User, str],
) -> None:
    user, pw = clinician_account
    headers = _auth_headers(integration_client, user.email, pw)

    patient_res = integration_client.post(
        "/api/v1/patients",
        headers=headers,
        json={
            "mrn": "SYN-CMP-001",
            "full_name": "Dual Model Compare Patient",
            "date_of_birth": "1982-09-10",
            "sex": "M",
        },
    )
    assert patient_res.status_code == 201
    patient_id = patient_res.json()["id"]

    upload_res = integration_client.post(
        "/api/v1/xrays/upload",
        headers=headers,
        data={"patient_id": patient_id, "view_position": "PA"},
        files={"file": ("compare_xray.png", make_synthetic_png_bytes(300, 240), "image/png")},
    )
    assert upload_res.status_code == 201
    xray_id = upload_res.json()["id"]

    # Explicit single-model Swin-T prediction via model_architecture selector
    swin_res = integration_client.post(
        "/api/v1/predictions",
        headers=headers,
        json={"xray_image_id": xray_id, "model_architecture": "swin_t"},
    )
    assert swin_res.status_code == 201
    swin_pred = swin_res.json()
    assert "swin_t" in swin_pred["model_version"].lower()
    assert len(swin_pred["results"]) == 14

    # Architecture-matched Grad-CAM on Swin prediction must target Swin layer
    swin_cam_res = integration_client.post(
        f"/api/v1/predictions/{swin_pred['id']}/explanations",
        headers=headers,
        json={"disease_label": "Cardiomegaly"},
    )
    assert swin_cam_res.status_code == 201
    assert swin_cam_res.json()["target_layer"] == "backbone.features_norm_permuted"

    # Invalid architecture must fail validation loudly (422)
    bad_arch = integration_client.post(
        "/api/v1/predictions",
        headers=headers,
        json={"xray_image_id": xray_id, "model_architecture": "resnet50"},
    )
    assert bad_arch.status_code == 422

    # Dual-model comparison endpoint must execute both architectures cleanly
    cmp_res = integration_client.post(
        "/api/v1/predictions/compare",
        headers=headers,
        json={"xray_image_id": xray_id},
    )
    assert cmp_res.status_code == 201
    cmp_data = cmp_res.json()
    assert cmp_data["densenet121"]["available"] is True
    assert cmp_data["swin_t"]["available"] is True
    dense_cmp = cmp_data["densenet121"]["prediction"]
    swin_cmp = cmp_data["swin_t"]["prediction"]
    assert "densenet121" in dense_cmp["model_version"].lower()
    assert "swin_t" in swin_cmp["model_version"].lower()
    assert isinstance(cmp_data["top_agreement"], bool)
    assert isinstance(cmp_data["positive_label_overlap"], list)


def test_real_dual_checkpoints_strict_compare_and_partial_availability(
    tmp_path: Path,
    test_settings: Settings,
    db_session: Session,
    test_storage: PrivateStorageService,
    clinician_account: tuple[User, str],
) -> None:
    dense_ckpt = PROJECT_ROOT / "backend" / "ml" / "checkpoints" / "densenet121_full_unweighted.pt"
    swin_ckpt = PROJECT_ROOT / "backend" / "ml" / "checkpoints" / "swin_t_full_unweighted.pt"
    if not dense_ckpt.exists() or not swin_ckpt.exists():
        pytest.skip("Real DenseNet-121 and Swin-T checkpoints required for strict dual test.")

    dual_settings = test_settings.model_copy(
        update={
            "MODEL_RUNTIME_MODE": "strict",
            "MODEL_CHECKPOINT_PATH": str(dense_ckpt),
            "SWIN_CHECKPOINT_PATH": str(swin_ckpt),
            "MODEL_DEVICE": "auto",
        }
    )
    app = create_app(custom_settings=dual_settings)
    engine = InferenceEngine(dual_settings)

    def _override_db() -> Generator[Session]:
        yield db_session

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_settings] = lambda: dual_settings
    app.dependency_overrides[get_storage_service] = lambda: test_storage
    app.dependency_overrides[get_inference_engine] = lambda: engine

    user, pw = clinician_account
    with TestClient(app) as client:
        headers = _auth_headers(client, user.email, pw)

        status_res = client.get("/api/v1/models/status", headers=headers)
        assert status_res.status_code == 200
        models_json = status_res.json()
        assert models_json["primary_model"]["parameter_count"] == 6_968_206
        assert models_json["primary_model"]["best_epoch"] == 4
        assert models_json["comparison_model"]["parameter_count"] == 27_530_120
        assert models_json["comparison_model"]["best_epoch"] == 8
        assert models_json["comparison_model"]["is_trained"] is True

        p_res = client.post(
            "/api/v1/patients",
            headers=headers,
            json={
                "mrn": "SYN-DUAL-STRICT-01",
                "full_name": "Strict Dual Model Patient",
                "date_of_birth": "1975-03-11",
                "sex": "F",
            },
        )
        assert p_res.status_code == 201
        xray_res = client.post(
            "/api/v1/xrays/upload",
            headers=headers,
            data={"patient_id": p_res.json()["id"], "view_position": "AP"},
            files={"file": ("dual_strict.png", make_synthetic_png_bytes(280, 256), "image/png")},
        )
        assert xray_res.status_code == 201
        xray_id = xray_res.json()["id"]

        cmp_res = client.post(
            "/api/v1/predictions/compare",
            headers=headers,
            json={"xray_image_id": xray_id},
        )
        assert cmp_res.status_code == 201
        cmp_data = cmp_res.json()
        assert cmp_data["densenet121"]["available"] is True
        assert cmp_data["swin_t"]["available"] is True
        dense_pred_id = cmp_data["densenet121"]["prediction"]["id"]
        swin_pred_id = cmp_data["swin_t"]["prediction"]["id"]

        # Verify Grad-CAM routes each prediction strictly to its generating architecture
        d_cam = client.post(
            f"/api/v1/predictions/{dense_pred_id}/explanations",
            headers=headers,
            json={"disease_label": "Cardiomegaly"},
        )
        s_cam = client.post(
            f"/api/v1/predictions/{swin_pred_id}/explanations",
            headers=headers,
            json={"disease_label": "Cardiomegaly"},
        )
        assert d_cam.status_code == 201
        assert s_cam.status_code == 201
        assert d_cam.json()["target_layer"] == "features.norm5_post_relu"
        assert s_cam.json()["target_layer"] == "backbone.features_norm_permuted"

    # Partial strict-mode compare: Swin checkpoint absent must report swin_t unavailable without fallback
    partial_settings = dual_settings.model_copy(
        update={"SWIN_CHECKPOINT_PATH": str(tmp_path / "missing_swin.pt")}
    )
    app_partial = create_app(custom_settings=partial_settings)
    engine_partial = InferenceEngine(partial_settings)
    app_partial.dependency_overrides[get_db] = _override_db
    app_partial.dependency_overrides[get_settings] = lambda: partial_settings
    app_partial.dependency_overrides[get_storage_service] = lambda: test_storage
    app_partial.dependency_overrides[get_inference_engine] = lambda: engine_partial

    with TestClient(app_partial) as client_partial:
        headers_p = _auth_headers(client_partial, user.email, pw)
        # Re-use existing patient/xray is isolated by session, create cleanly
        p2 = client_partial.post(
            "/api/v1/patients",
            headers=headers_p,
            json={
                "mrn": "SYN-DUAL-PARTIAL-01",
                "full_name": "Partial Compare Patient",
                "date_of_birth": "1978-08-22",
                "sex": "M",
            },
        )
        x2 = client_partial.post(
            "/api/v1/xrays/upload",
            headers=headers_p,
            data={"patient_id": p2.json()["id"], "view_position": "PA"},
            files={"file": ("partial.png", make_synthetic_png_bytes(256, 256), "image/png")},
        )
        partial_cmp = client_partial.post(
            "/api/v1/predictions/compare",
            headers=headers_p,
            json={"xray_image_id": x2.json()["id"]},
        )
        assert partial_cmp.status_code == 201
        pdata = partial_cmp.json()
        assert pdata["densenet121"]["available"] is True
        assert pdata["densenet121"]["prediction"] is not None
        assert pdata["swin_t"]["available"] is False
        assert pdata["swin_t"]["prediction"] is None
        assert pdata["swin_t"]["status_code"] == "UNAVAILABLE_NO_TRAINED_CHECKPOINT"
        assert pdata["top_agreement"] is None
