"""Unit tests for verified research artifact loading, provenance checks, and plot allowlist."""

from __future__ import annotations

import pytest
from app.core.config import PROJECT_ROOT
from app.core.exceptions import NotFoundError
from app.ml.constants import CHEXPERT_LABELS
from app.services.research_service import (
    ALLOWLISTED_RESEARCH_PLOTS,
    ResearchArtifactsUnavailableError,
    get_allowlisted_research_plot_bytes,
    get_research_summary,
)


def test_research_summary_loads_verified_densenet_swin_and_bootstrap_artifacts() -> None:
    summary = get_research_summary(project_root=PROJECT_ROOT, api_prefix="/api/v1")

    assert summary.dataset_name == "CheXpert-v1.0-small"
    assert summary.labels == CHEXPERT_LABELS
    assert summary.dataset_counts.training_records == 152_895
    assert summary.dataset_counts.development_records == 38_132
    assert summary.dataset_counts.official_validation_records == 202
    assert summary.dataset_counts.patient_overlap_train_dev == 0
    assert len(summary.class_imbalance) == 42

    assert [m.architecture for m in summary.models] == ["densenet121", "swin_t"]
    dense, swin = summary.models

    assert dense.provenance_verified is True
    assert dense.checkpoint_sha256 == "49397D8EE2D6E61399F030E3865F4FF960D21EDC23099C183C5ABE30968007A8"
    assert dense.best_epoch == 4
    assert dense.total_parameters == 6_968_206
    assert len(dense.training_history) == 4
    assert dense.dev_evaluation.num_samples == 38_132
    assert dense.official_valid_evaluation.num_samples == 202
    assert dense.official_valid_evaluation.unavailable_roc_classes == ["Fracture"]
    assert dense.official_valid_evaluation.overall.macro_roc_auc == pytest.approx(0.851561, rel=1e-4)
    assert dense.official_valid_evaluation.overall.macro_f1 == pytest.approx(0.429419, rel=1e-4)

    assert swin.provenance_verified is True
    assert swin.checkpoint_sha256 == "CA603A82AA43818A9DEA6708A9281CAAC7793A1E11542B8DF9C4D45929A97965"
    assert swin.best_epoch == 8
    assert swin.total_parameters == 27_530_120
    assert len(swin.training_history) == 8
    assert swin.dev_evaluation.num_samples == 38_132
    assert swin.official_valid_evaluation.num_samples == 202
    assert swin.official_valid_evaluation.overall.macro_roc_auc == pytest.approx(0.718961, rel=1e-4)
    assert swin.official_valid_evaluation.overall.macro_f1 == pytest.approx(0.358962, rel=1e-4)

    assert summary.bootstrap.bootstrap_replicates == 5000
    assert summary.bootstrap.unique_patients == 200
    assert summary.bootstrap.images == 202
    agg_map = {row.metric: row for row in summary.bootstrap.aggregate_results}
    assert agg_map["Macro AUROC"].observed_delta == pytest.approx(0.132600, rel=1e-4)
    assert agg_map["Macro AUROC"].delta_ci_95_lower == pytest.approx(0.048764, rel=1e-4)
    assert agg_map["Macro AUROC"].delta_ci_95_upper == pytest.approx(0.157106, rel=1e-4)
    assert agg_map["Macro F1"].observed_delta == pytest.approx(0.070456, rel=1e-4)
    assert len(summary.bootstrap.per_disease_results) == 28

    assert summary.manuscript.available is False
    assert summary.manuscript.url is None
    assert len(summary.comparison_disclosures) >= 3
    assert len(summary.limitations) >= 3
    assert len(summary.plots) == len(ALLOWLISTED_RESEARCH_PLOTS)
    assert all(p.available for p in summary.plots)


def test_allowlisted_plots_and_missing_artifact_error_handling(tmp_path) -> None:
    for key in ALLOWLISTED_RESEARCH_PLOTS:
        content, media_type = get_allowlisted_research_plot_bytes(key, project_root=PROJECT_ROOT)
        assert media_type == "image/png"
        assert content.startswith(b"\x89PNG\r\n\x1a\n")

    for bad_key in ("../.env", "densenet_roc_curves/../../etc/passwd", "nonexistent_plot", ""):
        with pytest.raises(NotFoundError):
            get_allowlisted_research_plot_bytes(bad_key, project_root=PROJECT_ROOT)

    with pytest.raises(ResearchArtifactsUnavailableError):
        get_research_summary(project_root=tmp_path, api_prefix="/api/v1")
