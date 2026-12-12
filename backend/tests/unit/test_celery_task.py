"""Unit tests for Celery worker configuration and prediction task wiring."""

from __future__ import annotations

from app.workers.celery_app import celery_app
from app.workers.tasks import run_prediction_task


def test_celery_task_registered_and_configured() -> None:
    assert "cxr.run_prediction" in celery_app.tasks
    assert run_prediction_task.name == "cxr.run_prediction"
    assert celery_app.conf.task_serializer == "json"
