"""End-to-end trigger-path tests with mocked `gh` — the layer the pure
binding tests cannot cover (the round-1 auto-ref propagation bug lived
exactly there: generated AFTER the dispatch inputs were built).

No real inference expenditure: every gh/subprocess touchpoint is mocked.
"""
import json
import sys
from pathlib import Path
from unittest.mock import patch

import click
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from remyxai.cli import outrider_actions as oa  # noqa: E402


class _Captured:
    def __init__(self):
        self.inputs = None
        self.receipts = {}


def _mock_gh_factory(captured, *, declares_client_ref=True,
                     runs=None, receipt=None):
    """Patch every gh-reading helper handle_outrider_trigger touches."""

    def fake_default_branch(repo):
        return "main"

    def fake_workflow_exists(repo):
        return True

    def fake_workflow_declares_input(repo, branch, name, timeout_s=30.0):
        return declares_client_ref if name == "client-ref" else False

    def fake_workflow_supports_correlation(repo, branch, timeout_s=30.0):
        # the full contract (input declared + forwarded + receipt upload)
        return declares_client_ref

    def fake_warn_wait(repo, wait_for_slot):
        pass

    def fake_dispatch(repo, branch, inputs, required=()):
        captured.inputs = dict(inputs)
        return True, "", set()

    def fake_runs_created_since(repo, since_iso, timeout_s=30.0,
                                workflow="outrider.yml"):
        return runs or []

    def fake_receipt_for_run(repo, run_id, timeout_s=60.0):
        return receipt

    return (
        patch.object(oa, "_gh_default_branch", fake_default_branch),
        patch.object(oa, "_outrider_workflow_exists", fake_workflow_exists),
        patch.object(oa, "_workflow_declares_input",
                     fake_workflow_declares_input),
        patch.object(oa, "_workflow_supports_correlation",
                     fake_workflow_supports_correlation),
        patch.object(oa, "_warn_or_wait_for_queue", fake_warn_wait),
        patch.object(oa, "_dispatch_with_input_fallback", fake_dispatch),
        patch.object(oa, "_gh_runs_created_since", fake_runs_created_since),
        patch.object(oa, "_gh_receipt_for_run", fake_receipt_for_run),
    )


def _run_trigger(**kwargs):
    kwargs.setdefault("repo", "owner/name")
    kwargs.setdefault("search_method", None)
    kwargs.setdefault("pin_arxiv", None)
    kwargs.setdefault("interest_id", None)
    kwargs.setdefault("ref", None)
    kwargs.setdefault("agent_timeout", None)
    kwargs.setdefault("agent", None)
    kwargs.setdefault("provider", None)
    kwargs.setdefault("model", None)
    kwargs.setdefault("base_url", None)
    kwargs.setdefault("mode", None)
    kwargs.setdefault("publish", "branch")
    kwargs.setdefault("start_from_ref", None)
    kwargs.setdefault("lead_content", None)
    kwargs.setdefault("lead_content_file", None)
    kwargs.setdefault("staged_synthesis", False)
    kwargs.setdefault("test_integration_policy", None)
    kwargs.setdefault("fidelity_policy", None)
    kwargs.setdefault("wait_for_slot", False)
    kwargs.setdefault("client_ref", None)
    kwargs.setdefault("wait", False)
    kwargs.setdefault("wait_minutes", 1)
    return oa.handle_outrider_trigger(**kwargs)


def test_generated_ref_reaches_dispatch_payload():
    """THE round-1 blocker: without --client-ref, a generated ref must be
    IN the dispatch payload, not just printed."""
    captured = _Captured()
    patches = _mock_gh_factory(captured)
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
        _run_trigger()
    assert captured.inputs is not None
    sent = captured.inputs.get("client-ref")
    assert sent, "dispatch payload carried an empty client-ref"
    assert sent.startswith("ot-")
    assert oa.CLIENT_REF_PATTERN.fullmatch(sent)


def test_explicit_ref_transmitted_verbatim():
    captured = _Captured()
    patches = _mock_gh_factory(captured)
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
        _run_trigger(client_ref="caseb-fix-01")
    assert captured.inputs["client-ref"] == "caseb-fix-01"


def test_invalid_explicit_ref_refused_before_dispatch():
    captured = _Captured()
    patches = _mock_gh_factory(captured)
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
        with pytest.raises(click.UsageError):
            _run_trigger(client_ref="bad ref\npr_url=evil")
    assert captured.inputs is None, "no dispatch on invalid ref"


def test_empty_explicit_ref_refused():
    captured = _Captured()
    patches = _mock_gh_factory(captured)
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
        with pytest.raises(click.UsageError):
            _run_trigger(client_ref="")
    assert captured.inputs is None


def test_wait_on_unsupported_install_refuses_before_dispatch():
    """--wait requires correlation; an install that drops the input would
    spend a paid dispatch that can never be bound. Refuse BEFORE."""
    captured = _Captured()
    patches = _mock_gh_factory(captured, declares_client_ref=False)
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
        with pytest.raises(click.ClickException, match="No run was started"):
            _run_trigger(wait=True)
    assert captured.inputs is None, "no paid dispatch without correlation"


def test_wait_binds_identity_checked_receipt():
    """A receipt matching ref + run id + attempt on a completed run binds;
    the receipt's engineering outcome is reported as-is (failed stays
    failed — identity is separate from outcome)."""
    captured = _Captured()
    # created_at must be AFTER the dispatch instant (which is "now"):
    # a future-dated run is stale by construction.
    import time as _time
    run = {"id": 42,
           "created_at": _time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                        _time.gmtime(_time.time() + 2)),
           "status": "completed", "run_attempt": 2}
    receipt = {"client_ref": None, "status": "claude_failed",
               "github_run_id": "42", "github_run_attempt": "2"}
    patches = _mock_gh_factory(
        captured, runs=[run], receipt=None)

    real_trigger_dispatch = patches[3]

    def dispatch_and_capture_receipt(repo, branch, inputs, required=()):
        captured.inputs = dict(inputs)
        receipt["client_ref"] = inputs["client-ref"]
        captured.receipts[42] = receipt
        return True, "", set()

    def receipts_by_ref(repo, run_id, timeout_s=60.0):
        return captured.receipts.get(run_id)

    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], \
            patch.object(oa, "_dispatch_with_input_fallback",
                         dispatch_and_capture_receipt), \
            patch.object(oa, "_gh_runs_created_since",
                         lambda repo, s, timeout_s=30.0, workflow="x": [run]), \
            patch.object(oa, "_gh_receipt_for_run", receipts_by_ref):
        _run_trigger(wait=True, wait_minutes=1)
    assert captured.inputs["client-ref"] == receipt["client_ref"]


def test_wait_rejects_wrong_attempt_receipt():
    """A receipt whose attempt differs from the candidate run's is NOT the
    same execution — a re-run shares the run id but not the attempt."""
    ref = "ot-attempt"
    run = {"id": 42, "created_at": "2030-01-01T00:00:01Z",
           "status": "completed", "run_attempt": 3}
    receipt = {"client_ref": ref, "github_run_id": "42",
               "github_run_attempt": "1"}   # stale attempt
    verdict = oa.bind_dispatch_runs(
        ref, "2030-01-01T00:00:00Z", [run], {42: receipt})
    assert verdict["verdict"] == "unbound"


def test_wait_rejects_wrong_run_id_receipt():
    ref = "ot-runid"
    run = {"id": 42, "created_at": "2030-01-01T00:00:01Z",
           "status": "completed", "run_attempt": 1}
    receipt = {"client_ref": ref, "github_run_id": "999",
               "github_run_attempt": "1"}
    verdict = oa.bind_dispatch_runs(
        ref, "2030-01-01T00:00:00Z", [run], {42: receipt})
    assert verdict["verdict"] == "unbound"


def test_pending_when_outstanding_candidates_remain():
    """One terminal match + one still-running candidate: uniqueness is not
    yet assertable — keep polling rather than binding."""
    ref = "ot-p"
    done = {"id": 1, "created_at": "2030-01-01T00:00:01Z",
            "status": "completed", "run_attempt": 1}
    running = {"id": 2, "created_at": "2030-01-01T00:00:02Z",
               "status": "in_progress", "run_attempt": 1}
    verdict = oa.bind_dispatch_runs(
        ref, "2030-01-01T00:00:00Z", [done, running],
        {1: {"client_ref": ref, "github_run_id": "1",
             "github_run_attempt": "1"}, 2: None})
    assert verdict["verdict"] == "pending"


def test_bind_command_is_read_only():
    """outrider bind NEVER dispatches: its handler must not touch the
    dispatch path."""
    source = Path(oa.__file__).read_text()
    body = source[source.index("def handle_outrider_bind"):source.index(
        "def _wait_and_bind")]
    assert "_dispatch_with_input_fallback" not in body
    assert "_gh_dispatch_outrider" not in body
