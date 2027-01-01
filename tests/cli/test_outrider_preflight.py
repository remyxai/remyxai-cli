"""Preflight regression coverage — the W#4 authorization-fidelity gap.

Observed 2027-01-01: the installed workflow declared no timeout input; the
requested 1500s was dropped with a warning and the run executed on the
baked 3600s (2.4x the authorized bound) until cancelled by hand. The
trigger now refuses that case; preflight verifies the remaining, subtler
one — an input the workflow DECLARES but never FORWARDS to the action.
"""
import click
import pytest

from remyxai.cli import outrider_actions

SHA = "a" * 40
EXPECT = SHA

GOOD_WF = """
on:
  workflow_dispatch:
    inputs:
      agent:
        default: 'claude'
      claude-timeout:
        description: wall-clock seconds
        default: '1500'
jobs:
  recommend:
    steps:
      - uses: remyxai/outrider-action@v1
        with:
          agent-timeout: ${{ inputs.claude-timeout }}
""".lstrip()

# Declares the input but the action mapping carries a baked literal:
# "declared is not honored" — the exact failure mode preflight exists for.
DECLARED_NOT_FORWARDED = GOOD_WF.replace(
    "agent-timeout: ${{ inputs.claude-timeout }}",
    "agent-timeout: '3600'")

NO_TIMEOUT_INPUT = """
on:
  workflow_dispatch:
    inputs:
      agent:
        default: 'claude'
jobs:
  recommend:
    steps:
      - uses: remyxai/outrider-action@v1
        with:
          mode: ${{ inputs.mode }}
""".lstrip()


def _preflight(monkeypatch, wf_body, ref="master", resolved=SHA,
              expect=EXPECT, timeout=1500, provider=None, model=None):
    monkeypatch.setattr(outrider_actions, "_resolve_dispatch_ref",
                        lambda repo, r: (resolved, "branch"))
    monkeypatch.setattr(outrider_actions, "_fetch_installed_workflow",
                        lambda repo, branch, timeout_s=30.0: wf_body)
    return outrider_actions.handle_outrider_preflight(
        repo="owner/name", ref=ref, expect_sha=expect,
        agent_timeout=timeout, provider=provider, model=model)


def test_green_when_declared_and_forwarded(monkeypatch, capsys):
    out = _preflight(monkeypatch, GOOD_WF)
    assert out["failures"] == []
    txt = capsys.readouterr().out
    assert "preflight green" in txt
    assert "forwarded via `agent-timeout`" in txt
    assert "unset default 1500" in txt, "must report the fallback bound"


def test_declared_but_not_forwarded_fails(monkeypatch, capsys):
    """A workflow can declare the input yet never forward it — accepting
    the dispatch would silently run on the baked literal. Declared is not
    honored; this must FAIL, not pass."""
    with pytest.raises(click.ClickException, match="preflight FAILED"):
        _preflight(monkeypatch, DECLARED_NOT_FORWARDED)
    assert "never forwards" in capsys.readouterr().out


def test_undeclared_timeout_fails_with_reprovision_hint(monkeypatch, capsys):
    with pytest.raises(click.ClickException, match="preflight FAILED"):
        _preflight(monkeypatch, NO_TIMEOUT_INPUT)
    assert "outrider init" in capsys.readouterr().out


def test_unreadable_workflow_fails_closed(monkeypatch, capsys):
    monkeypatch.setattr(outrider_actions, "_resolve_dispatch_ref",
                        lambda repo, r: (SHA, "branch"))
    monkeypatch.setattr(outrider_actions, "_fetch_installed_workflow",
                        lambda repo, branch, timeout_s=30.0: None)
    with pytest.raises(click.ClickException, match="preflight FAILED"):
        outrider_actions.handle_outrider_preflight(
            repo="owner/name", ref="master", agent_timeout=1500)
    assert "refusing to guess" in capsys.readouterr().out


def test_unit_error_fails_before_any_fetch(monkeypatch):
    """The W#4 attempt-1 unit error (25 meaning minutes): preflight
    rejects it before any remote call."""
    calls = []
    monkeypatch.setattr(outrider_actions, "_resolve_dispatch_ref",
                        lambda repo, r: calls.append(r) or (SHA, "branch"))
    with pytest.raises(click.ClickException,
                       match="SECONDS, minimum 60"):
        outrider_actions.handle_outrider_preflight(
            repo="owner/name", ref="master", agent_timeout=25)
    assert calls == [], "unit validation must precede remote resolution"


def test_pinned_base_mismatch_fails(monkeypatch, capsys):
    other = "b" * 40
    with pytest.raises(click.ClickException, match="preflight FAILED"):
        _preflight(monkeypatch, GOOD_WF, resolved=other)
    assert "pinned base mismatch" in capsys.readouterr().out


def test_no_timeout_requested_reports_default_only(monkeypatch, capsys):
    out = _preflight(monkeypatch, GOOD_WF, timeout=None)
    assert out["failures"] == []
    assert "workflow default" in capsys.readouterr().out


def test_ref_resolution_rejects_sha_only_apis(monkeypatch, capsys):
    """The W#4 attempt-2 finding: a 40-hex SHA is resolvable for PINNING
    but the dispatch API needs a name — preflight must say so."""
    monkeypatch.setattr(outrider_actions, "_resolve_dispatch_ref",
                        lambda repo, r: (SHA, "sha"))
    monkeypatch.setattr(outrider_actions, "_fetch_installed_workflow",
                        lambda repo, branch, timeout_s=30.0: GOOD_WF)
    outrider_actions.handle_outrider_preflight(
        repo="owner/name", ref=SHA, expect_sha=SHA, agent_timeout=1500)
    assert "dispatch the branch name" in capsys.readouterr().out
