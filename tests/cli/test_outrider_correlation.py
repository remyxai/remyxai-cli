"""Dispatch correlation consumer: stale and ambiguous runs are rejected by
construction, never selected by list order or wall-clock heuristics.

The campaign hit three stale-run bindings: the dispatch API returns no run
id, so controllers polled `gh run list` and matched the WRONG (older) run.
The contract completed here: a client-ref rides the dispatch, the run
echoes it into its execution-receipt artifact, and binding happens ONLY
when exactly one candidate run's receipt carries the ref.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from remyxai.cli.outrider_actions import (  # noqa: E402
    bind_dispatch_runs,
    _new_client_ref,
    CLIENT_REF_PATTERN,
)

DISPATCH_AT = "2026-12-28T22:00:00Z"


def _run(rid, created_at, status="completed", attempt=1):
    return {"id": rid, "created_at": created_at,
            "status": status, "conclusion": "success", "run_attempt": attempt}


def _receipt(ref, run_id=None, attempt="1"):
    # Strict binding requires the FULL identity triple: ref + run id +
    # attempt. A receipt missing the run fields cannot bind (that is the
    # round-3 contract — absence is not a match).
    r = {"client_ref": ref, "status": "branch_pushed_no_pr",
         "branch": "remyx-recommendation/x",
         "base_sha": "a" * 40, "head_sha": "b" * 40}
    if run_id is not None:
        r["github_run_id"] = str(run_id)
        r["github_run_attempt"] = attempt
    return r


def test_stale_run_is_never_selected():
    """The Gateformer replay: a completed run from BEFORE the dispatch
    instant exists and is the newest finisher — it still cannot bind,
    because it predates the request."""
    ref = "ot-20261228T215959Z-beef"
    stale = _run(111, "2026-12-20T10:00:00Z")
    fresh_pending = _run(222, "2026-12-28T22:00:30Z", status="in_progress")
    verdict = bind_dispatch_runs(
        ref, DISPATCH_AT,
        [stale, fresh_pending],
        {111: _receipt(ref, 111), 222: None},  # stale run carries ref+id!
    )
    assert verdict["verdict"] == "pending"   # the fresh run is still open
    assert verdict["rejected_stale"] == 1    # the stale run can never bind
    # and once the fresh run completes WITHOUT the ref, it stays unbound:
    fresh_pending["status"] = "completed"
    verdict2 = bind_dispatch_runs(
        ref, DISPATCH_AT,
        [stale, fresh_pending],
        {111: _receipt(ref), 222: {"client_ref": ""}},
    )
    assert verdict2["verdict"] == "unbound"
    assert verdict2["rejected_stale"] == 1


def test_unique_receipt_match_binds():
    ref = "ot-x"
    run = _run(222, "2026-12-28T22:00:30Z")
    other = _run(333, "2026-12-28T22:01:00Z")
    verdict = bind_dispatch_runs(
        ref, DISPATCH_AT, [run, other],
        {222: _receipt(ref, 222), 333: _receipt("ot-other", 333)},
    )
    assert verdict["verdict"] == "bound"
    assert verdict["run"]["id"] == 222
    assert verdict["receipt"]["client_ref"] == ref


def test_two_runs_claiming_same_ref_is_ambiguous_and_refused():
    """Two candidate runs carrying the SAME ref (e.g. a manual re-run of the
    same dispatch inputs) — refuse rather than guess."""
    ref = "ot-x"
    r1 = _run(222, "2026-12-28T22:00:30Z")
    r2 = _run(223, "2026-12-28T22:00:45Z")
    verdict = bind_dispatch_runs(
        ref, DISPATCH_AT, [r1, r2],
        {222: _receipt(ref, 222), 223: _receipt(ref, 223)},
    )
    assert verdict["verdict"] == "ambiguous"
    assert sorted(verdict["matches"]) == [222, 223]


def test_newer_run_without_the_ref_does_not_win():
    """A different dispatch's fresh run (different ref) finishing first must
    not be bound to THIS request — the earlier failure mode of list-order
    selection."""
    ref = "ot-mine"
    mine = _run(222, "2026-12-28T22:00:30Z", status="in_progress")
    theirs = _run(333, "2026-12-28T22:00:40Z")   # newer, completed, other ref
    verdict = bind_dispatch_runs(
        ref, DISPATCH_AT, [theirs, mine],
        {333: _receipt("ot-theirs"), 222: None},
    )
    # theirs completed with another ref and CANNOT bind; mine is still
    # open, so the verdict is pending-until-quiet, then unbound.
    assert verdict["verdict"] == "pending"
    mine["status"] = "completed"
    verdict2 = bind_dispatch_runs(
        ref, DISPATCH_AT, [theirs, mine],
        {333: _receipt("ot-theirs"), 222: {"client_ref": ""}},
    )
    assert verdict2["verdict"] == "unbound"


def test_old_install_without_client_ref_stays_unbound():
    """A pre-correlation install drops the client-ref input: no receipt can
    match, so the verdict is explicitly unbound — never a guessed bind."""
    ref = "ot-x"
    run = _run(222, "2026-12-28T22:00:30Z")
    verdict = bind_dispatch_runs(
        ref, DISPATCH_AT, [run], {222: {"client_ref": ""}},
    )
    assert verdict["verdict"] == "unbound"


def test_client_ref_charset_rejects_output_injection():
    assert CLIENT_REF_PATTERN.fullmatch("ot-20261228T220000Z-1a2b")
    assert CLIENT_REF_PATTERN.fullmatch("loop12.b:case@2")
    assert not CLIENT_REF_PATTERN.fullmatch("x\npr_url=http://evil")
    assert not CLIENT_REF_PATTERN.fullmatch("has space")
    assert not CLIENT_REF_PATTERN.fullmatch("y" * 129)
    assert CLIENT_REF_PATTERN.fullmatch("z" * 128)


def test_generated_refs_are_unique_and_valid():
    refs = {_new_client_ref() for _ in range(50)}
    assert len(refs) == 50
    for r in refs:
        assert CLIENT_REF_PATTERN.fullmatch(r)
        assert r.startswith("ot-")
