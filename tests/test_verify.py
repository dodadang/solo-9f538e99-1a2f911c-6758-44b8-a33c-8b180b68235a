"""Unit tests for the pure replica-verification classifier (verify.py)."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from app import lrmath as lr
from app import verify as v


def _baseline(rounds=10, n=6):
    rng = np.random.default_rng(3)
    x = rng.normal(size=(n, 2))
    z = x[:, 0] - x[:, 1]
    y = (lr.sigmoid(z) > 0.5).astype(np.float64)
    y[0] = 0.0
    y[1] = 1.0
    cut = (n + 1) // 2
    job = {
        "task_id": "task-abc", "rounds": rounds, "n": n,
        "x": [[float(a), float(b)] for a, b in x],
        "y": [float(t) for t in y],
        "shards": {"worker1": list(range(cut)),
                   "worker2": list(range(cut, n))},
    }
    ws, vs, _ = lr.reference_train(x, y, rounds)
    return job, [lr.to_list(w) for w in ws], [lr.to_list(t) for t in vs]


def _snapshot(job, worker_id, rnd, w, v, gen=7, *, shard_override=None,
              state_task=None, shard_task=None):
    idx = job["shards"][worker_id]
    rows = shard_override if shard_override is not None else [
        {"x": job["x"][i], "y": job["y"][i]} for i in idx]
    return {
        "worker_id": worker_id, "alive": True,
        "shard": {"task_id": shard_task or job["task_id"],
                  "worker_id": worker_id, "rows": rows, "n": len(rows)},
        "state": {"task_id": state_task or job["task_id"], "gen": gen,
                  "round": rnd, "w": w, "v": v},
        "state_error": None, "shard_error": None,
        "state_mtime_ms": 1, "shard_mtime_ms": 1,
    }


def test_consistent_at_confirmed_round():
    job, rw, rv = _baseline()
    snap = _snapshot(job, "worker1", 5, rw[5], rv[5])
    r = v.classify_replica("worker1", snap, job, rw, rv, 5)
    assert r["verdict"] == v.CONSISTENT
    assert r["checked_round"] == 5 and "at_confirmed_round" in r["codes"]


def test_consistent_round_zero_initial_state():
    job, rw, rv = _baseline()
    zero = [0.0, 0.0, 0.0]
    snap = _snapshot(job, "worker2", 0, zero, zero, gen=None)
    r = v.classify_replica("worker2", snap, job, rw, rv, 0)
    assert r["verdict"] == v.CONSISTENT


def test_consistent_lagging_replica_is_not_anomaly():
    # A replica behind the confirmed round is still a valid state: resume's
    # /prepare re-aligns it. It must not be flagged as an anomaly.
    job, rw, rv = _baseline()
    snap = _snapshot(job, "worker1", 3, rw[3], rv[3])
    r = v.classify_replica("worker1", snap, job, rw, rv, 6)
    assert r["verdict"] == v.CONSISTENT
    assert "lagging_but_valid" in r["codes"]


def test_unconfirmed_one_round_ahead_matches_reference():
    job, rw, rv = _baseline()
    # Commit of round 6 landed durably but the coordinator only confirmed 5.
    snap = _snapshot(job, "worker2", 6, rw[6], rv[6])
    r = v.classify_replica("worker2", snap, job, rw, rv, 5)
    assert r["verdict"] == v.UNCONFIRMED
    assert r["checked_round"] == 6
    assert "ahead_one_unconfirmed" in r["codes"]


def test_unconfirmed_cannot_exist_past_final_round():
    # At the final confirmed round there is no legal "next" round, so a state
    # one ahead is out of range -> anomaly, never silently "unconfirmed".
    job, rw, rv = _baseline(rounds=10)
    snap = _snapshot(job, "worker1", 11, rw[10], rv[10])
    r = v.classify_replica("worker1", snap, job, rw, rv, 10)
    assert r["verdict"] == v.ANOMALY


def test_anomaly_round_jump_more_than_one():
    job, rw, rv = _baseline()
    snap = _snapshot(job, "worker1", 9, rw[9], rv[9])
    r = v.classify_replica("worker1", snap, job, rw, rv, 5)
    assert r["verdict"] == v.ANOMALY
    assert "round_ahead_too_far" in r["codes"]


def test_anomaly_trajectory_mismatch_at_claimed_round():
    job, rw, rv = _baseline()
    bad_w = [x + 0.25 for x in rw[5]]          # corrupted weights
    snap = _snapshot(job, "worker1", 5, bad_w, rv[5])
    r = v.classify_replica("worker1", snap, job, rw, rv, 5)
    assert r["verdict"] == v.ANOMALY
    assert "trajectory_mismatch" in r["codes"]
    # The reason names the round actually checked.
    assert "第 5 轮" in r["reasons"][0]


def test_anomaly_shard_rows_differ_from_accepted_shard():
    job, rw, rv = _baseline()
    tampered = copy.deepcopy([{"x": job["x"][i], "y": job["y"][i]}
                              for i in job["shards"]["worker1"]])
    tampered[0]["y"] = 1.0 - tampered[0]["y"]
    snap = _snapshot(job, "worker1", 5, rw[5], rv[5],
                     shard_override=tampered)
    r = v.classify_replica("worker1", snap, job, rw, rv, 5)
    assert r["verdict"] == v.ANOMALY
    assert "shard_mismatch" in r["codes"]


def test_anomaly_non_finite_buffers():
    job, rw, rv = _baseline()
    snap = _snapshot(job, "worker1", 5, [float("nan"), 0.0, 0.0], rv[5])
    r = v.classify_replica("worker1", snap, job, rw, rv, 5)
    assert r["verdict"] == v.ANOMALY
    assert "bad_buffers" in r["codes"]


def test_unknown_when_worker_unreachable():
    job, rw, rv = _baseline()
    r = v.classify_replica("worker1",
                           {"alive": False, "error": "ConnectError"},
                           job, rw, rv, 5)
    assert r["verdict"] == v.UNKNOWN
    assert "unreachable" in r["codes"]
    assert r["checked_round"] is None


def test_unknown_when_state_file_missing():
    job, rw, rv = _baseline()
    snap = _snapshot(job, "worker1", 5, rw[5], rv[5])
    snap["state"] = None
    snap["state_error"] = "file not found"
    r = v.classify_replica("worker1", snap, job, rw, rv, 5)
    assert r["verdict"] == v.UNKNOWN
    assert "state_unavailable" in r["codes"]


def test_unknown_foreign_task_is_not_stitched_into_anomaly():
    # The key mixing rule: state from a DIFFERENT task must never be compared
    # against this task's baseline to manufacture an anomaly.
    job, rw, rv = _baseline()
    snap = _snapshot(job, "worker1", 5, rw[5], rv[5],
                     state_task="task-OTHER", shard_task="task-OTHER")
    r = v.classify_replica("worker1", snap, job, rw, rv, 5)
    assert r["verdict"] == v.UNKNOWN
    assert "task_mismatch" in r["codes"]


def test_unknown_mixed_state_and_shard_tasks():
    job, rw, rv = _baseline()
    snap = _snapshot(job, "worker1", 5, rw[5], rv[5],
                     state_task="task-abc", shard_task="task-OTHER")
    r = v.classify_replica("worker1", snap, job, rw, rv, 5)
    assert r["verdict"] == v.UNKNOWN
    assert "task_mismatch" in r["codes"]


def test_unknown_non_integer_round():
    job, rw, rv = _baseline()
    snap = _snapshot(job, "worker1", 5, rw[5], rv[5])
    snap["state"]["round"] = "5"
    r = v.classify_replica("worker1", snap, job, rw, rv, 5)
    assert r["verdict"] == v.UNKNOWN
    assert "bad_round" in r["codes"]


def test_summary_counts():
    job, rw, rv = _baseline()
    s1 = _snapshot(job, "worker1", 5, rw[5], rv[5])
    s2 = _snapshot(job, "worker2", 6, rw[6], rv[6])
    r1 = v.classify_replica("worker1", s1, job, rw, rv, 5)
    r2 = v.classify_replica("worker2", s2, job, rw, rv, 5)
    counts = v.summarize([r1, r2])
    assert counts == {"consistent": 1, "unconfirmed": 1,
                      "anomaly": 0, "unknown": 0}


@pytest.mark.parametrize("rnd,expected", [
    (-1, v.ANOMALY), (11, v.ANOMALY)])
def test_round_out_of_range(rnd, expected):
    job, rw, rv = _baseline(rounds=10)
    snap = _snapshot(job, "worker1", max(rnd, 0), rw[0], rv[0])
    snap["state"]["round"] = rnd
    r = v.classify_replica("worker1", snap, job, rw, rv, 5)
    assert r["verdict"] == expected
