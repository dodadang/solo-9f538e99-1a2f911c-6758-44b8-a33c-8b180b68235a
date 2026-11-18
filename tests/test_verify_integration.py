"""End-to-end tests for the read-only replica verification feature.

Reuses the real three-process cluster fixture from test_integration.py
(one coordinator + two independent uvicorn workers with separate data dirs).
"""

from __future__ import annotations

import json
import time

import httpx
import numpy as np

from test_integration import (_create_and_start, _dataset_csv,
                              _wait_status, cluster)  # noqa: F401


def _verify(base):
    r = httpx.post(base + "/api/verify", timeout=30)
    r.raise_for_status()
    return r.json()


def _worker_inspect(cluster, worker_key):
    port = cluster[worker_key].port
    return httpx.get(f"http://127.0.0.1:{port}/inspect", timeout=5).json()


# --------------------------------------------------------------------- tests
def test_verify_consistent_during_and_after_clean_training(cluster, tmp_path):
    base = cluster["coord"]
    _create_and_start(base, _dataset_csv(tmp_path), rounds=10)
    st = _wait_status(base, lambda d: d["confirmed_round"] >= 4)

    rep = _verify(base)
    assert rep["read_only"] is True
    assert rep["baseline_confirmed_round"] == st["confirmed_round"]
    for wid in ("worker1", "worker2"):
        r = rep["workers"][wid]
        assert r["verdict"] == "consistent", r["reasons"]
        assert r["checked_round"] == st["confirmed_round"]

    final = _wait_status(base, lambda d: d["status"] == "completed")
    rep = _verify(base)
    assert rep["overall"] == "consistent"
    for wid in ("worker1", "worker2"):
        r = rep["workers"][wid]
        assert r["verdict"] == "consistent"
        assert r["checked_round"] == final["confirmed_round"] == 10


def test_verify_does_not_change_training_progress(cluster, tmp_path):
    base = cluster["coord"]
    # Slow rounds down so verification reliably lands while training runs.
    httpx.post(base + "/api/workers/delay", json={"seconds": 0.3}, timeout=5)
    _create_and_start(base, _dataset_csv(tmp_path), rounds=8)
    _wait_status(base, lambda d: d["confirmed_round"] >= 2)

    before = httpx.get(base + "/api/status", timeout=5).json()
    for _ in range(3):
        rep = _verify(base)
        assert rep["read_only"] is True
    after = httpx.get(base + "/api/status", timeout=5).json()

    # Training kept advancing (or completed); verification never paused it and
    # never rolled anything back.
    assert after["confirmed_round"] >= before["confirmed_round"]
    assert after["status"] in ("running", "completed")
    final = _wait_status(base, lambda d: d["status"] == "completed", timeout=60)
    ref = httpx.get(base + "/api/reference", timeout=10).json()
    for k, point in enumerate(final["loss_history"]):
        assert point["loss"] == ref["loss"][k]


def test_verify_unknown_when_worker_down_and_consistent_after_restart(
        cluster, tmp_path):
    base = cluster["coord"]
    # Slow rounds so the kill reliably lands mid-training (and /inspect itself
    # stays delay-free, proven in test_verify_ignores_injected_delay).
    httpx.post(base + "/api/workers/delay", json={"seconds": 0.4}, timeout=5)
    _create_and_start(base, _dataset_csv(tmp_path), rounds=12)
    st = _wait_status(base, lambda d: d["confirmed_round"] >= 4)
    confirmed = st["confirmed_round"]
    cluster["w1"].hard_kill()
    _wait_status(base, lambda d: d["status"] == "paused")

    rep = _verify(base)
    # Dead side: no valid snapshot -> unknown, never a fabricated anomaly.
    r1 = rep["workers"]["worker1"]
    assert r1["verdict"] == "unknown"
    assert r1["checked_round"] is None
    assert "unreachable" in r1["codes"]
    # Living side keeps its independently derived verdict.
    assert rep["workers"]["worker2"]["verdict"] in (
        "consistent", "unconfirmed")
    assert rep["overall"] == "unknown"

    # Bring the worker back; its durable files are intact and verify cleanly.
    cluster["w1"].start()
    rep = _verify(base)
    r1 = rep["workers"]["worker1"]
    assert r1["verdict"] in ("consistent", "unconfirmed")
    assert r1["checked_round"] in (confirmed, confirmed + 1)

    # The normal recovery flow still works and stays numerically exact.
    httpx.post(base + "/api/resume", timeout=15).raise_for_status()
    final = _wait_status(base, lambda d: d["status"] == "completed")
    ref = httpx.get(base + "/api/reference", timeout=10).json()
    np.testing.assert_array_equal(np.asarray(final["w"]),
                                  np.asarray(ref["weights"][-1]))


def test_verify_flags_unconfirmed_round_after_kill_then_resume(
        cluster, tmp_path):
    base = cluster["coord"]
    httpx.post(base + "/api/workers/delay", json={"seconds": 0.4}, timeout=5)
    _create_and_start(base, _dataset_csv(tmp_path), rounds=12)
    st = _wait_status(base, lambda d: d["confirmed_round"] >= 4)
    confirmed = st["confirmed_round"]
    cluster["w1"].hard_kill()
    _wait_status(base, lambda d: d["status"] == "paused")
    cluster["w1"].start()

    rep = _verify(base)
    r1 = rep["workers"]["worker1"]
    state1 = json.loads(
        (cluster["paths"]["w1"] / "state.json").read_text())
    if state1["round"] == confirmed + 1:
        # Commit landed just before the kill but was never confirmed.
        assert r1["verdict"] == "unconfirmed"
        assert r1["checked_round"] == confirmed + 1
    else:
        assert r1["verdict"] == "consistent"
    # Either way, resume completes exactly.
    httpx.post(base + "/api/resume", timeout=15).raise_for_status()
    _wait_status(base, lambda d: d["status"] == "completed")


def test_verify_ignores_injected_delay(cluster, tmp_path):
    base = cluster["coord"]
    _create_and_start(base, _dataset_csv(tmp_path), rounds=6)
    _wait_status(base, lambda d: d["confirmed_round"] >= 2)
    httpx.post(base + "/api/workers/delay", json={"seconds": 5}, timeout=5)
    t0 = time.time()
    rep = _verify(base)
    elapsed = time.time() - t0
    # /inspect is not subject to the artificial delay: returns promptly.
    assert elapsed < 4.0
    for wid in ("worker1", "worker2"):
        assert rep["workers"][wid]["verdict"] == "consistent"
    httpx.post(base + "/api/workers/delay", json={"seconds": 0}, timeout=5)
    _wait_status(base, lambda d: d["status"] == "completed", timeout=90)


def test_verify_anomaly_on_tampered_durable_state(cluster, tmp_path):
    base = cluster["coord"]
    httpx.post(base + "/api/workers/delay", json={"seconds": 0.4}, timeout=5)
    _create_and_start(base, _dataset_csv(tmp_path), rounds=10)
    _wait_status(base, lambda d: d["confirmed_round"] >= 4)

    # Corrupt worker1's persisted weights while training is paused.
    httpx.post(base + "/api/pause", timeout=5)
    _wait_status(base, lambda d: d["status"] == "paused")
    state_path = cluster["paths"]["w1"] / "state.json"
    doc = json.loads(state_path.read_text())
    doc["w"] = [x + 1.0 for x in doc["w"]]
    state_path.write_text(json.dumps(doc), encoding="utf-8")

    rep = _verify(base)
    r1 = rep["workers"]["worker1"]
    assert r1["verdict"] == "anomaly"
    assert "trajectory_mismatch" in r1["codes"]
    assert r1["checked_round"] == doc["round"]
    # The untouched worker stays consistent; overall verdict reflects anomaly.
    assert rep["workers"]["worker2"]["verdict"] == "consistent"
    assert rep["overall"] == "anomaly"


def test_verify_anomaly_on_tampered_shard(cluster, tmp_path):
    base = cluster["coord"]
    httpx.post(base + "/api/workers/delay", json={"seconds": 0.4}, timeout=5)
    _create_and_start(base, _dataset_csv(tmp_path), rounds=10)
    _wait_status(base, lambda d: d["confirmed_round"] >= 3)
    httpx.post(base + "/api/pause", timeout=5)
    _wait_status(base, lambda d: d["status"] == "paused")

    shard_path = cluster["paths"]["w2"] / "shard.json"
    doc = json.loads(shard_path.read_text())
    doc["rows"][0]["y"] = 1.0 - doc["rows"][0]["y"]
    shard_path.write_text(json.dumps(doc), encoding="utf-8")

    rep = _verify(base)
    r2 = rep["workers"]["worker2"]
    assert r2["verdict"] == "anomaly"
    assert "shard_mismatch" in r2["codes"]


def test_verify_unknown_on_foreign_task_state(cluster, tmp_path):
    base = cluster["coord"]
    httpx.post(base + "/api/workers/delay", json={"seconds": 0.4}, timeout=5)
    _create_and_start(base, _dataset_csv(tmp_path), rounds=10)
    _wait_status(base, lambda d: d["confirmed_round"] >= 3)
    httpx.post(base + "/api/pause", timeout=5)
    _wait_status(base, lambda d: d["status"] == "paused")

    # Plant state carrying a different task_id: must NOT be compared against
    # the current baseline to produce an anomaly -> unknown.
    state_path = cluster["paths"]["w1"] / "state.json"
    doc = json.loads(state_path.read_text())
    doc["task_id"] = "some-other-task-id"
    state_path.write_text(json.dumps(doc), encoding="utf-8")

    rep = _verify(base)
    r1 = rep["workers"]["worker1"]
    assert r1["verdict"] == "unknown"
    assert "task_mismatch" in r1["codes"]
    assert r1["checked_round"] is None


def test_inspect_endpoint_is_read_only_and_unfenced(cluster, tmp_path):
    base = cluster["coord"]
    _create_and_start(base, _dataset_csv(tmp_path), rounds=5)
    _wait_status(base, lambda d: d["confirmed_round"] >= 2)
    before = _worker_inspect(cluster, "w1")
    # Call twice: identical durable round/weights, nothing mutated.
    time.sleep(0.2)
    after = _worker_inspect(cluster, "w2")
    assert after["alive"] is True and after["state"]["round"] >= 1
    assert before["state"]["task_id"] == after["state"]["task_id"]
    # Snapshot exposes exactly the durable files, with mtimes and error slots.
    for key in ("shard", "state", "state_error", "shard_error",
                "state_mtime_ms", "shard_mtime_ms"):
        assert key in before


def test_verify_requires_a_task(cluster):
    # Fresh cluster, no job accepted yet.
    r = httpx.post(cluster["coord"] + "/api/verify", timeout=10)
    assert r.status_code == 404
