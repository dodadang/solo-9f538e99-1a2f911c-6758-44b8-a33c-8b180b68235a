"""Replica verification: pure classification logic (no disk/network I/O).

A duty engineer runs this *after a fault* to decide whether the two workers'
persistent replicas can still be used to continue training.

Baseline (fixed once per verification call by the coordinator, from durable
files captured at job-acceptance / confirmation time):

* ``job``             - the accepted training task, including the original
                        per-worker shard assignment and row contents;
* ``confirmed_round`` - the last durably confirmed round;
* ``ref_w``/``ref_v`` - the single-process reference trajectory, so every
                        persisted round can be checked against *that round's*
                        real training result.

Verdicts (per worker)
---------------------
``consistent``   - the on-disk shard is the original one and the persisted
                   round's w/v match the reference trajectory for that round
                   (a replica lagging behind the confirmed round is still
                   ``consistent``: the state it holds is itself valid, and the
                   normal resume flow re-aligns it via ``/prepare``);
``unconfirmed``  - the replica is exactly one round ahead of the confirmed
                   round and that round's w/v match the reference: this is the
                   expected "commit landed, confirmation did not" state;
``anomaly``      - a readable snapshot whose contents contradict the baseline
                   (wrong shard rows, round jumping ahead by more than one,
                   corrupted/non-finite buffers, w/v that do not match the
                   reference result of the claimed round);
``unknown``      - no *valid* snapshot could be obtained (worker unreachable,
                   files missing/unreadable/structurally incomplete, or the
                   snapshot belongs to a different task / mixes task ids).

The critical mixing rule lives here: a snapshot belonging to another task or
generation is NEVER stitched together with the current baseline to fabricate an
"anomaly" - different task/generation/round state cannot be compared, so the
verdict is ``unknown`` with an explicit reason. Each worker is classified
independently against its own snapshot and the single captured baseline, so
in-flight confirmations or restarts during verification cannot produce
cross-round conclusions.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

CONSISTENT = "consistent"
UNCONFIRMED = "unconfirmed"
ANOMALY = "anomaly"
UNKNOWN = "unknown"

VERDICTS = (CONSISTENT, UNCONFIRMED, ANOMALY, UNKNOWN)


# --------------------------------------------------------------------- helpers
def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _finite_vec(v: Any) -> bool:
    return (isinstance(v, list) and len(v) == 3
            and all(_is_num(x) and math.isfinite(float(x)) for x in v))


def _expected_shard_rows(job: Dict[str, Any],
                         worker_id: str) -> List[Dict[str, Any]]:
    """Original rows assigned to this worker when the task was accepted."""
    indices = job["shards"][worker_id]
    return [{"x": [float(job["x"][i][0]), float(job["x"][i][1])],
             "y": float(job["y"][i])} for i in indices]


def _shard_matches(rows: Any, expected: Sequence[Dict[str, Any]]):
    if not isinstance(rows, list) or len(rows) != len(expected):
        return False
    for got, want in zip(rows, expected):
        if not isinstance(got, dict):
            return False
        gx, gy = got.get("x"), got.get("y")
        if not (isinstance(gx, list) and len(gx) == 2
                and all(_is_num(a) for a in gx)) or not _is_num(gy):
            return False
        if (float(gx[0]) != want["x"][0] or float(gx[1]) != want["x"][1]
                or float(gy) != want["y"]):
            return False
    return True


def _result(worker_id: str, verdict: str, checked_round: Optional[int],
            expected_round: int, codes: List[str],
            reasons: List[str], **details: Any) -> Dict[str, Any]:
    return {
        "worker_id": worker_id,
        "verdict": verdict,
        "checked_round": checked_round,
        "confirmed_round": expected_round,
        "codes": codes,
        "reasons": reasons,
        "details": details,
    }


# --------------------------------------------------------------- main entrypoint
def classify_replica(worker_id: str, inspect: Optional[Dict[str, Any]],
                     job: Dict[str, Any],
                     ref_w: Sequence[Sequence[float]],
                     ref_v: Sequence[Sequence[float]],
                     confirmed_round: int) -> Dict[str, Any]:
    """Classify one worker's durable replica against the captured baseline.

    ``inspect`` is the payload returned by the worker's read-only
    ``GET /inspect`` endpoint (already parsed JSON plus error markers), or
    ``None`` when the worker could not be reached at all.
    """
    total_rounds = int(job["rounds"])
    task_id = job["task_id"]
    reasons: List[str] = []
    codes: List[str] = []

    # 0) Worker unreachable -> no snapshot can be obtained.
    if not inspect or inspect.get("alive") is False:
        err = (inspect or {}).get("error")
        reasons.append("worker 不可达，无法取得有效快照"
                       + (f"（{err}）" if err else ""))
        return _result(worker_id, UNKNOWN, None, confirmed_round,
                       codes + ["unreachable"], reasons)

    state = inspect.get("state")
    shard = inspect.get("shard")

    # 1) Durable files must be present and readable as JSON; a half-written
    #    file cannot happen thanks to atomic writes, but a missing/corrupt one
    #    after external damage means there is no valid snapshot to judge.
    for name, obj, err_key in (("state.json", state, "state_error"),
                               ("shard.json", shard, "shard_error")):
        err = inspect.get(err_key)
        if obj is None:
            reasons.append(f"{name} 缺失或无法读取"
                           + (f"：{err}" if err else "")
                           + "，无法取得有效快照，暂无法判断")
            return _result(worker_id, UNKNOWN, None, confirmed_round,
                           codes + [f"{name.split('.')[0]}_unavailable"],
                           reasons)
        if not isinstance(obj, dict):
            reasons.append(f"{name} 结构不是 JSON 对象，暂无法判断")
            return _result(worker_id, UNKNOWN, None, confirmed_round,
                           codes + ["bad_snapshot_structure"], reasons)

    # 2) Task identity fence: state from another task (or state/shard from
    #    different tasks) must never be compared against this task's baseline.
    state_task = state.get("task_id")
    shard_task = shard.get("task_id")
    if state_task != task_id or shard_task != task_id:
        reasons.append(
            "落盘副本的 task_id 与受理任务不一致"
            f"（受理任务 {str(task_id)[:8]}，state={str(state_task)[:8]}，"
            f"shard={str(shard_task)[:8]}）；属于不同任务的状态不得拼成异常"
            "结论，暂无法判断")
        return _result(worker_id, UNKNOWN, None, confirmed_round,
                       codes + ["task_mismatch"], reasons,
                       state_task_id=state_task, shard_task_id=shard_task)

    # 3) The persisted shard must be exactly the original accepted shard,
    #    row by row, in assignment order.
    expected_rows = _expected_shard_rows(job, worker_id)
    if not _shard_matches(shard.get("rows"), expected_rows):
        got_n = len(shard["rows"]) if isinstance(shard.get("rows"), list) else None
        reasons.append(
            f"落盘分片与受理时下发给 {worker_id} 的原始分片不一致"
            f"（期望 {len(expected_rows)} 行，实际 {got_n} 行/内容不符）")
        return _result(worker_id, ANOMALY, None, confirmed_round,
                       codes + ["shard_mismatch"], reasons,
                       expected_shard_rows=len(expected_rows),
                       persisted_shard_rows=got_n)
    shard_owner = shard.get("worker_id")
    if shard_owner is not None and shard_owner != worker_id:
        reasons.append(f"shard.json 标记归属 {shard_owner}，与当前进程 "
                       f"{worker_id} 不符")
        return _result(worker_id, ANOMALY, None, confirmed_round,
                       codes + ["shard_owner_mismatch"], reasons)

    # 4) Round sanity. A non-integer round is unjudgeable; an out-of-range or
    #    over-jumping round is a readable contradiction -> anomaly.
    rnd = state.get("round")
    if isinstance(rnd, bool) or not isinstance(rnd, int):
        reasons.append(f"state.json 的 round 不是整数（{rnd!r}），暂无法判断")
        return _result(worker_id, UNKNOWN, None, confirmed_round,
                       codes + ["bad_round"], reasons)
    if rnd < 0 or rnd > total_rounds:
        reasons.append(f"持久化轮次 {rnd} 超出合法范围 [0, {total_rounds}]")
        return _result(worker_id, ANOMALY, rnd, confirmed_round,
                       codes + ["round_out_of_range"], reasons)
    if rnd > confirmed_round + 1:
        reasons.append(
            f"持久化轮次 {rnd} 领先已确认轮 {confirmed_round} 超过 1 轮；"
            "协议下最多只可能存在一个未确认轮，状态异常")
        return _result(worker_id, ANOMALY, rnd, confirmed_round,
                       codes + ["round_ahead_too_far"], reasons)

    # 5) Buffers must be finite float64-shaped triples.
    w, v = state.get("w"), state.get("v")
    if not _finite_vec(w) or not _finite_vec(v):
        reasons.append("持久化的参数 w 或动量 v 结构损坏/含非有限值，无法与"
                       "训练结果核对")
        return _result(worker_id, ANOMALY, rnd, confirmed_round,
                       codes + ["bad_buffers"], reasons)

    # 6) Compare against the reference result OF THE CLAIMED ROUND. Every
    #    committed round is bit-identical to single-process training, so an
    #    exact comparison is legitimate (no tolerance that could hide drift).
    w_arr = np.asarray(w, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    w_ref = np.asarray(ref_w[rnd], dtype=np.float64)
    v_ref = np.asarray(ref_v[rnd], dtype=np.float64)
    w_ok = np.array_equal(w_arr, w_ref)
    v_ok = np.array_equal(v_arr, v_ref)
    if not (w_ok and v_ok):
        which = "/".join(
            n for n, ok in (("w", w_ok), ("v", v_ok)) if not ok)
        reasons.append(
            f"第 {rnd} 轮持久化{('参数/动量' if not w_ok and not v_ok else which)}"
            f"与该轮应有的训练结果不符（已与单进程参考轨迹第 {rnd} 轮逐位核对）")
        return _result(worker_id, ANOMALY, rnd, confirmed_round,
                       codes + ["trajectory_mismatch"], reasons,
                       persisted_w=[float(x) for x in w_arr],
                       reference_w=[float(x) for x in w_ref],
                       persisted_v=[float(x) for x in v_arr],
                       reference_v=[float(x) for x in v_ref])

    # 7) Snapshot is valid for its round. Distinguish the three legal
    #    positions relative to the confirmed baseline.
    common_detail = {
        "persisted_gen": state.get("gen"),
        "state_mtime_ms": inspect.get("state_mtime_ms"),
        "shard_mtime_ms": inspect.get("shard_mtime_ms"),
        "shard_rows": len(expected_rows),
        "persisted_w": [float(x) for x in w_arr],
        "persisted_v": [float(x) for x in v_arr],
    }
    if rnd == confirmed_round + 1 and confirmed_round < total_rounds:
        reasons.append(
            f"副本领先一个未确认轮：已持久化到第 {rnd} 轮，而协调者最后确认轮"
            f"为第 {confirmed_round} 轮；该轮 w/v 与参考轨迹第 {rnd} 轮逐位一致。"
            "恢复时 /prepare 会回滚到第 "
            f"{confirmed_round} 轮后重做，未确认更新不会被重复应用")
        return _result(worker_id, UNCONFIRMED, rnd, confirmed_round,
                       codes + ["ahead_one_unconfirmed"], reasons,
                       **common_detail)
    if rnd < confirmed_round:
        reasons.append(
            f"副本滞后于已确认轮：持久化在第 {rnd} 轮，确认轮为第 "
            f"{confirmed_round} 轮；但其第 {rnd} 轮 w/v 与参考轨迹逐位一致，"
            "状态本身有效，恢复时 /prepare 会将其对齐到确认轮")
        return _result(worker_id, CONSISTENT, rnd, confirmed_round,
                       codes + ["lagging_but_valid"], reasons, **common_detail)
    if rnd == 0:
        reasons.append("第 0 轮（w/v 零初始化）副本与受理基准逐位一致，"
                       "分片为原始分片")
    else:
        reasons.append(
            f"副本停在已确认轮第 {rnd} 轮：分片为原始分片，w/v 与该轮训练"
            "结果（参考轨迹）逐位一致")
    return _result(worker_id, CONSISTENT, rnd, confirmed_round,
                   codes + ["at_confirmed_round"], reasons, **common_detail)


def summarize(results: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    counts = {v: 0 for v in VERDICTS}
    for r in results:
        counts[r["verdict"]] += 1
    return counts
