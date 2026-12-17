"""python -m recognizer.ws_server --model models/vowel_pretrained_v1_portable.npz --device cuda

Thin WebSocket layer over recognizer.runtime.VowelRuntime. All numerically-sensitive logic
(resampling, normalization, the encoder, the decision rule, pitch) lives in runtime.py; this
module only does connection handling, control-message dispatch, and JSON framing.

## Dependency: `websockets` (>=17, this venv has 17.3)

Uses the `websockets` library's modern asyncio server API (`websockets.asyncio.server.serve`),
not the legacy `websockets.server`/`websockets.legacy` API from older major versions -- the two
have different handler signatures (a single `connection` object here vs. separate
reader/writer-like arguments in the legacy API) and different hooks for rejecting a connection
before the WebSocket upgrade (`process_request` returning a `Response` built via
`connection.respond(status, text)`, used below for the `--token` gate). This module does not
implement any RFC 6455 framing itself; `websockets` handles the HTTP Upgrade handshake, frame
parsing/masking, fragmentation reassembly, and ping/pong/close entirely internally -- the
`async for message in connection:` loop below yields one already-reassembled, already-unmasked
message per iteration (`str` for a TEXT frame, `bytes` for a BINARY frame).

## Wire protocol (binding contract for whoever writes the browser UI)

Connect to  ws://<host>:<port>/  (any path is accepted; only the query string is inspected).
If the server was started with --token, the connection is rejected (HTTP 403, no WS upgrade)
unless the URL query string includes `?key=<token>`. An unlisted/obscure URL is NOT access
control by itself -- the token is the only thing this module treats as one.

## Calibration is OPTIONAL (2026-10-26)

Recognition starts on the FIRST binary frame after connect -- there is no gate waiting for
calibration. runtime.VowelRuntime defaults its energy reference (ref_rms) to
runtime.DEFAULT_REF_RMS, the training-distribution median, so push() works out of the box at
the condition closest to training. This matters for the exhibition: a visitor walks up and
speaks with no one there to tell them to press a calibration button first, and recognition must
not depend on that happening.

Calibrating (calibrate_start/calibrate_end below) is still worth doing when possible -- it
REFINES the energy reference to this specific visitor's own recording instead of the population
median, and it is the ONLY way to get a pitch reference (ref_f0), which enables
semitones_from_ref for the pitch-color mapping (ref_f0 has no sensible population default --
pitch varies too much by speaker -- so semitones_from_ref stays null until calibrated). Every
hop message below carries "calibrated": <bool> so the client (and the artist's console, via the
heartbeat/disconnect lines) can tell which state a session is in.

Client -> server, two kinds of WebSocket frames:
  - BINARY frames: raw little-endian Float32 PCM, 48kHz, mono, any number of samples (does not
    need to be a multiple of one 10ms hop -- runtime.VowelRuntime.push() buffers arbitrary
    chunk sizes). While a "calibrate_start"/"calibrate_end" pair is open (see below), binary
    frames are buffered as calibration audio instead of being streamed through push(). All
    OTHER binary frames -- calibrated or not -- are pushed through push() and recognized
    immediately; there is no rejection gate.
  - TEXT frames: UTF-8 JSON control messages, one object per frame:
      {"type": "calibrate_start"}   -- begin buffering subsequent binary frames as calibration
                                        audio (one "normal pitch a" recording).
      {"type": "calibrate_end"}     -- stop buffering, run calibration on the buffered audio,
                                        and reply with a "calibrated" or "error" message (below).
                                        This REFINES ref_rms (from the default median to this
                                        visitor's own) and sets ref_f0 for the first time --
                                        it is never required before streaming audio.
      {"type": "reset"}             -- clear this session's ring buffer / smoothing state and
                                        restart the 800ms cold-start window (calibration is
                                        preserved). Replies with {"type": "reset_ok"}.

Server -> client, JSON TEXT frames, ONE MESSAGE PER HOP (not batched per received chunk):
chosen over batching because the UI renders at the hop cadence (10ms) and a client-side
AudioWorklet chunk boundary carries no meaning for rendering -- batching would just make the
client re-split an array for no latency benefit, and one-message-per-hop keeps the message
shape identical regardless of how the client chooses to chunk its audio.
      {"type": "calibrated", "ref_rms": <float>, "ref_f0": <float>}
      {"type": "error", "message": <str>}
      {"type": "reset_ok"}
      {"type": "hop",
       "hop_index": <int>, "warming_up": <bool>, "calibrated": <bool>,
       "vowel": <str> | null, "vowel_id": <str> | null,
       "stable_conf": <float> | null, "margin": <float> | null,
       "runner_up": <str> | null, "runner_up_id": <str> | null,
       "runner_up_conf": <float> | null, "gated": <bool> | null,
       "f0_hz": <float> | null, "f0": <float> | null, "semitones_from_ref": <float> | null,
       "rms": <float>}

  TWO VOWEL FIELDS, and the distinction matters:
    `vowel`    -- the KOREAN character the UI draws: 아 에 어 으 이 오 우. **null when the model
                  says `sil`** (silence / not a vowel right now). This is deliberate: `sil` means
                  "draw nothing", and the UI already treats null as "no vowel". Sending the
                  literal string would put a bubble labelled "sil" on screen -- which is exactly
                  what happened before this mapping existed.
    `vowel_id` -- the model's own romanized label (a/e/eo/eu/i/o/u/**sil**), never null outside
                  the warming_up window. Use this for logs, metrics, and anything that must
                  distinguish "silence" from "no decision yet". The paper and all internal
                  measurements use this vocabulary.
  `runner_up` / `runner_up_id` follow exactly the same convention.
  While warming_up is true, the vowel-decision fields (vowel/stable_conf/margin/runner_up/
  runner_up_conf/gated) are sent as null -- per the task's cold-start requirement, this server
  does not forward a vowel decision for the first 800ms after connect/calibrate/reset, since
  that window is still part synthetic silence (see runtime.py's module docstring). f0_hz/f0/
  rms are independent of the vowel ring buffer and are sent as soon as they are available
  (f0_hz/f0 remain null until the pitch tracker has its own first 50ms of real audio, same
  convention, regardless of calibrated state -- raw pitch estimation does not need a
  reference). semitones_from_ref is null whenever "calibrated" is false (no ref_f0 yet), and
  also during that same first 50ms. "calibrated" reflects this session's OWN calibrate_end
  having succeeded at least once; it does not revert to false on reset().

  `f0` is a compatibility alias for `f0_hz` (same value, always equal) -- kept for a browser UI
  that reads `f0` from every incoming message. `f0_hz` is the self-describing name and the one
  this doc otherwise uses; new client code should prefer it, `f0` exists only for that UI.

  NOTE FOR CLIENT AUTHORS: this socket carries control replies (`calibrated`/`error`/`reset_ok`)
  and hop frames on the same connection. A client that treats every incoming JSON message as a
  vowel-decision frame will misread a control reply as one (e.g. a `reset_ok` message has no
  `vowel` key, which a naive reader may treat as "no vowel detected" for that instant). Always
  check `"type" == "hop"` and ignore/skip any message whose `type` is not `"hop"`.

## Concurrency model -- ONE VowelRuntime per connection, ONE shared GPU encoder

Each connection gets its own VowelRuntime SESSION (calibration, ring buffer, pitch tracker --
see runtime.VowelRuntime.from_shared_backend), but all sessions share the ONE encoder
forward_fn (and, under --optimize cudagraph, its captured graph's static buffers) that was
built once at process startup. This is only safe because every hop's forward call below is a
plain synchronous (non-awaited) call inside the asyncio connection handler -- asyncio's
single-threaded cooperative scheduling means no two sessions' forward calls are ever
in flight at the same instant, even though they share the same callable and GPU memory.
Do NOT move the push() call into a thread/executor; that would break this.

The GPU itself (the physical compute, not just the Python object) is the shared, bounded
resource: this module's own measurement (see runtime.py's smoke test) put one hop's resample+
normalize+forward+MLP cost at p95 ~2.8ms on an RTX 5080 -- roughly 28% of the 10ms hop budget.
With N concurrent clients all needing that each hop, the server falls behind real time once
N * 2.8ms approaches 10ms -- so bound concurrency to about 3 clients per GPU, consistent with
(slightly more conservative than) the ~23%-per-client/~3-4-clients figure in this project's
CLAUDE.md, which was measured with a cheaper per-chunk resample this module does not use (see
runtime.py's module docstring for why the whole-window resample was chosen over that).
"""
from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import time
import urllib.parse
from collections import Counter

import numpy as np
import websockets
from websockets.asyncio.server import ServerConnection, serve

from . import config, dataset
from .runtime import VowelRuntime


# -- hop result -> wire message ------------------------------------------------------------------


# 모델의 클래스 라벨은 로마자(a/e/eo/eu/i/o/u/sil)지만 UI 는 한글로 동작한다
# (voice-ui 의 SoriJit.jsx: VOWELS = [['아',...],['에',...], ...]). 전선에서 변환해 보낸다.
# sil 은 "지금 모음이 아니다" 라는 뜻이므로 문자열이 아니라 null 로 보내야 한다 —
# 문자열로 보내면 UI 가 받은 걸 그대로 그려서 'sil' 이라고 적힌 방울이 뜬다(실제로 그랬음).
_VOWEL_KO = {"a": "아", "e": "에", "eo": "어", "eu": "으", "i": "이", "o": "오", "u": "우",
             config.SILENCE_LABEL: None}

# 라벨이 바뀌면 전부 None 으로 조용히 나가는 대신 임포트 시점에 터지게 한다.
_EXPECTED_LABELS = set(dataset.vowel_set_labels("v7"))
if set(_VOWEL_KO) != _EXPECTED_LABELS:
    raise RuntimeError(
        f"_VOWEL_KO 의 키가 모델 클래스와 다르다: {sorted(_VOWEL_KO)} vs {sorted(_EXPECTED_LABELS)}"
    )


def _hop_message(res: dict) -> dict:
    msg = {
        "type": "hop",
        "hop_index": res["hop_index"],
        "warming_up": res["warming_up"],
        "calibrated": res["calibrated"],
        "f0_hz": res["f0_hz"],
        "f0": res["f0_hz"],  # alias for the existing browser UI (SoriJit.jsx reads `f0`)
        "semitones_from_ref": res["semitones_from_ref"],
        "rms": res["rms"],
    }
    if res["warming_up"]:
        # do not forward a vowel decision during the 800ms cold-start window (see module docstring)
        msg.update(vowel=None, vowel_id=None, stable_conf=None, margin=None,
                   runner_up=None, runner_up_id=None, runner_up_conf=None, gated=None)
    else:
        msg.update(vowel=_VOWEL_KO[res["vowel"]], vowel_id=res["vowel"],
                   stable_conf=res["stable_conf"], margin=res["margin"],
                   runner_up=_VOWEL_KO[res["runner_up"]], runner_up_id=res["runner_up"],
                   runner_up_conf=res["runner_up_conf"], gated=res["gated"])
    return msg


async def _send_json(connection: ServerConnection, obj: dict) -> None:
    await connection.send(json.dumps(obj, ensure_ascii=False))


# -- heartbeat: periodic per-connection console status line ---------------------------------------
#
# The artist sits at this console for the whole exhibition and cannot leave; during normal
# operation the server otherwise prints nothing between connect and disconnect, so a visitor
# speaking for ten minutes looks identical on the console whether the pipeline is healthy or
# silently stuck. Everything below is console-only output -- it never touches the wire protocol,
# the hop dict, hop timing, the cold-start rule, or any session/runtime state.

_HEARTBEAT_POLL_SECS = 1.0
# Background-task polling granularity for quiet/resume detection. Deliberately independent of
# --heartbeat-secs: a 10s quiet threshold should still be noticed promptly even if the heartbeat
# line itself is printed every 30s, and --heartbeat-secs 0 (disabling the heartbeat line) is
# implemented by not starting this task at all, so it disables quiet detection too -- consistent
# with "0 disables" rather than a partial disable.

_HEARTBEAT_MIN_HOPS_PER_SEC = 80.0
# WARN if throughput falls below this. Expected ~100/s at the mandatory 10ms hop (see runtime.py's
# HOP_MS); a sustained lower number means the server is falling behind real time -- this is the
# single most important health signal per the task, since every other symptom is cosmetic until
# this one fails. Chosen as 80% of the 100/s target: enough slack for ordinary jitter (a GC pause,
# another process briefly touching the GPU) without missing a real, sustained slowdown.

_HEARTBEAT_DOMINANT_VOWEL_FRAC = 0.90
# WARN if one non-silence vowel exceeds this share of an interval's non-warming hops. This repo
# has a documented, reproduced failure (CLAUDE.md's "cudagraph 정적 버퍼 오염" section) where
# cudagraph memory-pool corruption made every hop return the same constant vowel with NO exception
# raised anywhere -- push() kept returning well-formed dicts. A distribution collapsing to ~100%
# one vowel is that failure's exact signature, not a hypothetical. "sil" is excluded by name
# (config.SILENCE_LABEL) because a dominant "sil" is normal silence (nobody speaking), not a stuck
# recognizer -- and since "dominant" means more count than every other vowel combined with the
# rest, a non-silence vowel can only cross 90% when "sil" is NOT dominant, so this one check also
# covers "intervals that are almost entirely sil" without a second threshold.

_HEARTBEAT_QUIET_SECS = 10.0
# No audio bytes received for longer than this -> print a "went quiet" line, and again when audio
# resumes. Without this, a dead upstream (browser tab closed, network dropped) looks identical on
# the console to a visitor who simply isn't speaking.


def _new_heartbeat_stats() -> dict:
    now = time.monotonic()
    return {
        "last_audio_t": now,
        "quiet": False,
        "last_hb_t": now,
        "hops": 0,  # all hops (incl. warming_up) since the last heartbeat tick -- throughput
        "non_warming": 0,  # hops with a real vowel decision since the last tick -- gated/vowels denominator
        "gated": 0,
        "vowel_counts": Counter(),
        "hop_dt_ms": [],
        # 입력 레벨. 학습 녹음의 rms 중앙값은 모음별로 0.023~0.159 였다 — 현장 rms 가
        # 이보다 훨씬 작으면 모델에는 묵음으로 보인다. sil 이 지배적일 때 "마이크가 작은
        # 것"인지 "정말 조용한 것"인지 가르는 유일한 단서라 반드시 찍는다.
        "rms": [],
        "calibrated": False,  # mirrors the session's own sticky flag -- never reverts to False
        "fallback_active": False,  # sticky once True, mirrors the session's own sticky flag
        "fallback_announced": False,  # so the loud one-shot print below fires only once per connection
        # Separate from "hops" above: that counter is reset on the PER-CONNECTION heartbeat_secs
        # clock (which the artist can set to any value), but the process-wide overload check
        # below runs on its own fixed _HEARTBEAT_POLL_SECS clock and must not be coupled to it.
        "hops_since_overload_check": 0,
    }


def _record_hop(stats: dict, res: dict) -> None:
    """Cheap per-hop counter bookkeeping -- called once per hop dict (the same dicts sent over the
    wire, read-only here), no formatting or printing. All formatting happens once per heartbeat
    interval in _format_heartbeat_line, to keep this negligible on the hot path."""
    stats["hops"] += 1
    stats["hops_since_overload_check"] += 1
    stats["rms"].append(res["rms"])
    if not res["warming_up"]:
        stats["non_warming"] += 1
        stats["vowel_counts"][res["vowel"]] += 1
        if res["gated"]:
            stats["gated"] += 1
    if res["calibrated"]:
        stats["calibrated"] = True
    if res["graph_fallback_active"]:
        stats["fallback_active"] = True


def _format_heartbeat_line(client_id: int, addr, stats: dict, elapsed_s: float) -> str:
    hops = stats["hops"]
    throughput = hops / elapsed_s if elapsed_s > 0 else 0.0
    non_warming = stats["non_warming"]
    gated_pct = 100.0 * stats["gated"] / non_warming if non_warming else 0.0

    n_dt = len(stats["hop_dt_ms"])
    if stats["hop_dt_ms"]:
        arr = np.asarray(stats["hop_dt_ms"])
        mean_ms, p95_ms = f"{arr.mean():.2f}", f"{np.percentile(arr, 95):.2f}"
    else:
        mean_ms = p95_ms = "n/a"

    if stats["rms"]:
        r = np.asarray(stats["rms"])
        rms_s = f"rms(med={np.median(r):.4f},max={r.max():.4f})"
    else:
        rms_s = "rms(n/a)"

    top = stats["vowel_counts"].most_common(3)
    dist = " ".join(f"{v}={100.0 * c / non_warming:.0f}%" for v, c in top) if non_warming else "-"

    warn_reasons = []
    # throughput: only judged when hops were actually attempted this interval -- a connection
    # that simply hasn't calibrated yet (or is between utterances) sends 0 hops, which is not
    # "falling behind"; that case is covered separately by quiet detection, not this check.
    if hops > 0 and throughput < _HEARTBEAT_MIN_HOPS_PER_SEC:
        warn_reasons.append("throughput")
    if non_warming and top:
        top_vowel, top_n = top[0]
        if top_vowel != config.SILENCE_LABEL and (top_n / non_warming) >= _HEARTBEAT_DOMINANT_VOWEL_FRAC:
            warn_reasons.append(f"stuck:{top_vowel}")
    if stats["fallback_active"]:
        warn_reasons.append("GRAPH_FALLBACK")

    verdict = f"WARN[{','.join(warn_reasons)}]" if warn_reasons else "OK"
    calib = "yes" if stats["calibrated"] else "no"
    return (
        f"[ws_server] client {client_id} ({addr}) heartbeat: "
        f"calib={calib} hops={hops} ({throughput:.1f}/s) gated={gated_pct:.0f}% vowels[{dist}] "
        f"{rms_s} hop_ms(mean={mean_ms},p95={p95_ms},n={n_dt}) -- {verdict}"
    )


async def _heartbeat_loop(client_id: int, addr, stats: dict, heartbeat_secs: float) -> None:
    """One background task per connection: prints the heartbeat line on its own clock rather than
    only when the main receive loop happens to run, since a stuck-but-still-connected session
    might otherwise never trigger a print, and detects quiet at a tighter poll granularity than
    the heartbeat interval itself. Cancelled from _handle_connection's finally block on disconnect
    -- cancellation is expected and swallowed by the caller, not here."""
    poll = min(heartbeat_secs, _HEARTBEAT_POLL_SECS)
    while True:
        await asyncio.sleep(poll)
        now = time.monotonic()

        silent_for = now - stats["last_audio_t"]
        if silent_for > _HEARTBEAT_QUIET_SECS and not stats["quiet"]:
            stats["quiet"] = True
            print(
                f"[ws_server] client {client_id} ({addr}): QUIET -- no audio received for "
                f"{silent_for:.1f}s (dead upstream? tab closed? network dropped?)",
                flush=True,
            )

        if now - stats["last_hb_t"] >= heartbeat_secs:
            # Idle sessions (link opened, mic never started) sit at hops=0 and would otherwise
            # print this line forever, burying the lines that matter (the task's #1 priority).
            # QUIET/RESUMED above already cover "no audio arriving" -- nothing is lost by
            # skipping this line when zero hops were processed this interval. Counters below
            # still reset on schedule regardless, so a session that goes quiet then resumes
            # doesn't report a bogus throughput spanning the silent period.
            if stats["hops"] > 0:
                print(_format_heartbeat_line(client_id, addr, stats, now - stats["last_hb_t"]), flush=True)
            stats["hops"] = 0
            stats["non_warming"] = 0
            stats["gated"] = 0
            stats["vowel_counts"] = Counter()
            stats["hop_dt_ms"] = []
            stats["rms"] = []  # 인터벌마다 비우지 않으면 긴 세션에서 계속 쌓인다
            stats["last_hb_t"] = now


# -- overload warning: process-wide, across ALL connections ---------------------------------------
#
# The per-connection heartbeat above can only ever report that ONE session's throughput sagged --
# it has no way to say *why*. Measured cost: each active client's hop (resample+normalize+forward+
# MLP) is ~3.3ms against the 10ms hop budget, so 3 concurrent active clients already consume ~99%
# of that budget; a 4th pushes every session (not just the 4th) behind real time. This is exactly
# how a multi-person demo fails, so it gets a dedicated, loud, process-wide line instead of making
# the artist infer it from several quietly-sagging per-client throughput numbers.

_MAX_ACTIVE_CLIENTS = 3
# See measurement above: 3 * 3.3ms/hop =~ 99% of the 10ms hop budget. A 4th concurrent active
# client is expected to make everyone fall behind.

# Module-level registry of live connections' heartbeat stats, keyed by client_id. Populated in
# _handle_connection when a connection is accepted, popped in its `finally` block on disconnect --
# this is the ONLY way _overload_loop (one task for the whole process) can see every connection's
# stats without each connection's own heartbeat task reaching across to its siblings.
_active_clients: dict[int, dict] = {}


def _format_overload_warning(n_active: int) -> str | None:
    """Pure/testable: given how many sessions produced hops>0 in the current interval, return the
    warning line to print, or None when at/under the limit. Never refuses or drops connections --
    this is a console signal only, per the task ("warning only")."""
    if n_active <= _MAX_ACTIVE_CLIENTS:
        return None
    return (
        f"[ws_server] !!! 동시 활성 접속 {n_active}명 -- GPU 한계({_MAX_ACTIVE_CLIENTS}명) 초과. "
        f"전부 느려집니다 !!!"
    )


async def _overload_loop() -> None:
    """One task for the whole process (started once in _serve, not per-connection). Polls on the
    same cadence as the per-connection quiet/resume check (_HEARTBEAT_POLL_SECS) so an overload is
    noticed promptly; this is independent of --heartbeat-secs so a large/zero heartbeat interval
    on individual connections doesn't delay or disable this check."""
    while True:
        await asyncio.sleep(_HEARTBEAT_POLL_SECS)
        n_active = 0
        for stats in _active_clients.values():
            if stats["hops_since_overload_check"] > 0:
                n_active += 1
            stats["hops_since_overload_check"] = 0
        warning = _format_overload_warning(n_active)
        if warning is not None:
            print(warning, flush=True)


# -- connection handling --------------------------------------------------------------------------


async def _handle_connection(
    connection: ServerConnection,
    backend: VowelRuntime,
    args: argparse.Namespace,
    client_counter: "itertools.count",
) -> None:
    client_id = next(client_counter)
    addr = connection.remote_address

    print(f"[ws_server] client {client_id} ({addr}) connected")
    session = VowelRuntime.from_shared_backend(backend, stable_conf_threshold=args.stable_conf)

    calibrating = False
    calibration_chunks: list[np.ndarray] = []
    calib_result: dict | None = None
    n_hops = 0
    hop_times_ms: list[float] = []

    heartbeat_stats = _new_heartbeat_stats()
    heartbeat_task = (
        asyncio.create_task(_heartbeat_loop(client_id, addr, heartbeat_stats, args.heartbeat_secs))
        if args.heartbeat_secs > 0 else None
    )
    _active_clients[client_id] = heartbeat_stats  # for _overload_loop; popped below on disconnect

    try:
        async for message in connection:
            if isinstance(message, str):
                try:
                    msg = json.loads(message)
                except json.JSONDecodeError as e:
                    await _send_json(connection, {"type": "error", "message": f"bad JSON: {e}"})
                    continue
                mtype = msg.get("type")

                if mtype == "calibrate_start":
                    calibrating = True
                    calibration_chunks = []
                elif mtype == "calibrate_end":
                    calibrating = False
                    if not calibration_chunks:
                        await _send_json(connection, {"type": "error", "message": "no calibration audio received"})
                    else:
                        wav = np.concatenate(calibration_chunks)
                        calibration_chunks = []
                        try:
                            calib_result = session.calibrate(wav)
                            print(f"[ws_server] client {client_id} ({addr}): calibrated {calib_result}")
                            await _send_json(connection, {"type": "calibrated", **calib_result})
                        except Exception as e:  # noqa: BLE001 -- report to client, keep connection open
                            await _send_json(connection, {"type": "error", "message": str(e)})
                elif mtype == "reset":
                    session.reset()
                    await _send_json(connection, {"type": "reset_ok"})
                else:
                    await _send_json(connection, {"type": "error", "message": f"unknown control type {mtype!r}"})
                continue

            # bytes -> a BINARY frame: raw little-endian Float32 PCM
            chunk = np.frombuffer(message, dtype="<f4")

            # -- heartbeat liveness: any binary frame counts as "audio flowing", whether it's
            # calibration audio, pre-calibration audio about to be rejected, or normal push
            # audio -- this is deliberately before the calibrating/ref_rms branches below so a
            # connection that never calibrates still gets correct quiet/resume detection.
            now_mono = time.monotonic()
            if heartbeat_stats["quiet"]:
                heartbeat_stats["quiet"] = False
                print(
                    f"[ws_server] client {client_id} ({addr}): RESUMED -- audio flowing again "
                    f"after {now_mono - heartbeat_stats['last_audio_t']:.1f}s quiet",
                    flush=True,
                )
            heartbeat_stats["last_audio_t"] = now_mono

            if calibrating:
                calibration_chunks.append(chunk.astype(np.float64))
                continue
            # -- 2026-10-26: calibration is now OPTIONAL. session.ref_rms defaults to
            # runtime.DEFAULT_REF_RMS (the training-distribution median) so push() works from
            # the first binary frame, with no gate here -- an exhibition visitor who never
            # presses a calibration button still gets recognition. session.calibrated (in every
            # hop dict / heartbeat line / disconnect summary below) is how the artist's console
            # and the UI tell the two states apart.
            t0 = time.perf_counter()
            results = session.push(chunk)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if results:
                hop_times_ms.append(dt_ms / len(results))  # crude per-hop average for this call
                heartbeat_stats["hop_dt_ms"].append(dt_ms / len(results))
                n_hops += len(results)
            for res in results:
                _record_hop(heartbeat_stats, res)
                if res["graph_fallback_active"] and not heartbeat_stats["fallback_announced"]:
                    heartbeat_stats["fallback_announced"] = True
                    print(
                        f"[ws_server] client {client_id} ({addr}): "
                        f"!!!! GRAPH_FALLBACK_ACTIVE !!!! {res['graph_fallback_reason']}",
                        flush=True,
                    )
                await _send_json(connection, _hop_message(res))

    except websockets.ConnectionClosed:
        pass
    finally:
        _active_clients.pop(client_id, None)  # no leak: must happen even if the loop above raised
        if heartbeat_task is not None:
            heartbeat_task.cancel()
            try:
                await heartbeat_task
            except asyncio.CancelledError:
                pass
        if hop_times_ms:
            arr = np.asarray(hop_times_ms)
            mean_ms, p95_ms = float(arr.mean()), float(np.percentile(arr, 95))
        else:
            mean_ms = p95_ms = None
        print(
            f"[ws_server] client {client_id} ({addr}) disconnected: "
            f"calibrated={session.calibrated} calibration={calib_result} hops_processed={n_hops} "
            f"mean_hop_ms={mean_ms} p95_hop_ms={p95_ms}"
        )


# -- CLI / startup ---------------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="models/vowel_pretrained_v1_portable.npz")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)  # matches the UI's hardcoded RECOG_WS_URL
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--optimize", default="cudagraph", choices=["none", "cudagraph"])
    ap.add_argument("--token", default=None, help="if set, require ?key=<token> on connect (default: off, NO AUTH)")
    ap.add_argument("--stable-conf", type=float, default=0.90, dest="stable_conf")
    ap.add_argument(
        "--heartbeat-secs", type=float, default=5.0, dest="heartbeat_secs",
        help="print a per-connection health line every N seconds; 0 disables (default: 5.0)",
    )
    return ap.parse_args()


def _make_process_request(token: str | None):
    """Returns the `process_request` hook `websockets.asyncio.server.serve` calls before the
    WebSocket upgrade. Returning a Response (via `connection.respond`) short-circuits the
    handshake with that HTTP response instead of upgrading -- this is the idiomatic 17.x
    mechanism for an auth gate (the legacy websockets API used a different hook signature)."""

    def process_request(connection: ServerConnection, request):
        if not token:
            return None
        query = urllib.parse.urlsplit(request.path).query
        supplied_key = urllib.parse.parse_qs(query).get("key", [None])[0]
        if supplied_key != token:
            print(f"[ws_server] client ({connection.remote_address}): REJECTED (bad/missing ?key=)")
            return connection.respond(403, "Forbidden")
        return None

    return process_request


async def _serve(backend: VowelRuntime, args: argparse.Namespace) -> None:
    client_counter = itertools.count(1)
    overload_task = asyncio.create_task(_overload_loop())  # one per process, not per-connection

    async def handler(connection: ServerConnection) -> None:
        await _handle_connection(connection, backend, args, client_counter)

    async with serve(
        handler,
        args.host,
        args.port,
        process_request=_make_process_request(args.token),
    ) as server:
        addrs = ", ".join(str(sock.getsockname()) for sock in server.sockets)
        print(f"[ws_server] listening on {addrs}")
        await server.serve_forever()


def main() -> None:
    args = parse_args()

    print(
        f"[ws_server] loading model {args.model} (device={args.device}, optimize={args.optimize}, "
        f"stable_conf_threshold={args.stable_conf})..."
    )
    backend = VowelRuntime(
        args.model, device=args.device, optimize=args.optimize, stable_conf_threshold=args.stable_conf
    )

    print("[ws_server] running startup selftest...")
    result = backend.selftest()
    print(f"[ws_server] selftest: {result}")
    if not result["passed"]:
        print(f"[ws_server] REFUSING TO SERVE -- selftest failed: {result}")
        raise SystemExit(1)

    print(
        f"[ws_server] selftest PASSED (max_abs_prob_diff={result['max_abs_prob_diff']:.3e}, "
        f"n_smoothed_mismatches={result['n_smoothed_mismatches']}). "
        f"Starting server on {args.host}:{args.port}"
        + (" (token-protected)" if args.token else " (NO AUTH -- --token not set)")
    )
    asyncio.run(_serve(backend, args))


if __name__ == "__main__":
    main()
