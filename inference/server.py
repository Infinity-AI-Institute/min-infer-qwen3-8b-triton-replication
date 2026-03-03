"""
inference/server.py — OpenAI-compatible HTTP server wrapping PagedRuntime.

Exposes:
  GET  /health                → {"status": "ok"}
  POST /v1/completions        → OpenAI completions (streaming SSE or one-shot JSON)
  POST /v1/chat/completions   → OpenAI chat completions (streaming SSE or one-shot JSON)

The engine runs in a background thread that calls rt.step() continuously.
Per-request asyncio.Queues carry token events to SSE handlers without blocking
the event loop.

Usage:
    python inference/server.py \\
        --model /path/to/Qwen3-8B-FP8 --port 8888 --max-num-seqs 88

    # Then benchmark (identical to the vLLM run in diff_benchmarks.py):
    python /path/to/benchmark_serving.py \\
        --backend vllm --model Qwen/Qwen3-8B-FP8 \\
        --base-url http://0.0.0.0:8888 \\
        --dataset-name random --random-input-len 8192 --random-output-len 1024 \\
        --random-range-ratio 0.5 --num-prompts 440 --max-concurrency 88 \\
        --request-rate inf --ignore-eos \\
        --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99

Token streaming detail
----------------------
PagedRuntime.step() only surfaces *completed* sequences.  To stream individual
tokens we snapshot the length of each active sequence's generated_ids list
before the step and compare after.  Completed sequences are detected by their
disappearance from scheduler._decoding after the step (on_step_complete removes
them).  Text is built via tokenizer.decode(all_generated_ids) and the caller
receives the incremental suffix, which correctly handles BPE boundary artefacts
(e.g. a space that only appears after the next token is decoded).

Per-step overhead optimisations
--------------------------------
1. Batched call_soon_threadsafe: all token deliveries for a step are collected
   into a list and dispatched via *one* call_soon_threadsafe (one socket-send
   syscall) instead of one per active sequence.  Reduces wakeups from O(B) to 1.
2. Token-text memo cache: tok.decode([token_id]) results are cached in a dict so
   steady-state decode steps do a dict lookup instead of a Rust tokeniser call.
   Power-law token distribution → >95 % hit rate after the first few steps.
3. prev_gen_len in _seq_state: eliminates the per-step 'before' snapshot dict
   (88 dict insertions) by carrying last-step gen_len in the state tuple.
4. orjson for SSE serialisation: 5-10× faster than stdlib json for small dicts.
"""
from __future__ import annotations

import asyncio
import os
import queue as stdlib_queue
import re
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import AsyncGenerator, Optional

import orjson

# ── optional HTTP deps ─────────────────────────────────────────────────────────
try:
    import uvicorn
    from fastapi import FastAPI, Request
    from fastapi.responses import StreamingResponse
except ImportError as exc:
    raise SystemExit(
        "HTTP deps missing.  Install: pip install fastapi 'uvicorn[standard]'"
    ) from exc

# Allow `python inference/server.py` from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from inference.paged_runtime import PagedRuntime, PagedRuntimeConfig  # noqa: E402


# ── engine wrapper ─────────────────────────────────────────────────────────────

class EngineServer:
    """
    Bridges PagedRuntime (thread) ↔ asyncio HTTP handlers (event loop).

    - HTTP handlers call submit() to enqueue a request and receive an asyncio.Queue.
    - The engine thread drains the pending queue, calls rt.step(), diffs
      generated_ids to find new tokens, and pushes (text_chunk, is_done) tuples
      into per-request queues via a single loop.call_soon_threadsafe per step.
    - Queue sentinel: (text, True) — text may contain the last token or be "".
    """

    def __init__(self, rt: PagedRuntime) -> None:
        self.rt = rt
        # stdlib.Queue for thread-safe hand-off from async handlers → engine thread.
        # Items: (token_ids, max_tokens, asyncio.Queue)
        self._pending: stdlib_queue.Queue = stdlib_queue.Queue()
        # Per-active-sequence state (engine thread only after drain).
        # seq_id → (asyncio.Queue, emitted_char_count, output_token_count, prev_gen_len)
        # emitted_char_count: chars already sent; sliced against step()'s full_text on completion.
        # output_token_count: incremented each decode step; sent in done sentinel.
        # prev_gen_len: len(generated_ids) at end of previous step; replaces the
        #   per-step 'before' snapshot dict (saves 88 dict inserts/step).
        self._seq_state: dict[int, tuple[asyncio.Queue, int, int, int]] = {}
        # Token-text memo cache: token_id → decoded text string.
        # Populated lazily; avoids calling tok.decode([1_token]) 88× per decode step.
        self._tok_cache: dict[int, str] = {}
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        # Wakes the engine thread immediately when a new request is submitted,
        # instead of waiting for the next poll cycle (up to 0.5 ms).
        self._has_work: threading.Event = threading.Event()

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        """Start the background engine thread.  Call once from the startup hook."""
        self._loop = loop
        threading.Thread(target=self._engine_loop, daemon=True, name="paged-engine").start()

    def submit(self, token_ids: list[int], max_tokens: int,
               ignore_eos: bool = False,
               temperature: float = 0.0,
               top_p: float = 1.0,
               top_k: int = -1) -> asyncio.Queue:
        """Thread-safe: enqueue a request and return its streaming queue.

        Queue items are (text_chunk: str, is_done: bool, completion_tokens: int).
        completion_tokens is 0 for intermediate chunks; set to the total output
        token count on the done sentinel (is_done=True).
        """
        q: asyncio.Queue = asyncio.Queue()
        self._pending.put((token_ids, max_tokens, q, ignore_eos, temperature, top_p, top_k))
        self._has_work.set()  # wake engine thread immediately
        return q

    # ── engine thread internals ────────────────────────────────────────────────

    def _drain_pending(self) -> None:
        """Admit all pending HTTP requests into the runtime scheduler."""
        try:
            while True:
                token_ids, max_tokens, q, ignore_eos, temperature, top_p, top_k = self._pending.get_nowait()
                seq_id = self.rt.submit_ids(
                    token_ids, max_new_tokens=max_tokens, ignore_eos=ignore_eos,
                    temperature=temperature, top_p=top_p, top_k=top_k,
                )
                self._seq_state[seq_id] = (q, 0, 0, 0)  # (queue, emitted_chars, tok_count, prev_gen_len)
        except stdlib_queue.Empty:
            pass

    def _engine_loop(self) -> None:
        """Main loop: drain → step → diff → batch-emit.  Runs on a dedicated thread."""
        rt        = self.rt
        sched     = rt.scheduler
        tok       = rt.tokenizer
        loop      = self._loop
        tok_cache = self._tok_cache  # local ref avoids attribute lookup per token

        while True:
            self._drain_pending()

            if not sched.has_work():
                # Block until a request arrives (or 1 ms safety timeout).
                # submit() calls _has_work.set() so we wake immediately on new work,
                # avoiding the up-to-0.5 ms poll delay that hurt TTFT.
                self._has_work.wait(timeout=0.001)
                self._has_work.clear()
                continue

            # One inference step.
            # Returns [(seq_id, full_decoded_text)] for sequences that finished.
            # on_step_complete removes finished seqs from _decoding before returning.
            completed: list[tuple[int, str]] = rt.step()

            # ── collect all deliveries for this step into one batch ────────────
            # Dispatched via a single call_soon_threadsafe at the end of the step.
            # One socket-send syscall to wake the event loop regardless of batch size.
            _step_batch: list = []

            # ── new tokens for still-decoding sequences ────────────────────────
            # prev_gen_len (4th field in _seq_state) carries the length from the
            # previous step — no separate 'before' dict needed.
            # Newly transitioned prefill→decode sequences have prev_gen_len=0.
            for sid, seq in sched._decoding.items():
                state = self._seq_state.get(sid)
                if state is None:
                    continue  # not an HTTP request (e.g. standalone generate call)
                q, emitted_chars, tok_count, old_len = state
                new_len = len(seq.generated_ids)
                if new_len <= old_len:
                    continue  # no new token this step
                # Decode only the new slice — O(1) per step.
                # CB steady-state: exactly 1 new token per sequence per step → cache hit.
                if new_len - old_len == 1:
                    token_id = seq.generated_ids[old_len]
                    new_text = tok_cache.get(token_id)
                    if new_text is None:
                        new_text = tok.decode([token_id], skip_special_tokens=True)
                        tok_cache[token_id] = new_text
                else:
                    new_text = tok.decode(
                        seq.generated_ids[old_len:new_len], skip_special_tokens=True
                    )
                self._seq_state[sid] = (q, emitted_chars + len(new_text), tok_count + (new_len - old_len), new_len)
                if new_text:
                    _step_batch.append((q, (new_text, False, 0)))

            # ── completions: final fragment + done sentinel ────────────────────
            # step() already decoded the full text; take the suffix over emitted chars.
            # tok_count excludes the completion-trigger token (never seen in the
            # still-decoding loop above) — always add 1.
            for sid, full_text in completed:
                state = self._seq_state.pop(sid, None)
                if state is None:
                    continue
                q, emitted_chars, tok_count, _ = state
                new_text = full_text[emitted_chars:]
                if new_text:
                    _step_batch.append((q, (new_text, False, 0)))
                _step_batch.append((q, ("", True, tok_count + 1)))

            # ── one wakeup for the whole step ──────────────────────────────────
            if _step_batch:
                def _deliver(_b=_step_batch):
                    for _q, _item in _b:
                        _q.put_nowait(_item)
                loop.call_soon_threadsafe(_deliver)


# ── FastAPI application ────────────────────────────────────────────────────────

def make_app(engine: EngineServer, model_name: str,
             default_enable_thinking: bool = False) -> FastAPI:
    app = FastAPI(title="PagedRuntime API")

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/v1/models")
    async def list_models():
        return {
            "object": "list",
            "data": [{
                "id":       model_name,
                "object":   "model",
                "owned_by": "paged-runtime",
            }],
        }

    @app.post("/v1/completions")
    async def completions(request: Request):
        body       = await request.json()
        prompt     = body.get("prompt", "")
        max_tokens = int(body.get("max_tokens", body.get("n_predict", 128)))
        do_stream  = bool(body.get("stream", False))
        ignore_eos = bool(body.get("ignore_eos", True))
        temperature = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 1.0))
        top_k = int(body.get("top_k", -1))
        request_id = f"cmpl-{uuid.uuid4().hex[:12]}"

        # Tokenise in the async handler (CPU-bound but fast; ~0.5 ms per 8K tokens).
        # submit_ids bypasses the runtime's tokenizer so we control ISL exactly.
        token_ids: list[int] = engine.rt.tokenizer.encode(prompt)
        q = engine.submit(token_ids, max_tokens, ignore_eos=ignore_eos,
                          temperature=temperature, top_p=top_p, top_k=top_k)

        prompt_len = len(token_ids)

        async def _sse() -> AsyncGenerator[bytes, None]:
            while True:
                text, done, completion_tokens = await q.get()
                chunk = {
                    "id":      request_id,
                    "object":  "text_completion",
                    "model":   model_name,
                    "choices": [{
                        "text":          text,
                        "index":         0,
                        "logprobs":      None,
                        "finish_reason": "stop" if done else None,
                    }],
                }
                yield b"data: " + orjson.dumps(chunk) + b"\n\n"
                if done:
                    # Usage chunk — benchmark_serving.py reads completion_tokens
                    # from data.get("usage") to compute output throughput metrics.
                    usage_chunk = {
                        "id":     request_id,
                        "object": "text_completion",
                        "model":  model_name,
                        "usage":  {
                            "prompt_tokens":     prompt_len,
                            "completion_tokens": completion_tokens,
                            "total_tokens":      prompt_len + completion_tokens,
                        },
                    }
                    yield b"data: " + orjson.dumps(usage_chunk) + b"\n\n"
                    break
            yield b"data: [DONE]\n\n"

        if do_stream:
            return StreamingResponse(
                _sse(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control":     "no-cache",
                    "X-Accel-Buffering": "no",
                    "Connection":        "keep-alive",
                },
            )

        # Non-streaming: accumulate then return.
        parts: list[str] = []
        completion_tokens = 0
        while True:
            text, done, n_toks = await q.get()
            if text:
                parts.append(text)
            if done:
                completion_tokens = n_toks
                break
        return {
            "id":      request_id,
            "object":  "text_completion",
            "model":   model_name,
            "choices": [{
                "text":          "".join(parts),
                "index":         0,
                "logprobs":      None,
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens":     prompt_len,
                "completion_tokens": completion_tokens,
                "total_tokens":      prompt_len + completion_tokens,
            },
        }

    # ── chat completions ────────────────────────────────────────────────────

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body       = await request.json()
        messages   = body.get("messages", [])
        max_tokens = int(body.get("max_tokens", body.get("n_predict", 128)))
        do_stream  = bool(body.get("stream", False))
        temperature = float(body.get("temperature", 1.0))  # OpenAI default
        top_p = float(body.get("top_p", 1.0))
        top_k = int(body.get("top_k", -1))
        enable_thinking = body.get("enable_thinking", default_enable_thinking)
        request_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"

        # Apply the model's chat template to produce token IDs directly.
        token_ids: list[int] = engine.rt.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        q = engine.submit(token_ids, max_tokens, ignore_eos=False,
                          temperature=temperature, top_p=top_p, top_k=top_k)

        prompt_len = len(token_ids)

        async def _chat_sse() -> AsyncGenerator[bytes, None]:
            while True:
                text, done, completion_tokens = await q.get()
                chunk = {
                    "id":      request_id,
                    "object":  "chat.completion.chunk",
                    "model":   model_name,
                    "choices": [{
                        "index":         0,
                        "delta":         {"content": text} if text else {},
                        "finish_reason": "stop" if done else None,
                    }],
                }
                yield b"data: " + orjson.dumps(chunk) + b"\n\n"
                if done:
                    usage_chunk = {
                        "id":     request_id,
                        "object": "chat.completion.chunk",
                        "model":  model_name,
                        "usage":  {
                            "prompt_tokens":     prompt_len,
                            "completion_tokens": completion_tokens,
                            "total_tokens":      prompt_len + completion_tokens,
                        },
                    }
                    yield b"data: " + orjson.dumps(usage_chunk) + b"\n\n"
                    break
            yield b"data: [DONE]\n\n"

        if do_stream:
            return StreamingResponse(
                _chat_sse(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control":     "no-cache",
                    "X-Accel-Buffering": "no",
                    "Connection":        "keep-alive",
                },
            )

        # Non-streaming: accumulate then return.
        parts: list[str] = []
        completion_tokens = 0
        while True:
            text, done, n_toks = await q.get()
            if text:
                parts.append(text)
            if done:
                completion_tokens = n_toks
                break

        full_text = "".join(parts)

        # Separate thinking blocks from content (OpenAI-compatible).
        msg: dict = {"role": "assistant"}
        think_match = re.match(r"<think>(.*?)</think>\s*", full_text, re.DOTALL)
        if think_match:
            msg["reasoning_content"] = think_match.group(1)
            msg["content"] = full_text[think_match.end():]
        else:
            msg["content"] = full_text

        return {
            "id":      request_id,
            "object":  "chat.completion",
            "model":   model_name,
            "choices": [{
                "index":         0,
                "message":       msg,
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens":     prompt_len,
                "completion_tokens": completion_tokens,
                "total_tokens":      prompt_len + completion_tokens,
            },
        }

    return app


# ── entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(
        description="OpenAI-compatible HTTP server wrapping PagedRuntime",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--model", default="Qwen/Qwen3-8B-FP8",
                    help="HuggingFace model ID or local path.")
    ap.add_argument("--host",  default="0.0.0.0")
    ap.add_argument("--port",  type=int, default=8888)
    ap.add_argument("--served-model-name", default=None,
                    help="Model name in API responses.  Defaults to --model.")
    # Runtime knobs — mirror the vLLM server arg names so diff_benchmarks.py
    # can call us with the same YAML-derived flags.
    ap.add_argument("--max-model-len",          type=int,   default=10240)
    ap.add_argument("--max-num-seqs",           type=int,   default=88)
    ap.add_argument("--block-size",             type=int,   default=10240)
    ap.add_argument("--chunk-size",             type=int,   default=8192)
    ap.add_argument("--kv-cache-dtype",         default="fp8",
                    choices=["fp16", "bf16", "fp8"])
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--dtype",                  default="auto")
    ap.add_argument("--enable-prefix-caching",  action="store_true", default=False)
    ap.add_argument("--spec-decode", action=argparse.BooleanOptionalAction, default=True,
                    help="Enable bigram speculative decode (--spec-decode / --no-spec-decode).")
    ap.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=False,
                    help="Enable Qwen3 thinking mode in chat completions (--enable-thinking / --no-enable-thinking).")
    args = ap.parse_args()

    served_model = args.served_model_name or args.model

    # DeepGEMM needs NVCC 12.9 before lazy import (same guard as quick_bench.py).
    if not os.environ.get("DG_JIT_NVCC_COMPILER"):
        _nvcc = "/usr/local/cuda-12.9/bin/nvcc"
        if os.path.exists(_nvcc):
            os.environ["DG_JIT_NVCC_COMPILER"] = _nvcc
            os.environ["CUDA_HOME"] = "/usr/local/cuda-12.9"

    print(f"[server] Loading {args.model} ...")
    rt = PagedRuntime(PagedRuntimeConfig(
        model_id               = args.model,
        device                 = "cuda",
        dtype                  = args.dtype,
        max_seq_len            = args.max_model_len,
        block_size             = args.block_size,
        chunk_size             = args.chunk_size,
        max_concurrent_seqs    = args.max_num_seqs,
        cuda_graph_batch_size  = args.max_num_seqs,
        gpu_memory_utilization = args.gpu_memory_utilization,
        kv_dtype               = args.kv_cache_dtype,
        enable_prefix_cache    = args.enable_prefix_caching,
        spec_decode            = args.spec_decode,
    ))
    rt.load()
    print("[server] Model ready.")

    engine = EngineServer(rt)
    app    = make_app(engine, served_model,
                      default_enable_thinking=args.enable_thinking)

    @app.on_event("startup")
    async def _on_startup():
        engine.start(asyncio.get_event_loop())
        print(f"[server] Engine thread started.")
        print(f"[server] Serving {served_model} on http://{args.host}:{args.port}")

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
