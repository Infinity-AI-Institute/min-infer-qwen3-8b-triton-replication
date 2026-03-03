#!/usr/bin/env python3
"""
correctness_bench.py — MMLU correctness check using lm-evaluation-harness.

Runs a subset of MMLU (generative mode) against the inference server's
/v1/chat/completions endpoint to verify the engine produces correct outputs,
not just fast ones.

Requirements: pip install lm-eval

Usage:
    # Against an already-running server:
    python benchmarks/correctness_bench.py --base-url http://localhost:8888

    # Auto-launch server, run eval, shut down:
    python benchmarks/correctness_bench.py --launch

    # Integrated via diff_benchmarks.py:
    python benchmarks/diff_benchmarks.py --correctness ...
"""

import argparse
import http.server
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SERVER_SCRIPT = REPO / "inference" / "server.py"


def wait_for_server(base_url: str, timeout: int = 300) -> bool:
    """Poll /health until server is ready."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            r = urllib.request.urlopen(f"{base_url}/health", timeout=2)
            if r.status == 200:
                return True
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(2)
        elapsed = int(time.time() - t0)
        print(f"\r  Waiting for server... {elapsed}s", end="", flush=True)
    return False


def start_server(port: int = 8888) -> subprocess.Popen:
    """Start the inference server as a subprocess."""
    cmd = [
        sys.executable, str(SERVER_SCRIPT),
        "--model", "Qwen/Qwen3-8B-FP8",
        "--port", str(port),
        "--max-model-len", "10240",
        "--max-num-seqs", "16",
        "--kv-cache-dtype", "fp8",
        "--block-size", "10240",
        "--chunk-size", "8192",
        "--no-spec-decode",
        "--enable-thinking",
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        preexec_fn=os.setsid,
    )
    return proc


def stop_server(proc: subprocess.Popen) -> None:
    """Gracefully stop the server."""
    if proc and proc.poll() is None:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)


# ── Correctness proxy ────────────────────────────────────────────────────────
#
# Thin HTTP proxy between lm-eval and the inference server.  Ensures both
# vLLM and our engine produce comparable MMLU outputs by:
#   1. Forcing temperature=0 + top_p=1 in every request (prevents vLLM's
#      generation_config from overriding to temperature=0.6).
#   2. Stripping <think>…</think> blocks from response content (prevents
#      thinking output from poisoning exact_match scoring).


def _strip_thinking_from_response(body: bytes) -> bytes:
    """Strip <think>…</think> from chat completion response JSON."""
    try:
        data = json.loads(body)
        for choice in data.get("choices", []):
            msg = choice.get("message", {})
            content = msg.get("content", "")
            if not content:
                continue
            # Complete <think>…</think> blocks
            cleaned = re.sub(r"<think>.*?</think>\s*", "", content, flags=re.DOTALL)
            # Truncated <think> (hit max_tokens before </think>)
            if cleaned.startswith("<think>"):
                cleaned = ""
            msg["content"] = cleaned.strip()
        return json.dumps(data).encode()
    except (json.JSONDecodeError, KeyError):
        return body


def _force_greedy(body: bytes) -> bytes:
    """Force greedy decoding, enable thinking, and fix stop-sequences.

    lm-eval sends stop=["\n"] which halts generation inside <think>\\n before
    the model can produce the actual answer.  We remove "\\n" from stop so the
    model completes normally, then strip the thinking block from the response.

    We also inject chat_template_kwargs to enable thinking mode, so both
    vLLM and our engine use the same template (enable_thinking=True).
    """
    try:
        data = json.loads(body)
        data["temperature"] = 0.0
        data["top_p"] = 1.0
        data.pop("top_k", None)
        # Enable thinking for both engines:
        # - vLLM: reads chat_template_kwargs
        # - Our engine: reads enable_thinking directly from body
        data["chat_template_kwargs"] = {"enable_thinking": True}
        data["enable_thinking"] = True
        # Remove '\n' from stop sequences — it kills generation inside <think>
        stops = data.get("stop")
        if isinstance(stops, list):
            data["stop"] = [s for s in stops if s != "\n"]
            if not data["stop"]:
                del data["stop"]
        return json.dumps(data).encode()
    except (json.JSONDecodeError, KeyError):
        return body


class _CorrectnessProxy(http.server.HTTPServer):
    """HTTP proxy that normalizes requests/responses for MMLU correctness."""

    allow_reuse_address = True

    def __init__(self, proxy_port: int, target_base: str):
        self.target_base = target_base.rstrip("/")

        outer = self  # capture for handler

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                url = f"{outer.target_base}{self.path}"
                try:
                    req = urllib.request.Request(url)
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        data = resp.read()
                        self.send_response(resp.status)
                        self.send_header("Content-Type",
                                         resp.headers.get("Content-Type", "application/json"))
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                except Exception as e:
                    self.send_error(502, str(e))

            def do_POST(self):
                content_len = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_len)

                # Force greedy decoding on chat completion requests
                if "/v1/chat/completions" in self.path:
                    body = _force_greedy(body)

                url = f"{outer.target_base}{self.path}"
                req = urllib.request.Request(
                    url, data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=300) as resp:
                        resp_body = resp.read()
                        # Strip thinking blocks from response
                        if "/v1/chat/completions" in self.path:
                            resp_body = _strip_thinking_from_response(resp_body)
                        self.send_response(resp.status)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(resp_body)))
                        self.end_headers()
                        self.wfile.write(resp_body)
                except urllib.error.HTTPError as e:
                    err_body = e.read()
                    self.send_response(e.code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err_body)))
                    self.end_headers()
                    self.wfile.write(err_body)
                except Exception as e:
                    self.send_error(502, str(e))

            def log_message(self, format, *args):
                pass  # suppress per-request logging

        super().__init__(("127.0.0.1", proxy_port), Handler)


_PROXY_PORTS = [
    18889, 18891, 18893, 18895, 18897, 18899, 18901, 18903, 18905, 18907,
    18909, 18911, 18913, 18915, 18917, 18919, 18921, 18923, 18925, 18927,
    18929, 18931, 18933, 18935, 18937,
]


def start_correctness_proxy(proxy_port: int | None, target_base: str) -> _CorrectnessProxy:
    """Start the correctness proxy in a background thread.  Returns the server.

    If *proxy_port* is None (or 0), tries ports from _PROXY_PORTS until one binds.
    """
    if proxy_port:
        ports = [proxy_port]
    else:
        ports = list(_PROXY_PORTS)

    last_err: OSError | None = None
    for port in ports:
        try:
            server = _CorrectnessProxy(port, target_base)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            return server
        except OSError as e:
            last_err = e
            continue
    raise last_err  # all ports exhausted


# 6 diverse MMLU subjects (~25 questions each ≈ 150 total).
# limit applies per-subject, so we pick a small representative set.
DEFAULT_SUBJECTS = [
    "mmlu_abstract_algebra_generative",
    "mmlu_anatomy_generative",
    "mmlu_college_computer_science_generative",
    "mmlu_us_foreign_policy_generative",
    "mmlu_high_school_physics_generative",
    "mmlu_philosophy_generative",
]


def run_correctness(
    base_url: str,
    limit: int = 25,
    model_name: str = "Qwen/Qwen3-8B-FP8",
    num_concurrent: int = 8,
    subjects: list[str] | None = None,
    proxy_port: int = 0,
) -> dict:
    """Run MMLU generative evaluation via a correctness proxy.

    A thin proxy is started on *proxy_port* that forces greedy decoding and
    strips <think> blocks, so both vLLM and our engine are scored fairly.

    Can be called standalone or from diff_benchmarks.py.
    limit is per-subject; total questions ≈ limit × len(subjects).
    """
    try:
        import lm_eval
    except ImportError:
        print("ERROR: lm-eval not installed. Run: pip install lm-eval")
        sys.exit(1)

    if subjects is None:
        subjects = DEFAULT_SUBJECTS

    # Start proxy: lm-eval → proxy (greedy + strip thinking) → real server
    proxy = start_correctness_proxy(proxy_port or None, base_url)
    actual_port = proxy.server_address[1]
    proxy_url = f"http://127.0.0.1:{actual_port}/v1/chat/completions"

    model_args = (
        f"model={model_name},"
        f"base_url={proxy_url},"
        f"num_concurrent={num_concurrent},"
        f"max_gen_toks=4096,"
        f"tokenized_requests=False"
    )

    # Terse instruction forces single-letter answers so lm-eval's
    # exact_match filter works.  The proxy strips any <think> blocks.
    system_instruction = (
        "Answer with ONLY the letter of the correct option (A, B, C, or D). "
        "Do not explain."
    )

    total_q = limit * len(subjects)
    print(f"\n  Running MMLU correctness check (~{total_q} questions, {len(subjects)} subjects) ...")
    print(f"  Proxy: 127.0.0.1:{actual_port} → {base_url}  (greedy + strip <think>)")
    print(f"  subjects: {', '.join(s.replace('mmlu_','').replace('_generative','') for s in subjects)}\n")

    try:
        results = lm_eval.simple_evaluate(
            model="local-chat-completions",
            model_args=model_args,
            tasks=subjects,
            limit=limit,
            num_fewshot=0,
            apply_chat_template=True,
            system_instruction=system_instruction,
            log_samples=False,
            verbosity="WARNING",
        )
    finally:
        proxy.shutdown()
        proxy.server_close()

    return results


def extract_scores(results: dict) -> list[tuple[str, float]]:
    """Extract per-subject (short_name, accuracy) from lm-eval results dict."""
    all_results = results.get("results", {})
    scores = []
    for task_name, metrics in sorted(all_results.items()):
        acc = None
        for key in ("exact_match,get_response", "exact_match,strict-match",
                     "exact_match,flexible-extract", "acc,none", "acc_norm,none"):
            if key in metrics:
                acc = metrics[key]
                break
        if acc is not None:
            short_name = task_name.replace("mmlu_", "").replace("_generative", "")
            scores.append((short_name, acc))
    return scores


def print_results(results: dict, threshold: float = 0.50) -> bool:
    """Print accuracy breakdown. Returns True if above threshold."""
    print("\n" + "=" * 60)
    print("  MMLU Generative — Correctness Results")
    print("=" * 60)

    subjects = extract_scores(results)

    if subjects:
        print(f"\n  {'Subject':<35} {'Accuracy':>8}")
        print(f"  {'─' * 35} {'─' * 8}")
        for name, acc in subjects:
            bar = "█" * int(acc * 10) + "░" * (10 - int(acc * 10))
            print(f"  {name:<35} {acc:>7.1%}  {bar}")

    if subjects:
        overall_acc = sum(a for _, a in subjects) / len(subjects)
        print(f"\n  {'OVERALL (macro avg)':<35} {overall_acc:>7.1%}")
    else:
        print("\n  WARNING: Could not extract accuracy from results")
        overall_acc = 0.0

    passed = overall_acc >= threshold
    status = "PASS" if passed else "FAIL"
    print(f"\n  Threshold: {threshold:.0%}  →  {status}")
    print("=" * 60)

    return passed


def main():
    parser = argparse.ArgumentParser(
        description="MMLU correctness check for the inference engine",
    )
    parser.add_argument("--base-url", default="http://localhost:8888",
                        help="Server base URL (default: http://localhost:8888)")
    parser.add_argument("--launch", action="store_true",
                        help="Auto-launch and stop the server")
    parser.add_argument("--port", type=int, default=8888,
                        help="Server port when using --launch (default: 8888)")
    parser.add_argument("--limit", type=int, default=25,
                        help="MMLU questions per subject (default: 25, ~150 total)")
    parser.add_argument("--threshold", type=float, default=0.50,
                        help="Minimum accuracy to pass (default: 0.50)")
    parser.add_argument("--model", default="Qwen/Qwen3-8B-FP8",
                        help="Model name for lm-eval (default: Qwen/Qwen3-8B-FP8)")
    args = parser.parse_args()

    server_proc = None
    base_url = args.base_url

    if args.launch:
        base_url = f"http://localhost:{args.port}"
        print(f"Starting server on port {args.port} ...")
        server_proc = start_server(port=args.port)
        if not wait_for_server(base_url):
            print("\nERROR: Server failed to start.")
            stop_server(server_proc)
            sys.exit(1)
        print(f"\r  Server ready.                    ")

    try:
        results = run_correctness(
            base_url=base_url,
            limit=args.limit,
            model_name=args.model,
        )
        passed = print_results(results, threshold=args.threshold)
        sys.exit(0 if passed else 1)
    finally:
        if server_proc is not None:
            print("Shutting down server ...")
            stop_server(server_proc)


if __name__ == "__main__":
    main()
