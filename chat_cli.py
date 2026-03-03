#!/usr/bin/env python3
"""
chat_cli.py — Interactive chat with Qwen3-8B-FP8 via the PagedRuntime server.

Starts the inference server, waits for it to be ready, then opens a REPL
that sends messages to /v1/chat/completions with streaming.

Usage:
    python chat_cli.py                     # default settings
    python chat_cli.py --no-think          # disable thinking mode
    python chat_cli.py --max-tokens 2048   # longer responses
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent
SERVER = REPO / "inference" / "server.py"
PORT = 8888

# ANSI colors
DIM = "\033[2m"
BOLD = "\033[1m"
GREEN = "\033[32m"
CYAN = "\033[36m"
RESET = "\033[0m"


def wait_for_server(base_url: str, timeout: int = 300) -> bool:
    """Poll /health until the server is ready."""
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


def stream_chat(base_url: str, messages: list[dict], max_tokens: int) -> str:
    """Send a chat request and stream the response. Returns full text."""
    body = json.dumps({
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
    }).encode()

    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )

    full_text = ""
    in_think = False

    with urllib.request.urlopen(req) as resp:
        for raw_line in resp:
            line = raw_line.decode().strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break

            chunk = json.loads(data)
            delta = chunk.get("choices", [{}])[0].get("delta", {})
            text = delta.get("content", "")
            if not text:
                continue

            # Handle <think>...</think> blocks
            if "<think>" in text:
                parts = text.split("<think>", 1)
                if parts[0]:
                    print(parts[0], end="", flush=True)
                    full_text += parts[0]
                in_think = True
                print(f"{DIM}[thinking] ", end="", flush=True)
                remainder = parts[1]
                if "</think>" in remainder:
                    think_text, after = remainder.split("</think>", 1)
                    print(f"{think_text}{RESET}", end="", flush=True)
                    in_think = False
                    if after.strip():
                        print(after, end="", flush=True)
                    full_text += after
                else:
                    print(remainder, end="", flush=True)
                continue

            if "</think>" in text:
                parts = text.split("</think>", 1)
                print(f"{parts[0]}{RESET}", end="", flush=True)
                in_think = False
                after = parts[1]
                if after:
                    # Strip leading newlines after think block
                    after = after.lstrip("\n")
                    if after:
                        print(after, end="", flush=True)
                        full_text += after
                continue

            if in_think:
                print(text, end="", flush=True)
            else:
                print(text, end="", flush=True)
                full_text += text

    print()  # newline after response
    return full_text


def main():
    parser = argparse.ArgumentParser(
        description="Interactive chat with Qwen3-8B-FP8",
    )
    parser.add_argument("--max-tokens", type=int, default=1024,
                        help="Max tokens per response (default: 1024)")
    parser.add_argument("--no-think", action="store_true",
                        help="Disable thinking mode (add /no_think to system prompt)")
    parser.add_argument("--port", type=int, default=PORT,
                        help=f"Server port (default: {PORT})")
    parser.add_argument("--no-launch", action="store_true",
                        help="Don't start the server (connect to existing)")
    parser.add_argument("--kv-cache-dtype", default="fp8",
                        choices=["fp8", "fp16", "bf16"])
    args = parser.parse_args()

    port = args.port
    base_url = f"http://localhost:{port}"

    server_proc = None

    if not args.no_launch:
        print(f"{BOLD}Starting Qwen3-8B-FP8 server ...{RESET}")
        print(f"{DIM}  (first run compiles Triton/DeepGEMM kernels — may take a few minutes){RESET}")

        server_cmd = [
            sys.executable, str(SERVER),
            "--model", "Qwen/Qwen3-8B-FP8",
            "--port", str(port),
            "--max-model-len", "10240",
            "--max-num-seqs", "16",
            "--kv-cache-dtype", args.kv_cache_dtype,
            "--block-size", "10240",
            "--chunk-size", "8192",
            "--no-spec-decode",
        ]

        server_proc = subprocess.Popen(
            server_cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            preexec_fn=os.setsid,
        )

        if not wait_for_server(base_url):
            print("\nERROR: Server failed to start within 5 minutes.")
            server_proc.kill()
            sys.exit(1)

        print(f"\r  Server ready on port {port}.              ")
    else:
        print(f"Connecting to existing server on port {port} ...")
        if not wait_for_server(base_url, timeout=5):
            print(f"ERROR: No server found at {base_url}")
            sys.exit(1)

    # Build conversation
    messages: list[dict] = []

    system_content = "You are a helpful assistant."
    if args.no_think:
        system_content += " /no_think"

    messages.append({"role": "system", "content": system_content})

    print()
    print(f"{BOLD}Qwen3-8B-FP8 Chat{RESET}")
    if args.no_think:
        print(f"{DIM}Thinking mode: OFF{RESET}")
    else:
        print(f"{DIM}Thinking mode: ON (use --no-think to disable){RESET}")
    print(f"{DIM}Type 'quit' or Ctrl+C to exit.{RESET}")
    print()

    try:
        while True:
            try:
                user_input = input(f"{GREEN}You:{RESET} ").strip()
            except EOFError:
                break

            if not user_input:
                continue
            if user_input.lower() in ("quit", "exit", "q"):
                break

            messages.append({"role": "user", "content": user_input})

            print(f"{CYAN}Assistant:{RESET} ", end="", flush=True)
            assistant_text = stream_chat(base_url, messages, args.max_tokens)

            messages.append({"role": "assistant", "content": assistant_text})
            print()

    except KeyboardInterrupt:
        print("\n")

    finally:
        if server_proc is not None:
            print("Shutting down server ...")
            os.killpg(os.getpgid(server_proc.pid), signal.SIGTERM)
            server_proc.wait(timeout=10)
            print("Done.")


if __name__ == "__main__":
    main()
