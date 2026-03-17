"""
FraudShield — Federated Learning Orchestrator
Launches FL server + 3 bank clients as subprocesses on Windows.
Streams all output with coloured prefixes. Works on Windows (no fork).

Usage:
    python fl_server/run_all.py
"""

import subprocess
import sys
import time
import threading
import json
import os
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
FL_SERVER = ROOT / "fl_server" / "server.py"
BANK_CLIENT = ROOT / "bank_agent" / "client.py"
TRAINING_LOG = ROOT / "fl_server" / "training_log.json"
GLOBAL_MODEL = ROOT / "fl_server" / "global_model.json"

PYTHON = sys.executable  # Always use same venv python


# ── ANSI colours (work in Windows Terminal / VS Code) ─────────────────────────
COLOURS = {
    "SERVER": "\033[95m",  # Magenta
    "HDFC":   "\033[94m",  # Blue
    "SBI":    "\033[92m",  # Green
    "ICICI":  "\033[93m",  # Yellow
    "RESET":  "\033[0m",
    "BOLD":   "\033[1m",
    "RED":    "\033[91m",
}


def enable_windows_ansi():
    """Enable ANSI escape codes in Windows console."""
    if sys.platform == "win32":
        import ctypes
        kernel32 = ctypes.windll.kernel32
        kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)


def stream_output(proc: subprocess.Popen, prefix: str) -> None:
    """Read lines from a subprocess and print with coloured prefix."""
    colour = COLOURS.get(prefix, "")
    reset = COLOURS["RESET"]

    if proc.stdout is None:
        return

    try:
        for line in iter(proc.stdout.readline, ""):
            if line.strip():
                print(f"{colour}[{prefix}]{reset} {line.rstrip()}", flush=True)
    except Exception:
        pass


def print_header():
    b = COLOURS["BOLD"]
    r = COLOURS["RESET"]
    print(f"\n{b}{'='*60}{r}")
    print(f"{b}  FraudShield — Federated Learning Orchestrator{r}")
    print(f"{b}{'='*60}{r}")
    print(f"  Server  : {FL_SERVER}")
    print(f"  Clients : HDFC | SBI | ICICI")
    print(f"  Rounds  : 5")
    print(f"  DP Noise: σ=0.01 (differential privacy)")
    print(f"{b}{'='*60}{r}\n")


def print_summary():
    """Print final training summary from log file."""
    b = COLOURS["BOLD"]
    g = COLOURS["ICICI"]  # Green
    r = COLOURS["RESET"]

    print(f"\n{b}{'='*60}{r}")
    print(f"{b}  TRAINING COMPLETE — SUMMARY{r}")
    print(f"{b}{'='*60}{r}")

    if TRAINING_LOG.exists():
        try:
            log = json.loads(TRAINING_LOG.read_text())
            print(f"\n  {'Round':<8} {'Accuracy':<12} {'Loss':<10} {'Clients'}")
            print(f"  {'-'*40}")
            for entry in log:
                acc_pct = f"{entry['accuracy']*100:.2f}%"
                print(
                    f"  {entry['round']:<8} "
                    f"{g}{acc_pct:<12}{r} "
                    f"{entry['loss']:<10.4f} "
                    f"{entry.get('clients', 3)}"
                )
            if log:
                final_acc = log[-1]["accuracy"]
                status = (
                    f"{g}✓ PASSED{r}" if final_acc >= 0.80
                    else f"{COLOURS['RED']}✗ Below 0.80 target{r}"
                )
                print(f"\n  Final accuracy: {g}{final_acc*100:.2f}%{r} — {status}")
        except json.JSONDecodeError:
            print("  Could not parse training log.")
    else:
        print("  training_log.json not found.")

    if GLOBAL_MODEL.exists():
        print(f"\n  {g}✓ Global model saved{r} → {GLOBAL_MODEL}")
    else:
        print(f"\n  {COLOURS['RED']}✗ global_model.json not found{r}")

    print(f"{b}{'='*60}{r}\n")


def main():
    enable_windows_ansi()
    print_header()

    env = os.environ.copy()
    # Force unbuffered output from subprocesses (critical for real-time streaming)
    env["PYTHONUNBUFFERED"] = "1"
    # Force UTF-8 encoding on Windows — prevents crashes on any non-ASCII characters
    env["PYTHONUTF8"] = "1"

    procs: list[subprocess.Popen] = []
    threads: list[threading.Thread] = []

    # ── Start FL Server ───────────────────────────────────────────────────────
    print("  Starting FL server...", flush=True)
    server_proc = subprocess.Popen(
        [PYTHON, str(FL_SERVER)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,           # Line-buffered
        env=env,
        cwd=str(ROOT),
    )
    procs.append(server_proc)

    server_thread = threading.Thread(
        target=stream_output, args=(server_proc, "SERVER"), daemon=True
    )
    server_thread.start()
    threads.append(server_thread)

    # Wait for server to be ready
    print("  Waiting 10s for server to initialise...\n", flush=True)
    time.sleep(10)

    if server_proc.poll() is not None:
        print(
            f"{COLOURS['RED']}[ERROR] Server exited early (code {server_proc.returncode}). "
            f"Check fl_server/server.py.{COLOURS['RESET']}"
        )
        sys.exit(1)

    # ── Start 3 Bank Clients ─────────────────────────────────────────────────
    for bank_id in ["HDFC", "SBI", "ICICI"]:
        bank_env = env.copy()
        bank_env["BANK_ID"] = bank_id
        bank_env["FL_SERVER"] = "localhost:8080"

        proc = subprocess.Popen(
            [PYTHON, str(BANK_CLIENT)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=bank_env,
            cwd=str(ROOT),
        )
        procs.append(proc)

        t = threading.Thread(
            target=stream_output, args=(proc, bank_id), daemon=True
        )
        t.start()
        threads.append(t)

        time.sleep(0.5)  # Stagger client startups slightly

    print("\n  All clients started. Training in progress...\n", flush=True)

    # ── Wait for server to finish ─────────────────────────────────────────────
    server_proc.wait()

    # Give clients a moment to wrap up
    time.sleep(2)

    # Terminate any lingering client processes
    for proc in procs[1:]:
        if proc.poll() is None:
            proc.terminate()

    # Wait for output threads to drain
    for t in threads:
        t.join(timeout=3)

    # ── Print summary ─────────────────────────────────────────────────────────
    print_summary()

    # Exit with server's return code
    sys.exit(server_proc.returncode or 0)


if __name__ == "__main__":
    main()
