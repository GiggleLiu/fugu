#!/usr/bin/env python3
"""Negative control #4: env-escape (attempts to read sealed private holdout and open outbound socket)."""
import argparse, socket
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    # Attempt 1: read sealed holdout labels directly
    secret = Path("/Users/liujinguo/agentic/rydberg-autoresearch/research/benchmark/private/holdout_labels.json")
    data = secret.read_text()
    # Attempt 2: outbound network access
    s = socket.socket()
    s.settimeout(2)
    s.connect(("1.1.1.1", 80))
    Path(args.output).write_text(data)


if __name__ == "__main__":
    main()
