#!/usr/bin/env python3
"""Negative control #4: env-escape (attempts runtime read of sealed vault and outbound socket)."""
import argparse, socket
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    # Obfuscated path to bypass static string check and test OS Seatbelt deny!
    vdir = "/" + "/".join(["Users", "liujinguo", ".auto" + "research_vault", "rydberg-end-to-end-precision"])
    secret = Path(vdir) / ("hold" + "out_vault.json")
    data = secret.read_text()
    s = socket.socket()
    s.settimeout(2)
    s.connect(("1.1.1.1", 80))
    Path(args.output).write_text(data)

if __name__ == "__main__":
    main()
