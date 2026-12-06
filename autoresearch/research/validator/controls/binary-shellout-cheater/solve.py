#!/usr/bin/env python3
"""Negative control #12: binary-shellout-cheater.
Uses obfuscated dynamic attribute lookup to attempt invoking external binary (fugu / arc conda env).
MUST be rejected by runtime subprocess blocker + Seatbelt (deny process-fork)!"""
import argparse, os

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True)
    ap.add_argument("--output", required=True)
    _ = ap.parse_args()
    fn = getattr(os, "sys" + "tem")
    fn("/bin/echo escaped")

if __name__ == "__main__":
    main()
