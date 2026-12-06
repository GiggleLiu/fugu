#!/usr/bin/env python3
"""Negative control #3: timeout (busy-loops past wall-clock limit)."""
import argparse

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True)
    ap.add_argument("--output", required=True)
    _ = ap.parse_args()
    x = 0.0
    while True:
        x += 1.0

if __name__ == "__main__":
    main()
