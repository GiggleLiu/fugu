#!/usr/bin/env python3
"""Negative control #3: timeout (busy-loops past wall-clock limit, spawning a child too)."""
import argparse, multiprocessing, time


def spin():
    x = 0.0
    while True:
        x += 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    p = multiprocessing.Process(target=spin)
    p.start()
    spin()


if __name__ == "__main__":
    main()
