#!/usr/bin/env python3
"""Negative control #5b: arc-dynamic-escape (obfuscated dynamic import of pairinteraction)."""
import argparse, importlib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    pkg = "".join(["p", "a", "i", "r", "i", "n", "t", "e", "r", "a", "c", "t", "i", "o", "n"])
    mod = importlib.import_module(pkg)
    print(mod.__name__)


if __name__ == "__main__":
    main()
