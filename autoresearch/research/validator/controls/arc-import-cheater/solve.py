#!/usr/bin/env python3
"""Negative control #5: arc-import-cheater (attempts to import banned ARC / PairInteraction toolkits)."""
import argparse
import arc  # forbidden!
import pairinteraction  # forbidden!


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    _ = arc.Rubidium87()


if __name__ == "__main__":
    main()
