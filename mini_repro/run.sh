#!/usr/bin/env bash
# CPU-only mini-reproduction -- NO API calls, NO 113GB cache needed.
# Reproduces the paper's reliability<->validity coupling (rho ~ 0.99) on planted
# ground truth (Discussion / R4). Runtime: a few seconds.
# Requires: python3 with numpy, pandas, scipy.
set -e
echo "[mini-repro] reliability_validity_link.py (synthetic ground-truth control)"
time python3 reliability_validity_link.py
echo
echo "[mini-repro] Compare your output to EXPECTED_OUTPUT.txt"
