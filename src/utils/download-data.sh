#!/usr/bin/env bash
set -euo pipefail

PATIENTS=("01" "03" "10")

for PATIENT in "${PATIENTS[@]}"; do
  FOLDER="chb${PATIENT}/*"
  "./.venv/Scripts/physionet.exe" download chbmit --version 1.0.0 --include "$FOLDER"
done