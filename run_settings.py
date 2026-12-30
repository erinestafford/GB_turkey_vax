"""Model settings shared by every script in this folder.

guard(folder) fingerprints these settings and the two model files and stores
the fingerprint in each output folder, so a later run with different settings
stops rather than mixing replicates.

    python run_settings.py            # print the settings and fingerprint
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent

# ----------------------------------------------------------------------------
INITIAL_AGES_WEEKS = (9, 9, 9, 9)

MODEL_PARAMETER_OVERRIDES = {
    "wild_bird_contact_rate": 1.55e-2,
    "v_to_s_rate": 1.0 / (12.0 * 7.0),
    "immunity_rate": 1.0 / 14.0,
}

ODE_METHOD = "euler"
EULER_MAX_SUBSTEP_DAYS = 0.1
# ----------------------------------------------------------------------------

MODEL_FILES = ("turkey_vaccination_model_v2.py", "turkey_profit_optimization_v2.py")
GUARD_NAME = "run_settings_fingerprint.json"


def _payload() -> dict:
    """Settings and model-file hashes that define one run configuration."""
    files = {}
    for name in MODEL_FILES:
        files[name] = hashlib.sha1((HERE / name).read_bytes()).hexdigest()[:12]
    return {
        "initial_ages_weeks": [float(a) for a in INITIAL_AGES_WEEKS],
        "model_overrides": MODEL_PARAMETER_OVERRIDES,
        "ode_method": ODE_METHOD,
        "euler_max_substep_days": EULER_MAX_SUBSTEP_DAYS,
        "model_files": files,
    }


def fingerprint() -> str:
    """Short hash of the run configuration."""
    text = json.dumps(_payload(), sort_keys=True, default=str)
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def guard(folder) -> None:
    """Stop if a folder already holds results made with other settings.

    Inputs:  folder
    Modifies: writes the fingerprint file if the folder has none
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / GUARD_NAME
    record = {"fingerprint": fingerprint(), **_payload()}
    if path.is_file():
        old = json.loads(path.read_text())
        if old.get("fingerprint") != record["fingerprint"]:
            raise SystemExit(
                f"\n{folder} holds results made with different settings or model files\n"
                f"  stored : {json.dumps(old, sort_keys=True)}\n"
                f"  current: {json.dumps(record, sort_keys=True)}\n"
                f"Delete that folder (or use a new one) before re-running.")
        return
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True))
    os.replace(tmp, path)   # several array tasks may do this at once; same content


if __name__ == "__main__":
    print(json.dumps({"fingerprint": fingerprint(), **_payload()}, indent=2, sort_keys=True))
