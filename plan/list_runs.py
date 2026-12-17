#!/usr/bin/env python
"""List the training runs under an outputs folder. Reads only; needs nothing but Python.

  python plan/list_runs.py ~/dev/lerobot/outputs              every run: settings, checkpoints, evaluations
  python plan/list_runs.py ~/dev/lerobot/outputs --find-copies   also find which checkpoints the laptop's
                                                              copies are (hashes about 12 GB)

Prints Markdown. Covers Phase A, items 3 to 5, and tells whether the delay test has the checkpoints it needs.
"""

import argparse
import hashlib
import json
from pathlib import Path

ADAPTER = "adapter_model.safetensors"
SPATIAL = "libspatial_smolvla_lora_"
FEDERATED = f"{SPATIAL}taskdisjoint_5c_r200_ls250_bs64_uni_clients/fed-lora-taskdisjoint-s1000-p1"
CENTRALIZED = f"{SPATIAL}pooled_r200x250x5_bs64_clients/cen-lora-s1000"
# The delay test needs one checkpoint of each run per 20 rounds (25,000 centralized steps).
NEEDED = {FEDERATED: range(20, 201, 20), CENTRALIZED: range(25_000, 250_001, 25_000)}
# md5 of the adapters on the laptop, whose round or step was not recorded.
LAPTOP_COPIES = {
    "dd0237ff256edefdb2b1be13b8a43d5e": "libspatial_fed_s1000",
    "c52dcb21bf0a7885c1cd1bb1b9d34b1f": "libspatial_fed_s1000_client3",
    "c8159382a5fae7d7e2a0a197b970c5a0": "libspatial_fed_s1000_client4",
    "c6d434b046e0ea090b274fa0694a4cb9": "libspatial_cen_s1000",
}


def read(path: Path) -> dict:
    """A JSON file, or an empty dict when it is missing or broken."""
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def saved_models(folder: Path) -> list[int]:
    """Rounds or steps under `folder` whose model weights are there."""
    found = []
    for d in folder.glob("[0-9]*") if folder.is_dir() else []:
        weights = [d / "pretrained_model" / n for n in (ADAPTER, "model.safetensors")]
        if d.name.isdigit() and any(w.is_file() and w.stat().st_size for w in weights):
            found.append(int(d.name))
    return sorted(found)


def describe(train: Path) -> list[str]:
    """Settings and contents of one training folder, as Markdown list items."""
    steps = saved_models(train / "checkpoints")
    configs = sorted((train / "checkpoints").glob("[0-9]*/pretrained_model/train_config.json"))
    config = read(configs[-1]) if configs else {}
    policy, dataset, fl = (config.get(k) or {} for k in ("policy", "dataset", "fl"))
    lines = [
        f"- pretrained_path: `{policy.get('pretrained_path')}`; type: {policy.get('type')}",
        f"- data: {dataset.get('repo_id')}, {len(dataset.get('episodes') or [])} episodes; seed {config.get('seed')}; "
        f"batch {config.get('batch_size')}",
        f"- federated: {fl.get('rounds')} rounds x {fl.get('local_steps')} local steps, weights {fl.get('client_weighting')}"
        if fl
        else f"- not federated: {config.get('steps')} steps",
        f"- checkpoints ({len(steps)}): {steps}",
        f"- complete: {(train / 'TRAINING_COMPLETE').exists()}",
    ]
    clients = {}
    for d in sorted((train / "client_checkpoints").glob("[0-9]*")):
        clients[int(d.name)] = sum((c / "pretrained_model" / ADAPTER).is_file() for c in d.glob("client_*"))
    if clients:
        lines.append(f"- client models per round: {clients}")
    for client in read(train / "manifest.json").get("clients", []):
        lines.append(f"- client {client['client_id']} holds {sorted(client['tasks'])}")
    for result in sorted(train.parent.glob("eval/round_*/result.json")):
        overall, protocol = read(result).get("overall", {}), read(result).get("protocol", {})
        n = overall.get("n_episodes", 0)
        wins = round(overall.get("success_rate", 0) * n / 100)
        per_task = protocol.get("n_episodes_per_task")
        lines.append(f"- evaluated {result.parent.name}: {wins}/{n} ({per_task} per task)")
    return lines


def main() -> int:
    """Print the report. Exit code 1 when a checkpoint the delay test needs is missing."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outputs", type=Path)
    ap.add_argument("--find-copies", action="store_true")
    args = ap.parse_args()
    root = args.outputs.expanduser()
    if not root.is_dir():
        raise SystemExit(f"{root} is not a folder")

    trains = sorted({p.parent for p in root.glob("**/checkpoints") if p.is_dir()})
    print(f"# Runs under {root}\n\n{len(trains)} training folders.")
    for train in trains:
        print(f"\n## {train.relative_to(root)}\n")
        print("\n".join(describe(train)))

    studies, missing_any = root / "vla_study" / "studies", False
    print("\n# Checkpoints the delay test needs\n")
    for run, needed in NEEDED.items():
        missing = sorted(set(needed) - set(saved_models(studies / run / "train" / "checkpoints")))
        missing_any |= bool(missing)
        print(f"- {run}: {'MISSING ' + str(missing) if missing else f'all {len(needed)} there'}")

    if args.find_copies:
        print("\n# Where the laptop's copies come from\n")
        found = {}
        for run in NEEDED:
            for path in sorted((studies / run / "train").rglob(ADAPTER)):
                with path.open("rb") as f:
                    digest = hashlib.file_digest(f, lambda: hashlib.md5(usedforsecurity=False)).hexdigest()
                found.setdefault(digest, []).append(str(path.relative_to(studies).parent.parent))
        for digest, name in LAPTOP_COPIES.items():
            print(f"- {name}: {', '.join(found.get(digest, [])) or 'NOT FOUND'}")
    return int(missing_any)


if __name__ == "__main__":
    raise SystemExit(main())
