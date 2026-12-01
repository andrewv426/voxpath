#!/usr/bin/env python3
"""Compare the C++ extractor and Praat on the same synthetic vowels."""
import argparse
import itertools
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import parselmouth
from parselmouth.praat import call

ROOT = Path(__file__).resolve().parent.parent

# UCI column -> label in Praat's voice report (value, unit scale to UCI units)
PRAAT_REPORT = {
    "MDVP:Jitter(%)": ("Jitter (local)", 0.01),
    "MDVP:RAP": ("Jitter (rap)", 0.01),
    "MDVP:PPQ": ("Jitter (ppq5)", 0.01),
    "MDVP:Shimmer": ("Shimmer (local)", 0.01),
    "MDVP:Shimmer(dB)": ("Shimmer (local, dB)", 1.0),
    "Shimmer:APQ3": ("Shimmer (apq3)", 0.01),
    "Shimmer:APQ5": ("Shimmer (apq5)", 0.01),
    "MDVP:APQ": ("Shimmer (apq11)", 0.01),
    "NHR": ("Mean noise-to-harmonics ratio", 1.0),
    "HNR": ("Mean harmonics-to-noise ratio", 1.0),
}


def praat_voice_report(path: Path) -> dict:
    snd = parselmouth.Sound(str(path))
    pitch = call(snd, "To Pitch", 0.0, 75, 600)
    pulses = call([snd, pitch], "To PointProcess (cc)")
    report = call([snd, pitch, pulses], "Voice report", 0, 0, 75, 600, 1.3, 1.6, 0.03, 0.45)
    values = {}
    for column, (label, scale) in PRAAT_REPORT.items():
        match = re.search(re.escape(label) + r":\s*([-\d.E]+)", report)
        values[column] = float(match.group(1)) * scale if match else float("nan")
    mean_pitch = re.search(r"Mean pitch:\s*([-\d.E]+)", report)
    values["f0_mean_hz"] = float(mean_pitch.group(1)) if mean_pitch else float("nan")
    return values


def run_json(cmd: list) -> dict:
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    return json.loads(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", default=str(ROOT / "build" / "VoxPathOffline"))
    parser.add_argument("--out", default=str(ROOT / "results" / "extractor_parity.json"))
    args = parser.parse_args()

    # Regular: Gaussian jitter and shimmer. Irregular: occasional 1.45x cycles and/or a 200 ms voice break,
    # which exercise Praat's period-factor rules and the pulse search near stretch edges.
    regular = [("regular", f0, j, s, h, 0.0, 0.0) for f0, j, s, h in
               itertools.product([110.0, 210.0], [0.3, 1.0, 2.0], [2.0, 6.0], [200.0, 25.0, 15.0])]
    irregular = [("irregular", f0, 1.0, 4.0, h, glitch, gap) for f0, (glitch, gap), h in
                 itertools.product([110.0, 210.0], [(0.05, 0.0), (0.15, 0.0), (0.0, 0.2), (0.1, 0.2)], [200.0, 20.0])]
    cases = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, (group, f0, jitter, shimmer, hnr, glitch, gap) in enumerate(regular + irregular):
            wav = Path(tmp) / f"case{i:02d}.wav"
            truth = run_json([args.bin, "synth", "--out", str(wav), "--f0", str(f0), "--jitter", str(jitter),
                              "--shimmer", str(shimmer), "--hnr", str(hnr), "--glitch", str(glitch),
                              "--gap", str(gap), "--dur", "3", "--seed", str(100 + i)])
            ours = run_json([args.bin, "analyze", str(wav), "--json"])
            praat = praat_voice_report(wav)
            cases.append({
                "group": group,
                "spec": {"f0_hz": f0, "jitter_pct_sd": jitter, "shimmer_pct_sd": shimmer,
                         "hnr_db": None if hnr >= 100 else hnr, "glitch_prob": glitch, "gap_sec": gap},
                "source_truth": {"jitter_local": truth["true_jitter_local"],
                                 "shimmer_local": truth["true_shimmer_local"]},
                "voxpath": {**ours["features"], "f0_mean_hz": ours["f0_mean_hz"], "valid": ours["valid"]},
                "praat": praat,
            })

    summary = {}
    for group in ("regular", "irregular"):
        subset = [c for c in cases if c["group"] == group]
        summary[group] = {"n_cases": len(subset)}
        for column in PRAAT_REPORT:
            ours = np.array([c["voxpath"][column] for c in subset])
            ref = np.array([c["praat"][column] for c in subset])
            if column == "HNR":
                err = np.abs(ours - ref)  # dB: absolute difference
                stats = {"median_abs_diff_db": float(np.median(err)), "max_abs_diff_db": float(np.max(err))}
            else:
                rel = np.abs(ours - ref) / np.abs(ref)
                stats = {"median_rel_err": float(np.median(rel)), "max_rel_err": float(np.max(rel))}
            stats["pearson_r"] = float(np.corrcoef(ours, ref)[0, 1])
            summary[group][column] = stats

        print(f"\n{group}: {len(subset)} synthetic vowels, VoxPath C++ vs Praat voice report")
        print(f"{'feature':18s} {'median err':>11s} {'max err':>9s} {'pearson r':>10s}")
        for column in PRAAT_REPORT:
            s = summary[group][column]
            if column == "HNR":
                print(f"{column:18s} {s['median_abs_diff_db']:8.2f} dB {s['max_abs_diff_db']:6.2f} dB {s['pearson_r']:10.4f}")
            else:
                print(f"{column:18s} {100 * s['median_rel_err']:10.2f}% {100 * s['max_rel_err']:8.2f}% {s['pearson_r']:10.4f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "description": "VoxPath C++ extractor vs Praat (parselmouth) voice report on synthetic sustained vowels. "
                       "Relative errors are |voxpath - praat| / |praat|; HNR differences are in dB.",
        "praat_version": parselmouth.PRAAT_VERSION,
        "praat_settings": {"pitch": "To Pitch (ac) 0, 75, 600", "pulses": "To PointProcess (cc)",
                           "voice_report": [0, 0, 75, 600, 1.3, 1.6, 0.03, 0.45]},
        "summary": summary,
        "cases": cases,
    }, indent=2))
    print(f"wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
