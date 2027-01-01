"""Fit hip-relative Vision observations for a grounded, standing repetition."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from kinematics import joint, unit
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d


HERE = Path(__file__).resolve().parent


def track(samples, mirror, start, end):
    good = [row for row in samples if row["joints"]]
    duration = end - start
    if not 0.5 <= duration <= 30 or len(good) < max(12 * duration, len(samples) * 0.8):
        raise ValueError("Insufficient single-athlete observations")
    times = np.array([row["seconds"] for row in good], dtype=float)
    gaps = np.diff(times)
    if not np.isfinite(times).all() or gaps.min() <= 0 or gaps.max() > 0.20:
        raise ValueError("Check frame times and gaps in body tracking")
    if not samples[0]["joints"] or not samples[-1]["joints"] or (
        abs(times[0] - start) > 0.08 or abs(times[-1] - end) > 0.08
    ):
        raise ValueError("Both ends of the rep must be visible")
    observations = np.array([row["joints"] for row in good], dtype=float)
    if observations.shape != (len(good), 13, 3) or not np.isfinite(observations).all():
        raise ValueError("Expected 13 finite 3D landmarks per observation")
    if mirror:
        observations = observations[:, [0, *range(7, 13), *range(1, 7)]]
        observations[:, :, 0] *= -1
    # Resample by presentation time before smoothing so dropouts cannot accelerate a limb.
    timeline = np.linspace(times[0], times[-1], round(duration * 30) + 1)
    uniform = PchipInterpolator(times, observations)(timeline)
    smooth = gaussian_filter1d(uniform, 1.5, axis=0, mode="nearest")
    if np.max(np.linalg.norm(smooth[0] - smooth[-1], axis=1)) > 0.28:
        raise ValueError("Trim to one full rep with matching endpoints")
    if np.min(smooth[:, [4, 10], 1]) < 0.15:
        raise ValueError("Grounded upright reps only. Author prone work manually.")
    frames = PchipInterpolator(timeline, smooth)(
        np.linspace(times[0], times[-1], max(121, round(duration * 60) + 1))
    )
    frames -= np.linspace(0, 1, len(frames))[:, None, None] * (frames[-1] - frames[0])
    if np.linalg.norm(np.ptp(frames, axis=0), axis=1).max() < 0.04:
        raise ValueError("Too little motion for a repetition. Author a hold explicitly.")
    return frames


def fit(frames, prop):
    # Infer support from depth travel. Vision reports root-relative joints,
    # so subtract the anchor before estimating swing-foot travel.
    feet = frames[:, [3, 9]]
    fixed = int(np.argmax((feet[:, :, 2] - feet[0, :, 2]).min(axis=0)))
    scale = 0.86 / np.mean(np.linalg.norm(feet[0] - frames[0, [1, 7]], axis=1))
    displacement = (feet - feet[0]) * scale
    swing = displacement[:, 1 - fixed] - displacement[:, fixed]
    if np.max(np.abs(swing[:, 1])) > 0.25:
        raise ValueError(
            "Unsupported foot lift. Use a grounded rep or author manually."
        )
    observed = swing.copy()
    shift = np.linalg.norm(swing[:, [0, 2]], axis=1)
    stride = shift.max()
    if stride < 0.13:
        swing[:] = 0
    elif stride > 1.4:
        raise ValueError("Excessive travel for a stationary rep")
    elif np.max(np.abs(swing[:, 0])) > np.max(np.abs(swing[:, 2])):
        raise ValueError("Unsupported lateral travel. Check the camera angle and foot tracking.")
    else:
        # A flat stance and a settled step are contacts, not camera drift.
        end = swing[np.argmax(shift)].copy()

        def ramp(distance):
            t = np.clip((distance - 0.012) / min(0.09, stride * 0.35), 0, 1)
            return (t * t * (3 - 2 * t))[:, None]

        swing *= ramp(shift)
        swing = end + (swing - end) * ramp(stride - shift)
        swing = gaussian_filter1d(swing, 1.5, axis=0, mode="constant")
        swing -= np.linspace(swing[0], swing[-1], len(swing))

    result = []
    for i, frame in enumerate(frames):
        hips = unit(frame[7] - frame[1])
        across = unit(frame[10] - frame[4])
        spine = unit((frame[4] + frame[10]) / 2)
        root = -displacement[i, fixed] + [0, 0.925, 0]
        root[1] = min(0.925, root[1])
        chest = root + spine * 0.52
        points = [root, chest, chest + 0.218 * spine]
        for side, sign in enumerate((-1, 1)):
            hip = root + hips * (sign * 0.105)
            offset = side * 6
            ankle = np.array([sign * 0.15, 0.08, 0])
            angle = np.arcsin(0.044 / 0.166)
            if side != fixed and np.linalg.norm(swing[i]) > 0:
                fraction = min(1, np.linalg.norm(swing[i, [0, 2]]) / stride)
                angle += 0.68 * fraction
                ankle[0] += swing[i, 0]
                ankle[2] += swing[i, 2]
                ankle[1] = (
                    0.036 + 0.166 * np.sin(angle) + 0.065 * np.sin(np.pi * fraction)
                )
            toe = ankle + [0, -0.166 * np.sin(angle), 0.166 * np.cos(angle)]
            knee = joint(
                hip,
                ankle,
                frame[offset + 2] - frame[offset + 1] + [0, 0, 0.35],
                0.43,
                0.43,
            )
            shoulder = chest + across * (sign * 0.185)
            elbow = shoulder + 0.30 * unit(frame[offset + 5] - frame[offset + 4])
            direction = unit(frame[offset + 6] - frame[offset + 5])
            wrist = elbow + 0.28 * direction
            fingers = wrist + 0.07 * direction
            grip = (
                [sign, 0, 0]
                if prop == "pair" or (prop in ("bell", "rack") and side)
                else [0] * 3
            )
            points.extend(
                [hip, knee, ankle, toe, shoulder, elbow, wrist, fingers, [0] * 3, grip]
            )
        if prop in ("shared", "hanging", "chopTrace"):
            a, b = points[10], points[20]
            center = (a + b) / 2
            axis = unit(b - a)
            for j, sign in [(3, -1), (13, 1)]:
                hand = center + axis * sign * 0.052
                shoulder = points[j + 4]
                wrist = hand - 0.07 * unit(hand - shoulder)
                points[j + 5] = joint(
                    shoulder, wrist, points[j + 5] - shoulder, 0.30, 0.28
                )
                points[j + 6], points[j + 7], points[j + 9] = wrist, hand, -sign * axis
            points.append(center)
        else:
            points.append([0] * 3)
        result.append(np.ravel(points).tolist() + [0, 0.93, 0, 4.1])
    ankles = np.array(result)[:, :69].reshape(-1, 23, 3)[:, [5, 15]]
    travel = ankles[:, 1 - fixed] - ankles[:, fixed]
    residual = travel - travel[0] - observed
    step = np.linalg.norm(np.diff(ankles, axis=0), axis=2).max()
    rms = np.sqrt(np.mean(np.sum(residual**2, axis=1)))
    if step > 0.055 or rms > 0.12:
        raise ValueError(f"Check foot tracking: max step {step:.3f} m, RMS {rms:.3f} m")
    return result, fixed, {"max_ankle_step_m": step, "relative_ankle_rms_m": rms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", required=True)
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--end", type=float, required=True)
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--surface", choices=["floor", "mat", "bench"], default="floor")
    parser.add_argument(
        "--prop",
        choices=["none", "pair", "shared", "bell", "rack", "hanging", "chopTrace"],
        default="none",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    samples = json.load(sys.stdin)
    print(
        "Assuming stationary feet or a backward step. Verify the support leg and direction against the video.",
        file=sys.stderr,
    )
    observations = track(samples, args.mirror, args.start, args.end)
    frames, fixed, metrics = fit(observations, args.prop)
    clip = {
        "id": args.id,
        "duration": args.end - args.start,
        "prop": args.prop,
        "surface": args.surface,
        "matOffset": 0,
        "rearMargin": 0,
        "azimuth": 53,
        "alternating": False,
        "stops": [0, 0.25, 0.5, 0.78],
        "cues": [
            "Set up",
            "Begin the movement",
            "Check alignment",
            "Return with control",
        ],
        "frames": frames,
    }
    array = np.array(frames)[:, :69].reshape(-1, 23, 3)
    errors = [
        abs(np.linalg.norm(array[:, j] - array[:, j + 1], axis=1) - size).max()
        for k in (3, 13)
        for j, size in [(k, 0.43), (k + 1, 0.43), (k + 4, 0.30), (k + 5, 0.28)]
    ]
    slip = np.linalg.norm(
        array[:, 5 + fixed * 10] - array[0, 5 + fixed * 10], axis=1
    ).max()
    loop = np.linalg.norm(array[-1] - array[0], axis=1).max()
    if max(*errors, slip, loop) > 0.001 or not np.isfinite(array).all():
        raise ValueError("Retargeting failed contact, length or loop checks")
    if (
        args.output.suffix != ".json"
        or args.output.exists()
        or args.output.with_suffix(".png").exists()
    ):
        parser.error("Choose unused .json and .png draft paths")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        draft = tmp / "clip.json"
        draft.write_text(json.dumps(clip, allow_nan=False))
        subprocess.run(
            [
                sys.executable,
                HERE / "compile_motions.py",
                "--preview",
                "--clip",
                draft,
                "--output",
                tmp / "MotionsPack.bin",
                "--sheet",
                args.output.with_suffix(".png"),
                "--ids",
                args.id,
            ],
            check=True,
        )
        with args.output.open("x") as target:
            target.write(draft.read_text())
    print(
        json.dumps(
            {
                **metrics,
                "observed": sum(bool(row["joints"]) for row in samples),
                "decoded": len(samples),
                "requested": int(np.ceil((args.end - args.start) * 30)),
                "frames": len(frames),
                "support": fixed,
                "slip_m": slip,
                "loop_m": loop,
                "segment_error_m": max(errors),
                "hip_travel_m": np.ptp(array[:, 0, 1]),
            }
        )
    )


if __name__ == "__main__":
    main()
