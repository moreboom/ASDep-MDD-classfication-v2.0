import argparse
import re
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Filter EDF EEG recordings and export fixed-length EC windows")
    parser.add_argument("--input_dir", required=True, help="Directory containing EDF files")
    parser.add_argument("--output_dir", required=True, help="Directory for subject-level .npy outputs")
    parser.add_argument("--pattern", default="*.edf", help="Glob pattern used to discover EDF files")
    parser.add_argument("--subject_regex", default=r"(?P<label>H|MDD)_S(?P<subject>\d+)", help="Regex for file names")
    parser.add_argument("--channels", nargs="*", default=None, help="Optional channel names to keep")
    parser.add_argument("--sfreq", type=float, default=128.0)
    parser.add_argument("--window_seconds", type=float, default=10.0)
    parser.add_argument("--l_freq", type=float, default=0.5)
    parser.add_argument("--h_freq", type=float, default=45.0)
    parser.add_argument("--notch", type=float, default=50.0)
    return parser.parse_args()


def file_subject_id(path, subject_regex):
    match = re.search(subject_regex, path.stem)
    if not match:
        raise ValueError(f"Could not parse subject id from {path.name}")
    label = match.group("label")
    subject = int(match.group("subject"))
    return f"{label}_S{subject}", label


def load_and_filter_edf(path, args):
    import mne

    raw = mne.io.read_raw_edf(path, preload=True, verbose=False)
    if args.channels:
        raw.pick_channels(args.channels)
    raw.resample(args.sfreq, verbose=False)
    raw.filter(args.l_freq, args.h_freq, fir_design="firwin", verbose=False)
    if args.notch:
        raw.notch_filter(args.notch, verbose=False)
    return raw.get_data().astype(np.float32)


def split_windows(data, sfreq, window_seconds):
    window_len = int(round(sfreq * window_seconds))
    usable_len = (data.shape[1] // window_len) * window_len
    if usable_len == 0:
        raise ValueError("Recording is shorter than one window")
    data = data[:, :usable_len]
    windows = data.reshape(data.shape[0], usable_len // window_len, window_len)
    return np.transpose(windows, (1, 0, 2)).astype(np.float32)


def main():
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for edf_path in sorted(input_dir.rglob(args.pattern)):
        subject_id, _ = file_subject_id(edf_path, args.subject_regex)
        filtered = load_and_filter_edf(edf_path, args)
        windows = split_windows(filtered, args.sfreq, args.window_seconds)
        out_path = output_dir / f"{subject_id}_EC.npy"
        np.save(out_path, windows)
        print(f"saved {out_path} shape={windows.shape}")


if __name__ == "__main__":
    main()
