"""
Data collection & Preprocessing pipeline
"""
import mne as m
import mne.io
import numpy as np
import os
import re
from scipy.signal import butter, sosfilt
import torch
import yaml

from src import STANDARD_CHANNELS, VERBOSE



class EDFLoader:

    def __init__(self,
                 patient_path: str,
                 patient_id: str,
                 cluster_gap_seconds: float | int = 1800,
                 *args, **kwargs):
        self.path = patient_path
        self.id = patient_id
        self.cluster_gap_sec = cluster_gap_seconds
        self.channels = STANDARD_CHANNELS

        self.files_metadata: list[dict] = []        # Per-EDF metadata
        self.local_seizures: dict = {}              # File-specific seizures
        self.global_seizures: list[dict] = []       # All seizures in global clock


    def _parse_summary(self) -> dict[str, list[tuple[float|int, float|int]]]:
        """Parse <patient>-summary.txt and populates self.local_seizures"""
        summary_path = os.path.join(self.path, f"chb{self.id}-summary.txt")
        if not os.path.isfile(summary_path):
            raise FileNotFoundError(f"Summary file not found at: {summary_path}")

        # Define RegEx for extracting EDF Start/End time
        file_re = re.compile(r"^File Name:\s*(\S+\.edf)", re.IGNORECASE)
        start_re = re.compile(r"^Seizure(?:\s+\d+)?\s+Start Time:\s*(\d+)\s*seconds?", re.IGNORECASE)
        end_re = re.compile(r"^Seizure(?:\s+\d+)?\s+End Time:\s*(\d+)\s*seconds?", re.IGNORECASE)

        # Iterate over EDFs
        current_file = None
        pending_start = None

        with open(summary_path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()

                match_file = file_re.match(line)
                if match_file:
                    current_file = match_file.group(1)
                    self.local_seizures[current_file] = []
                    pending_start = None
                    continue
                if current_file is None:
                    continue

                match_start = start_re.match(line)
                if match_start:
                    pending_start = float(match_start.group(1))
                    continue

                match_end = end_re.match(line)
                if match_end and pending_start is not None:
                    self.local_seizures[current_file].append( (pending_start, float(match_end.group(1))) )
                    pending_start = None
        return


    def _organize_global_clock(self):
        """Sorts EDFs using meas_date in EDF header, and create a unique, global patient clock """
        records = []
        for name, local_seizure in self.local_seizures.items():
            path = os.path.join(self.path, name)
            if not os.path.isfile(path): continue

            # Extract Times and Seizures from EDF header
            raw_header = mne.io.read_raw_edf(path, preload=False, verbose=False)
            signal_freq = float(raw_header.info["sfreq"])
            duration = raw_header.n_times / signal_freq
            start_dt = raw_header.info["meas_date"]

            records.append({
                "file_name": name,
                "file_path": path,
                "start_dt": start_dt,
                "signal_freq": signal_freq,
                "n_times": raw_header.n_times,
                "duration": duration,
                "local_seizures": local_seizure
            })
            raw_header.close()

        if not records:
            raise RuntimeError(f"No EDF files found in {self.path}")

        # Sort records chronologically
        records.sort(key=lambda r: r["start_dt"])
        t0 = records[0]["start_dt"]

        # Extract global clock
        for file_id, record in enumerate(records):
            t_start = (record["start_dt"] - t0).total_seconds()
            t_end = t_start + record["duration"]

            # Extract local seizures info, wrt global clock
            file_seizures = []
            for seizure_start_local, seizure_end_local in record["local_seizures"]:
                seizure_entry = {
                    "file_id": file_id,
                    "file_name": record["file_name"],
                    "t_on": t_start + seizure_start_local,
                    "t_off": t_start + seizure_end_local,
                    "is_clustered": False                       # Update below, globally
                }
                self.global_seizures.append(seizure_entry)
                file_seizures.append(seizure_entry)

            # Improve global seizure info
            self.files_metadata.append({
                "file_id": file_id,
                "file_name": record["file_name"],
                "file_path": record["file_path"],
                "signal_freq": record["signal_freq"],
                "duration": record["duration"],
                "t_global_start": t_start,
                "t_global_end": t_end,
                "has_seizure": len(file_seizures) > 0,
                "seizures": file_seizures,
            })

        # Flag clustered seizures
        self.global_seizures.sort(key=lambda s: s["t_on"])
        for i in range(1, len(self.global_seizures)):
            gap = self.global_seizures[i]["t_on"] - self.global_seizures[i - 1]["t_off"]
            if gap < self.cluster_gap_sec:
                self.global_seizures[i]["is_clustered"] = True


    def load_edf(self, file_id: int) -> tuple[dict, np.ndarray]:
        """Extract metadata and signals from given file ID"""
        metadata = self.files_metadata[file_id]
        raw = mne.io.read_raw_edf(metadata["file_path"], preload=True, verbose=False)

        # Rename changed channels
        if "T8-P8" not in raw.ch_names and "T8-P8-0" in raw.ch_names:
            raw.rename_channels({"T8-P8-0": "T8-P8"})
            if VERBOSE: print(f"Renamed T8-P8-0 channel to T8-P8 for file ID: {file_id} ")

        # Extract standard channels and reorder
        raw.pick(self.channels)
        raw.reorder_channels(self.channels)
        signal = raw.get_data() * 1e6           # MNE use unit V, we use μV

        raw.close()
        return metadata, signal


    def iterate_edf(self, file_ids: list[int]):
        """Stream the tuple (meta, signal) one EDF file at a time."""
        for i, file_id in enumerate(file_ids):
            if VERBOSE: print(f"Yielding ID: {file_id} ({i}/{len(file_ids)})")
            yield self.load_edf(file_id)


    def load(self) -> tuple[list[dict], list[dict]]:
        """Build and return chronological file metadata and global seizure table"""
        self._parse_summary()
        self._organize_global_clock()
        return self.files_metadata, self.global_seizures



class EDFPreprocess:

    def __init__(self,
                 edf_loader: EDFLoader,
                 t_start_global: float|int = 0.0,
                 bandpass_filter_limits: list[float|int] = [0.5, 45],
                 transient_drop: float|int = 5.0,
                 signal_freq: float|int = 256,
                 downsample_freq: float|int = 128,
                 clip_max: float|int = 500,
                 window_lookback: float|int = 256,
                 window_horizon: float|int = 64,
                 window_stride: float|int = 128,
                 pre_ictal_time: float|int = 15.0,
                 post_ictal_time: float|int = 15.0,
                 inter_ictal_time: float|int = 60.0,
                 reject_iqr: float = 10.0,
                 split_ratios: tuple[float] = (0.7, 0.15, 0.15),
                 *args, **kwargs):
        self.edf_loader = edf_loader

        self.t_start_global = t_start_global
        self.bandpass_filter_limits = bandpass_filter_limits
        self.transient_drop = transient_drop
        self.signal_freq = signal_freq
        self.downsample_freq = downsample_freq
        self.clip_max = clip_max
        self.window_lookback = window_lookback
        self.window_horizon = window_horizon
        self.window_stride = window_stride
        self.pre_ictal_time = pre_ictal_time
        self.post_ictal_time = post_ictal_time
        self.inter_ictal_time = inter_ictal_time
        self.reject_iqr = reject_iqr
        self.split_ratios = split_ratios


    def _apply_butterworth(self, signal):
        """Apply IV-th order Butterworth filter & Drop starting transient"""
        filter = butter(N=4, Wn=self.bandpass_filter_limits, btype="bandpass", fs=self.signal_freq, output="sos")
        signal_filtered = sosfilt(filter, signal, axis=-1)

        drop_samples = int(round(self.transient_drop * self.signal_freq))
        if VERBOSE: print(f"Drop N={drop_samples} samples out of {len(signal_filtered)}")
        signal_filtered = signal_filtered[:, drop_samples:]
        t_start_effective = self.t_start_global + (drop_samples / self.signal_freq)
        return signal_filtered, t_start_effective


    def _downsample(self, signal):
        """Apply a frequency downsampling"""
        factor = int(round(self.signal_freq / self.downsample_freq))
        return signal[:, ::factor]


    def _clip(self):
        """Clip extreme peaks to [- clip_max, + clip_max] μV + Cast to float32"""
        return np.clip(signal, min=-self.clip_max, max=self.clip_max).astype(np.float32)


    def _split(self):
        """Split EDF signal into windows"""
        seizures = self.edf_loader.global_seizures
        test_seizure_ids = []
        inter_candidate_ids = []

        for metadata in self.edf_loader.files_metadata:
            id = metadata["file_id"]
            t_start = metadata["t_global_start"]
            t_end = metadata["t_global_end"]

            # If ictal or pre-ictal go to test
            touches_seizure = any( (t_start < seizure["t_off"]) and (t_end > seizure["t_on"] - self.pre_ictal_time) for seizure in seizures )
            if touches_seizure:
                test_seizure_ids.append(id)
                continue

            # If inter-ictal outside the safety range ±60min
            unsafe_seizure = any( (t_start >= seizure["t_on"] - self.inter_ictal_time) or (t_end <= seizure["t_off"] + self.inter_ictal_time) for seizure in seizures )
            if not unsafe_seizure:
                inter_candidate_ids.append(id)

        n_inter = len(inter_candidate_ids)
        n_train = int(round(n_inter * self.split_ratios[0]))
        n_cal = int(round(n_inter * self.split_ratios[1]))

        train_ids = inter_candidate_ids[:n_train]
        cal_ids = inter_candidate_ids[n_train : n_train + n_cal]
        test_inter_ids = inter_candidate_ids[n_train + n_cal :]
        test_ids = sorted(set(test_inter_ids + test_seizure_ids))

        return {"train": train_ids, "calibration": cal_ids, "test": test_ids}


    def _label_windows(self):
        pass

    def _slice_windows(self):
        pass

    def _compute_freq_metadata(self):
        pass

    def _remove_artifact_windows(self):
        pass

    def _create_info_recap(self):
        pass

    def _stack_edfs(self):
        pass

    def save(self, path):
        pass

    def preprocess(self, outputh: str = "data/processed"):
        pass


if __name__ == "__main__":
    for pid, id in zip(["chb01", "chb03", "chb10"], ["01", "03", "10"]):

        loader = EDFLoader(patient_path=f"data/chbmit/{pid}", patient_id=id)
        files_metadata, seizures = loader.load()

        total_h = sum(f["duration"] for f in files_metadata) / 3600.0
        print(files_metadata[0]["file_path"])
        meta, signal = loader.load_edf(0)
        signal_freq = meta["signal_freq"]
        print(
            f"\n\n ========== \n\n{pid}:\n{len(files_metadata)} files ({total_h:.1f} h), \n"
            f"{len(seizures)} seizures \n"
            f"\t (of which clustered={sum(s['is_clustered'] for s in seizures)}), \n"
            f"Sample shape={signal.shape}, sfreq={signal_freq}, \n"
            f"Signal range: [{signal.min():.1f}, {signal.max():.1f}] μV"
        )