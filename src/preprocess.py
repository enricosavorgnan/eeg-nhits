"""
Data collection & Preprocessing pipeline
"""
import mne
import numpy as np
import os
import re
from scipy.signal import butter, sosfilt
import torch
import yaml

from src import STANDARD_CHANNELS, LABELS, VERBOSE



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
                 bandpass_filter_limits: list[float|int] = [0.5, 45],
                 transient_drop: float|int = 5.0,
                 signal_freq: float|int = 256,
                 downsample_freq: float|int = 128,
                 clip_max: float|int = 500,
                 window_lookback: float|int = 256,
                 window_horizon: float|int = 64,
                 window_stride: float|int = 128,
                 pre_ictal_time: float|int = 900.0,
                 post_ictal_time: float|int = 900.0,
                 inter_ictal_time: float|int = 3600.0,
                 reject_iqr: float = 10.0,
                 split_ratios: tuple[float] = (0.7, 0.15, 0.15),
                 *args, **kwargs):
        self.edf_loader = edf_loader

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


    def _apply_butterworth(self, signal: np.ndarray, t_global_start: float|int):
        """Apply IV-th order Butterworth filter & Drop starting transient"""
        filter = butter(N=4, Wn=self.bandpass_filter_limits, btype="bandpass", fs=self.signal_freq, output="sos")
        signal_filtered = sosfilt(filter, signal, axis=-1)

        drop_samples = int(round(self.transient_drop * self.signal_freq))
        if VERBOSE: print(f"Drop N={drop_samples} samples out of {signal_filtered.shape[-1]}")
        signal_filtered = signal_filtered[:, drop_samples:]
        t_start_effective = t_global_start + (drop_samples / self.signal_freq)
        return signal_filtered, t_start_effective


    def _downsample(self, signal: np.ndarray):
        """Apply a frequency downsampling"""
        factor = int(round(self.signal_freq / self.downsample_freq))
        return signal[:, ::factor]


    def _clip(self, signal: np.ndarray):
        """Clip extreme peaks to [- clip_max, + clip_max] μV + Cast to float32"""
        return np.clip(signal, min=-self.clip_max, max=self.clip_max).astype(np.float32)


    def _split(self):
        """Identify train, calibration and test EDF chunks"""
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
            unsafe_seizure = any( (t_start >= seizure["t_on"] - self.inter_ictal_time) and (t_end <= seizure["t_off"] + self.inter_ictal_time) for seizure in seizures )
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


    def _slice_windows(self,
                       signal: np.ndarray,
                       t_effective_start: float|int,
                       file_id: int
                       ) -> dict[str, np.ndarray]:
        """Create EDF windows"""
        window_tot = self.window_lookback + self.window_horizon
        n_samples = signal.shape[-1]

        # If window is too short
        if n_samples < window_tot:
            return {
                "x": np.empty((0, signal.shape[0], self.window_lookback), dtype=np.float32),
                "y": np.empty((0, signal.shape[0], self.window_horizon), dtype=np.float32),
                "t": np.empty((0, 2), dtype=np.float64),
                "file_id": np.empty((0,), dtype=np.int16)
            }

        # Create sliding windows
        views = np.lib.stride_tricks.sliding_window_view(signal, window_tot, axis=-1)[:, ::self.window_stride, :]
        views = np.transpose(views, (1,0,2))
        number_windows = views.shape[0]

        # Create the set of look-backs and of horizons
        x = np.ascontiguousarray(views[:,:, :self.window_lookback], dtype=np.float32)
        y = np.ascontiguousarray(views[:,:, self.window_lookback:], dtype=np.float32)

        # Adjust times to match windows
        starts = np.arange(number_windows, dtype=np.float64) * self.window_stride
        t_start = t_effective_start + starts / self.downsample_freq
        t_end = t_start + window_tot / self.downsample_freq
        t = np.stack([t_start, t_end], axis=1)

        # Expand ID to all windows
        ids = np.full(number_windows, file_id, dtype=np.int16)

        return {"x": x, "y": y, "t": t, "file_id": ids}


    def _label_windows(self, t: np.ndarray):
        """Assign each window a state label using global information"""
        seizures = self.edf_loader.global_seizures

        number_window = t.shape[0]
        labels = np.full(number_window, LABELS["inter_ictal"], dtype=np.int8)
        if number_window == 0: return labels

        window_start = t[:, 0]
        window_end = t[:, 1]

        # If inside the "limbo" period, set label as "buffer"
        for seizure in seizures:
            mask = (window_start < seizure["t_off"] + self.inter_ictal_time) & (window_end > seizure["t_on"] - self.inter_ictal_time)
            labels[mask] = LABELS["buffer"]

        # Post-ictal label
        for seizure in seizures:
            mask = (window_start < seizure["t_off"] + self.post_ictal_time) & (window_end > seizure["t_off"])
            labels[mask] = LABELS["post_ictal"]

        # Pre-ictal label
        for seizure in seizures:
            if seizure["is_clustered"] is True: continue
            mask = (window_start < seizure["t_on"]) & (window_end > seizure["t_on"] - self.pre_ictal_time)
            labels[mask] = LABELS["pre_ictal"]

        # Ictal label
        for seizure in seizures:
            mask = (window_start < seizure["t_off"]) & (window_end > seizure["t_on"])
            labels[mask] = LABELS["ictal"]

        return labels


    def _remove_artifact_windows(self, split_data: dict[str, np.ndarray]):
        """Train-only artifact rejection"""
        x, y = split_data["x"], split_data["y"]
        number_windows = x.shape[0]
        if number_windows == 0:
            return split_data, {"patient_mean_iqr": 0.0, "threshold": 0.0, "n_before": 0, "n_after": 0, "rejected": 0}

        # Per-channel IQR
        channel_iqrs = []
        for channel in range(x.shape[1]):
            q25, q75 = np.percentile(x[:, channel, :], [25, 75])
            channel_iqrs.append(float(q75-q25))
        # Mean IQR and threshold
        mean_iqr = float(np.mean(channel_iqrs))
        threshold = self.reject_iqr * mean_iqr

        # Keep window if its peak is below threshold
        peak_x = np.maximum(x.max(axis=(1, 2)), -x.min(axis=(1, 2)))
        peak_y = np.maximum(y.max(axis=(1, 2)), -y.min(axis=(1, 2)))
        keep = np.maximum(peak_x, peak_y) <= threshold

        filtered_data = {k: v[keep] for k,v in split_data.items()}
        stats = {
            "patient_mean_iqr": round(mean_iqr, 4),
            "threshold": round(threshold, 4),
            "n_before": int(number_windows),
            "n_after": int(filtered_data["x"].shape[0]),
            "rejected": int(number_windows - filtered_data["x"].shape[0])
        }
        return filtered_data, stats


    def _stack_edfs(self,
                    chunks: list[dict[str, np.ndarray]]
                    ) -> dict[str, np.ndarray]:
        """Concatenate windows."""
        return {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0]}


    def _create_info_recap(self, path, recap):
        """Write preprocessing hyperparameters and label counts to YAML"""
        hyperparams = {
            "orig_sfreq_hz": self.signal_freq,
            "target_sfreq_hz": self.downsample_freq,
            "nyquist_hz": self.downsample_freq / 2.0,
            "bandpass_hz": list(self.bandpass_filter_limits),
            "transient_drop": self.transient_drop,
            "window_lookback_samples": self.window_lookback,
            "window_lookback_sec": self.window_lookback / self.downsample_freq,
            "window_horizon_samples": self.window_horizon,
            "window_horizon_sec": self.window_horizon / self.downsample_freq,
            "window_stride_samples": self.window_stride,
            "window_stride_sec": self.window_stride / self.downsample_freq,
        }
        recap = recap | hyperparams

        os.makedirs(path, exist_ok=True)
        yaml_path = os.path.join(path, "preprocessing_config.yaml")
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(recap, f, sort_keys=False)
        return yaml_path


    def save(self, path: str, name: str, data: dict[str, np.ndarray]):
        os.makedirs(path, exist_ok=True)
        out_path = os.path.join(path, f"{name}.pt")
        payload = {k: torch.from_numpy(v) for k, v in data.items()}
        torch.save(payload, out_path)
        return out_path


    def preprocess(self, output: str = "data/processed"):
        """Do whole preprocessing pipeline"""
        if not self.edf_loader.files_metadata:
            self.edf_loader.load()

        out_dir = os.path.join(output, f"chb{self.edf_loader.id}")
        split_ids = self._split()

        # Hyperparameters recap
        recap = {
            "patient_id": f"chb{self.edf_loader.id}",
            "channels": list(self.edf_loader.channels),
            "label_map": LABELS,
            "clip_max_uv": self.clip_max,
            "iqr_reject_mult": self.reject_iqr,
            "pre_ictal_min": self.pre_ictal_time / 60.0,
            "post_ictal_min": self.post_ictal_time / 60.0,
            "inter_ictal_margin_min": self.inter_ictal_time / 60.0,
            "cluster_gap_sec": self.edf_loader.cluster_gap_sec,
            "global_seizures": self.edf_loader.global_seizures,
            "splits": {},
        }

        for split_name in ("train", "calibration", "test"):
            ids = split_ids[split_name]
            chunks = []

            for meta, signal in self.edf_loader.iterate_edf(ids):
                # Filter
                signal, t_effective_start = self._apply_butterworth(signal, meta["t_global_start"] )
                # Downsample
                signal = self._downsample(signal)
                # Clip
                signal = self._clip(signal)

                # Slice
                windows = self._slice_windows(signal, t_effective_start, meta["file_id"])
                # Label
                windows["label"] = self._label_windows(windows["t"])
                # Train and calibration are only inter-ictal
                if split_name in ("train", "calibration"):
                    inter_mask = windows["label"] == LABELS["inter_ictal"]
                    windows = {k: v[inter_mask] for k, v in windows.items()}
                if windows["x"].shape[0] > 0:
                    chunks.append(windows)

            # Stack chunks
            split_data = self._stack_edfs(chunks)
            # Free chunk to save memory
            del chunks

            split_info = {
                "file_ids": ids,
                "file_names": [self.edf_loader.files_metadata[i]["file_name"] for i in ids],
            }

            if split_name == "train":
                split_data, stats = self._remove_artifact_windows(split_data)
                split_info["artifact_rejection"] = stats

            # Count windows per label
            values, counts = np.unique(split_data["label"], return_counts=True)
            inv_map = {v: k for k, v in LABELS.items()}
            split_info["n_windows"] = int(split_data["x"].shape[0])
            split_info["label_counts"] = {inv_map[int(v)]: int(c) for v, c in zip(values, counts)}
            recap["splits"][split_name] = split_info

            # Save data
            self.save(out_dir, split_name, split_data)
            if VERBOSE:
                print(f"[chb{self.edf_loader.id}] Saved {split_name}: {split_info['label_counts']}")
            del split_data

        self.recap = recap
        return self._create_info_recap(out_dir, recap)



if __name__ == "__main__":
    config = {
        "bandpass_filter_limits": [0.5, 45],
        "transient_drop": 5.0,
        "signal_freq": 256,
        "downsample_freq": 128,
        "clip_max": 500,
        "window_lookback": 256,
        "window_horizon": 64,
        "window_stride": 128,
        "pre_ictal_time": 900.0,
        "post_ictal_time": 900.0,
        "inter_ictal_time": 3600.0,
        "reject_iqr": 10.0,
        "split_ratios": (0.7, 0.15, 0.15)
    }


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
        del signal

        preprocessor = EDFPreprocess(edf_loader=loader, **config)
        config_path = preprocessor.preprocess(output="data/processed")
        print(f"[{pid}] Preprocessing complete. Config saved to: {config_path}")
        del preprocessor, loader
