"""
flow_features.py — shared Flow data structure and CICIDS feature extraction.

Imported by:
  - live_classifier.py  (packet capture + classification)
  - logRegression.py    (classify_flow)
  - decisionTree.py     (classify_flow)

Keeping these in one place means any improvement to feature extraction
automatically applies to all three models with no risk of drift.
"""

import time
import numpy as np
from dataclasses import dataclass, field


# ─────────────────────────────────────────────
# FLOW DATA STRUCTURE
# ─────────────────────────────────────────────

@dataclass
class Flow:
    """
    Accumulates per-packet stats for a single 5-tuple flow.
    A flow is identified by (src_ip, dst_ip, src_port, dst_port, protocol).
    """
    src_ip:   str
    dst_ip:   str
    src_port: int
    dst_port: int
    protocol: int

    start_time:  float = field(default_factory=time.time)
    last_seen:   float = field(default_factory=time.time)

    # Packet lists split by direction
    fwd_lengths: list = field(default_factory=list)   # src → dst
    bwd_lengths: list = field(default_factory=list)   # dst → src
    fwd_times:   list = field(default_factory=list)
    bwd_times:   list = field(default_factory=list)

    # TCP flag counters
    fin_count: int = 0
    syn_count: int = 0
    rst_count: int = 0
    psh_count: int = 0
    ack_count: int = 0
    urg_count: int = 0
    cwe_count: int = 0
    ece_count: int = 0

    # Window sizes from first packet in each direction
    fwd_init_win: int = 0
    bwd_init_win: int = 0

    # Active/idle tracking
    active_times: list = field(default_factory=list)
    idle_times:   list = field(default_factory=list)
    _last_active: float = 0.0
    _idle_start:  float = 0.0

    def add_packet(self, length: int, timestamp: float, direction: str,
                   flags: int = 0, win_size: int = 0):
        self.last_seen = timestamp

        if direction == "fwd":
            self.fwd_lengths.append(length)
            self.fwd_times.append(timestamp)
            if not self.fwd_init_win:
                self.fwd_init_win = win_size
        else:
            self.bwd_lengths.append(length)
            self.bwd_times.append(timestamp)
            if not self.bwd_init_win:
                self.bwd_init_win = win_size

        # TCP flag counts
        if flags:
            if flags & 0x01: self.fin_count += 1
            if flags & 0x02: self.syn_count += 1
            if flags & 0x04: self.rst_count += 1
            if flags & 0x08: self.psh_count += 1
            if flags & 0x10: self.ack_count += 1
            if flags & 0x20: self.urg_count += 1
            if flags & 0x40: self.cwe_count += 1
            if flags & 0x80: self.ece_count += 1

    @property
    def all_lengths(self):
        return self.fwd_lengths + self.bwd_lengths

    @property
    def total_packets(self):
        return len(self.fwd_lengths) + len(self.bwd_lengths)

    @property
    def duration(self):
        return max((self.last_seen - self.start_time) * 1e6, 1)  # microseconds


# ─────────────────────────────────────────────
# FEATURE EXTRACTION
# ─────────────────────────────────────────────

def safe_stats(values):
    """Return (mean, std, max, min) or zeros for an empty list."""
    if not values:
        return 0.0, 0.0, 0.0, 0.0
    a = np.array(values, dtype=float)
    return a.mean(), a.std(), a.max(), a.min()


def inter_arrival_times(timestamps):
    """Compute inter-arrival times from a list of timestamps."""
    if len(timestamps) < 2:
        return []
    ts = sorted(timestamps)
    return [ts[i + 1] - ts[i] for i in range(len(ts) - 1)]


def extract_features(flow: Flow) -> dict:
    """
    Extract CICIDS 2017-compatible features from a completed Flow object.

    Column names match the training dataset exactly (whitespace-stripped).
    This is the single source of truth for feature extraction — used by
    live_classifier.py, logRegression.py, and decisionTree.py so all three
    models always receive identically-computed features.
    """
    dur     = flow.duration
    all_len = flow.all_lengths
    fwd_len = flow.fwd_lengths
    bwd_len = flow.bwd_lengths

    all_l_mean, all_l_std, all_l_max, all_l_min = safe_stats(all_len)
    fwd_l_mean, fwd_l_std, fwd_l_max, fwd_l_min = safe_stats(fwd_len)
    bwd_l_mean, bwd_l_std, bwd_l_max, bwd_l_min = safe_stats(bwd_len)

    fwd_iat = inter_arrival_times(flow.fwd_times)
    bwd_iat = inter_arrival_times(flow.bwd_times)
    all_iat = inter_arrival_times(flow.fwd_times + flow.bwd_times)

    fwd_iat_mean, fwd_iat_std, _, _ = safe_stats(fwd_iat)
    bwd_iat_mean, bwd_iat_std, _, _ = safe_stats(bwd_iat)
    iat_mean, iat_std, _, _         = safe_stats(all_iat)

    total_bytes    = sum(all_len)
    fwd_bytes      = sum(fwd_len)
    bwd_bytes      = sum(bwd_len)
    n_fwd          = len(fwd_len)
    n_bwd          = len(bwd_len)
    n_tot          = n_fwd + n_bwd
    dur_s          = dur / 1e6
    bytes_per_s    = total_bytes / dur_s if dur_s > 0 else 0
    packets_per_s  = n_tot / dur_s if dur_s > 0 else 0
    fwd_pkts_per_s = n_fwd / dur_s if dur_s > 0 else 0
    bwd_pkts_per_s = n_bwd / dur_s if dur_s > 0 else 0

    return {
        "Flow Duration":               dur,
        "Total Fwd Packets":           n_fwd,
        "Total Backward Packets":      n_bwd,
        "Total Length of Fwd Packets": fwd_bytes,
        "Total Length of Bwd Packets": bwd_bytes,
        "Fwd Packet Length Max":       fwd_l_max,
        "Fwd Packet Length Min":       fwd_l_min,
        "Fwd Packet Length Mean":      fwd_l_mean,
        "Bwd Packet Length Max":       bwd_l_max,
        "Bwd Packet Length Min":       bwd_l_min,
        "Bwd Packet Length Mean":      bwd_l_mean,
        "Flow Bytes/s":                bytes_per_s,
        "Flow Packets/s":              packets_per_s,
        "Flow IAT Mean":               iat_mean,
        "Flow IAT Std":                iat_std,
        "Fwd IAT Total":               sum(fwd_iat),
        "Fwd IAT Mean":                fwd_iat_mean,
        "Bwd IAT Total":               sum(bwd_iat),
        "Bwd IAT Mean":                bwd_iat_mean,
        "Fwd PSH Flags":               flow.psh_count if n_fwd else 0,
        "Bwd PSH Flags":               flow.psh_count if n_bwd else 0,
        "Fwd URG Flags":               flow.urg_count if n_fwd else 0,
        "Bwd URG Flags":               flow.urg_count if n_bwd else 0,
        "Fwd Header Length":           n_fwd * 20,
        "Bwd Header Length":           n_bwd * 20,
        "Fwd Packets/s":               fwd_pkts_per_s,
        "Bwd Packets/s":               bwd_pkts_per_s,
        "Min Packet Length":           all_l_min,
        "Max Packet Length":           all_l_max,
        "Packet Length Mean":          all_l_mean,
        "Packet Length Std":           all_l_std,
        "Packet Length Variance":      all_l_std ** 2,
        "FIN Flag Count":              flow.fin_count,
        "SYN Flag Count":              flow.syn_count,
        "RST Flag Count":              flow.rst_count,
        "PSH Flag Count":              flow.psh_count,
        "ACK Flag Count":              flow.ack_count,
        "URG Flag Count":              flow.urg_count,
        "CWE Flag Count":              flow.cwe_count,
        "ECE Flag Count":              flow.ece_count,
        "Down/Up Ratio":               n_bwd / n_fwd if n_fwd > 0 else 0,
        "Average Packet Size":         total_bytes / n_tot if n_tot > 0 else 0,
        "Avg Fwd Segment Size":        fwd_l_mean,
        "Avg Bwd Segment Size":        bwd_l_mean,
        "Subflow Fwd Packets":         n_fwd,
        "Subflow Fwd Bytes":           fwd_bytes,
        "Subflow Bwd Packets":         n_bwd,
        "Subflow Bwd Bytes":           bwd_bytes,
        "Init_Win_bytes_forward":      flow.fwd_init_win,
        "Init_Win_bytes_backward":     flow.bwd_init_win,
        "act_data_pkt_fwd":            n_fwd,
        "min_seg_size_forward":        fwd_l_min,
        "Active Mean":                 0.0,
        "Active Std":                  0.0,
        "Active Max":                  0.0,
        "Active Min":                  0.0,
        "Idle Mean":                   0.0,
        "Idle Std":                    0.0,
        "Idle Max":                    0.0,
        "Idle Min":                    0.0,
    }
