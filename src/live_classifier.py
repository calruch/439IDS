
import argparse
import time
import threading
import queue
import warnings
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from colorama import Fore, Style, init as colorama_init
from scapy.all import sniff, IP, TCP, UDP, ICMP, get_if_list
from logRegression import LogisticRegressionModel
from decisionTree import DecisionTreeModel
from flow_features import Flow, extract_features

warnings.filterwarnings("ignore")
colorama_init(autoreset=True)

MODEL_PATH   = "knn_cicids2017.joblib"
ENCODER_PATH = "label_encoder.joblib"
LR_MODEL_DIR = "models"    
DT_MODEL_DIR = "models" 

FLOW_TIMEOUT  = 15

#flows with fewer packets than this are ignored to reduce noise
MIN_PACKETS   = 3

#distance needed for anomalous classification
ANOMALY_THRESHOLD = 100

LABEL_COLORS = {
    "BENIGN":    Fore.GREEN,
    "ANOMALOUS": Fore.YELLOW,
    "UNKNOWN":   Fore.YELLOW,
}
DEFAULT_COLOR = Fore.RED

class FlowTracker:
    """
    Maintains a table of active flows, keyed by 5-tuple.
    Flows are completed when:
        a TCP FIN or RST flag is seen
        the flow times out
    """
    def __init__(self, completed_queue: queue.Queue):
        self.flows: dict[tuple, Flow] = {}
        self.completed = completed_queue
        self.lock = threading.Lock()

    def _flow_key(self, src_ip, dst_ip, src_port, dst_port, proto):
        a = (src_ip, src_port)
        b = (dst_ip, dst_port)
        if a > b:
            a, b = b, a
        return (*a, *b, proto)

    def process_packet(self, pkt):
        if not pkt.haslayer(IP):
            return

        ip = pkt[IP]
        proto = ip.proto
        src_ip, dst_ip = ip.src, ip.dst
        src_port = dst_port = 0
        flags = win = 0

        if pkt.haslayer(TCP):
            tcp = pkt[TCP]
            src_port, dst_port = tcp.sport, tcp.dport
            flags = int(tcp.flags)
            win   = tcp.window
        elif pkt.haslayer(UDP):
            src_port, dst_port = pkt[UDP].sport, pkt[UDP].dport

        key = self._flow_key(src_ip, dst_ip, src_port, dst_port, proto)
        length = len(pkt)
        ts = time.time()

        with self.lock:
            if key not in self.flows:
                self.flows[key] = Flow(src_ip, dst_ip, src_port, dst_port, proto)
            flow = self.flows[key]

            direction = "fwd" if (src_ip, src_port) == (flow.src_ip, flow.src_port) else "bwd"
            flow.add_packet(length, ts, direction, flags, win)

            is_fin = flags & 0x01
            is_rst = flags & 0x04
            if is_fin or is_rst:
                self.completed.put(self.flows.pop(key))

    def expire_old_flows(self):
        now = time.time()
        with self.lock:
            expired = [k for k, f in self.flows.items()
                       if now - f.last_seen > FLOW_TIMEOUT]
            for k in expired:
                self.completed.put(self.flows.pop(k))


class FlowClassifier:
    """
    voting:
      each model casts one vote and majority label wins
      ties go to the most suspicious label (non-BENIGN wins a tie)
      KNN anomaly distance score is an independent override:
        if distance > threshold, label is forced to ANOMALOUS

    If a model's files aren't found (not trained yet), it is skipped
    and the remaining models vote. The classifier works with 1, 2, or 3
    models loaded.
    """
    def __init__(self, model_path: str, encoder_path: str,
                 anomaly_threshold: float, lr_model_dir: str, dt_model_dir: str):

        #KNN
        print(f"Loading KNN model from {model_path}...")
        self.pipe      = joblib.load(model_path)
        self.le        = joblib.load(encoder_path)
        self.threshold = anomaly_threshold
        self.feature_names = self.pipe.named_steps["scaler"].feature_names_in_
        print(f"KNN loaded. Classes: {list(self.le.classes_)}")

        #LR
        self.lr = None
        lr_path = Path(lr_model_dir) / "logisticRegressionModel.pkl"
        if lr_path.exists():
            print(f"Loading LR model from {lr_model_dir}...")
            self.lr = LogisticRegressionModel()
            self.lr.loadModel()
        else:
            print(f"[Warning] LR model not found at {lr_path} — skipping.")

        #DT
        self.dt = None
        dt_path = Path(dt_model_dir) / "decisionTreeModel.joblib"
        if dt_path.exists():
            print(f"Loading DT model from {dt_model_dir}...")
            self.dt = DecisionTreeModel()
            self.dt.loadModel()
        else:
            print(f"[Warning] DT model not found at {dt_path} — skipping.")

        loaded = sum([1, self.lr is not None, self.dt is not None])
        print(f"\n{loaded}/3 models loaded. Running ensemble.\n")

    def _knn_classify(self, flow: Flow):
        """KNN prediction + anomaly distance score."""
        features = extract_features(flow)
        row = pd.DataFrame([features]).reindex(
            columns=self.feature_names, fill_value=0
        )
        row.replace([np.inf, -np.inf], 0, inplace=True)
        row.fillna(0, inplace=True)

        label_int  = self.pipe.predict(row)[0]
        label      = self.le.inverse_transform([label_int])[0]
        confidence = self.pipe.predict_proba(row)[0].max()

        scaler    = self.pipe.named_steps["scaler"]
        knn_model = self.pipe.named_steps["knn"]
        distances, _ = knn_model.kneighbors(scaler.transform(row))
        avg_dist  = distances.mean()

        return label, confidence, avg_dist

    def _is_benign(self, label: str) -> bool:
        return str(label).upper() in ("BENIGN", "0", "NORMAL", "BENIGN ")

    def classify(self, flow: Flow):
        """
        ensemble classify a completed flow.
        returns:
            final_label: majority vote verdict
            confidence: avg confidence of agreeing models
            avg_dist: KNN anomaly distance score
            is_anomalous: true if distance threshold was exceeded
            votes: each model's individual label
        """
        votes = {}
        knn_label, knn_conf, avg_dist = self._knn_classify(flow)
        is_anomalous = avg_dist > self.threshold
        if is_anomalous and knn_label == "BENIGN":
            knn_label = "ANOMALOUS"
        votes["KNN"] = (knn_label, knn_conf)

        if self.lr is not None:
            try:
                lr_label, lr_conf = self.lr.classify_flow(flow)
                votes["LR"] = (lr_label, lr_conf)
            except Exception:
                pass  

        if self.dt is not None:
            try:
                dt_label, dt_conf = self.dt.classify_flow(flow)
                votes["DT"] = (dt_label, dt_conf)
            except Exception:
                pass  

        #count votes per label. non benign labels win ties
        from collections import Counter
        label_counts = Counter(label for label, _ in votes.values())
        n_models     = len(votes)
        n_benign = sum(v for k, v in label_counts.items() if self._is_benign(k))

        if n_benign > n_models / 2:
            #strict majority voted benign
            final_label = "BENIGN"
            confidence  = sum(c for l, c in votes.values()
                              if self._is_benign(l)) / max(n_benign, 1)
        else:
            #majority or tie went non-benign
            attack_counts = Counter(
                label for label, _ in votes.values()
                if not self._is_benign(label)
            )
            if attack_counts:
                final_label = attack_counts.most_common(1)[0][0]
            else:
                final_label = knn_label   # fallback to KNN

            agreeing = [c for l, c in votes.values() if l == final_label]
            confidence = sum(agreeing) / len(agreeing) if agreeing else knn_conf

        return final_label, confidence, avg_dist, is_anomalous, votes

def format_alert(flow: Flow, label: str, confidence: float,
                 avg_dist: float, is_anomalous: bool,
                 votes: dict = None) -> str:
    color  = LABEL_COLORS.get(label.split(" ")[0], DEFAULT_COLOR)
    ts     = datetime.now().strftime("%H:%M:%S")
    flag   = " !!!ANOMALY OVERRIDE!!!" if is_anomalous else ""
 
    #show each model vote
    vote_str = ""
    if votes:
        parts = [f"{model}={lbl}" for model, (lbl, _) in votes.items()]
        vote_str = "  [" + "  ".join(parts) + "]"
 
    all_lens   = flow.all_lengths
    total_bytes = sum(all_lens)
    max_pkt    = max(all_lens) if all_lens else 0
 
    return (
        f"{Fore.WHITE}[{ts}] "
        f"{color}{label:<26}{Style.RESET_ALL}"
        f"  {flow.src_ip}:{flow.src_port} → {flow.dst_ip}:{flow.dst_port}"
        f"  pkts={flow.total_packets:<5}"
        f"  bytes={total_bytes:<8}"
        f"  maxpkt={max_pkt:<5}"
        f"  conf={confidence:.0%}"
        f"  dist={avg_dist:.3f}"
        f"{Fore.CYAN}{vote_str}{Style.RESET_ALL}"
        f"{Fore.YELLOW}{flag}{Style.RESET_ALL}"
    )


def log_to_file(flow: Flow, label: str, confidence: float, avg_dist: float,
                votes: dict = None, log_path: str = "alerts.csv"):
    all_lens    = flow.all_lengths
    total_bytes = sum(all_lens)
    max_pkt     = max(all_lens) if all_lens else 0
    min_pkt     = min(all_lens) if all_lens else 0
    avg_pkt     = round(total_bytes / len(all_lens), 1) if all_lens else 0
 
    row = {
        "timestamp":   datetime.now().isoformat(),
        "label":       label,
        "knn_vote":    votes.get("KNN", ("",))[0] if votes else "",
        "lr_vote":     votes.get("LR",  ("",))[0] if votes else "",
        "dt_vote":     votes.get("DT",  ("",))[0] if votes else "",
        "confidence":  round(confidence, 4),
        "avg_dist":    round(avg_dist, 4),
        "src_ip":      flow.src_ip,
        "src_port":    flow.src_port,
        "dst_ip":      flow.dst_ip,
        "dst_port":    flow.dst_port,
        "protocol":    flow.protocol,
        "packets":     flow.total_packets,
        "total_bytes": total_bytes,
        "max_pkt_len": max_pkt,
        "min_pkt_len": min_pkt,
        "avg_pkt_len": avg_pkt,
        "duration_us": round(flow.duration, 2),
    }
    write_header = not Path(log_path).exists()
    pd.DataFrame([row]).to_csv(log_path, mode="a", header=write_header, index=False)


def classifier_worker(completed_queue: queue.Queue, classifier: FlowClassifier,
                      stop_event: threading.Event, log: bool):
    """Consumes completed flows from the queue and classifies them."""
    while not stop_event.is_set() or not completed_queue.empty():
        try:
            flow = completed_queue.get(timeout=1.0)
        except queue.Empty:
            continue

        if flow.total_packets < MIN_PACKETS:
            continue

        label, confidence, avg_dist, is_anomalous, votes = classifier.classify(flow)
        print(format_alert(flow, label, confidence, avg_dist, is_anomalous, votes))

        if log:
            log_to_file(flow, label, confidence, avg_dist, votes)


def timeout_worker(tracker: FlowTracker, stop_event: threading.Event):
    """Periodically expires timed-out flows."""
    while not stop_event.is_set():
        time.sleep(5)
        tracker.expire_old_flows()

def main():
    parser = argparse.ArgumentParser(description="Live network traffic classifier")
    parser.add_argument("--iface",     default=None,
                        help="Network interface to sniff (default: auto)")
    parser.add_argument("--threshold", type=float, default=ANOMALY_THRESHOLD,
                        help="Anomaly score threshold (default: from config)")
    parser.add_argument("--no-log",    action="store_true",
                        help="Disable CSV logging")
    parser.add_argument("--list-ifaces", action="store_true",
                        help="Print available interfaces and exit")
    args = parser.parse_args()

    if args.list_ifaces:
        print("Available interfaces:")
        for iface in get_if_list():
            print(f"  {iface}")
        return

    for path in [MODEL_PATH, ENCODER_PATH]:
        if not Path(path).exists():
            print(f"ERROR: {path} not found. Run knn_cicids2017.py first to train and save the model.")
            return

    completed_queue = queue.Queue()
    stop_event      = threading.Event()

    tracker    = FlowTracker(completed_queue)
    classifier = FlowClassifier(MODEL_PATH, ENCODER_PATH, args.threshold, LR_MODEL_DIR, DT_MODEL_DIR)

    clf_thread = threading.Thread(
        target=classifier_worker,
        args=(completed_queue, classifier, stop_event, not args.no_log),
        daemon=True
    )
    clf_thread.start()

    to_thread = threading.Thread(
        target=timeout_worker,
        args=(tracker, stop_event),
        daemon=True
    )
    to_thread.start()

    print(f"\n{Fore.CYAN}Live classifier running.")
    print(f"Interface : {args.iface or 'auto-detect'}")
    print(f"Threshold : {args.threshold}")
    print(f"Logging   : {'disabled' if args.no_log else 'alerts.csv'}")
    print(f"\nPress Ctrl+C to stop.\n{Style.RESET_ALL}")

    print(f"{'Label':<22}  {'Flow':<35}  {'Pkts':<7}  {'Conf':<6}  {'Dist':<6}")
    print("─" * 80)

    try:
        sniff(
            iface=args.iface,
            prn=tracker.process_packet,
            store=False,    
            filter="ip",       
        )
    except KeyboardInterrupt:
        print(f"\n{Fore.CYAN}Stopping — flushing remaining flows...{Style.RESET_ALL}")
        stop_event.set()
        tracker.expire_old_flows()
        clf_thread.join(timeout=5)
        print("Done.")


if __name__ == "__main__":
    main()
