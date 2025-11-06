#!/usr/bin/env python3
from collections import defaultdict, deque
import matplotlib.pyplot as plt
import libcachesim as lcs
import torch.nn as nn
import pandas as pd
import numpy as np
import torch
import math
import sys

assert len(sys.argv) == 4
trace, wss = sys.argv[2], int(sys.argv[3])
cache_size = int(0.25 * wss)


'''

Model Class Definitions

'''


class SimpleGRU(nn.Module):

    def __init__(self,
                 vocab_size,
                 embed_dim=32,
                 hidden=64,
                 num_scalar_features=5,
                 dropout=0.2):
        super(SimpleGRU, self).__init__()
        self.embed = nn.Embedding(vocab_size + 1,
                                  embed_dim,
                                  padding_idx=0)
        self.gru = nn.GRU(embed_dim + num_scalar_features,
                          hidden,
                          num_layers=3,
                          batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, obj_seq, scalar_seq):
        emb = self.embed(obj_seq)
        x = torch.cat([emb, scalar_seq], dim=-1)
        out, _ = self.gru(x)
        last = out[:, -1, :]
        last = self.dropout(last)
        return self.fc(last).squeeze(-1)


class SimpleLSTM(nn.Module):

    def __init__(self,
                 vocab_size,
                 embed_dim=32,
                 hidden=64,
                 num_scalar_features=5):
        super().__init__()
        self.embed = nn.Embedding(vocab_size + 1,
                                  embed_dim,
                                  padding_idx=0)
        self.lstm = nn.LSTM(embed_dim + num_scalar_features,
                            hidden,
                            num_layers=3,
                            batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, obj_seq, scalar_seq):
        emb = self.embed(obj_seq)
        x = torch.cat([emb, scalar_seq], dim=-1)
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.fc(last).squeeze(-1)


'''

Admissioner Metadata Tracking + Feature Generation

'''


class AdmissionerStats:

    def __init__(self,
                 vocab_size,
                 cache_size,
                 seq_len=32,
                 plot_admission=False,
                 backend='lstm'):
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
        self.obj_sum, self.total_reqs, self.admits = 0, 0, 0
        self.device = torch.device(device_str)
        self.plot_admission = plot_admission
        self.cache_size = cache_size

        # Model setup
        if backend == 'lstm':
            self.model = self._make_lstm(vocab_size)
            self.model.eval()
        elif backend == 'gru':
            self.model = self._make_gru(vocab_size)
            self.model.eval()
        elif backend == 'ensemble':
            self.weak_models = [
                self._make_lstm(vocab_size),
                self._make_gru(vocab_size),
            ]
            for model in self.weak_models:
                model.eval()
        else:  # Model not implemented
            print(f'Backend "{backend}" not supported')
            assert False

        # For plotting the admission decisions for visual inspection
        if self.plot_admission:
            self.visual_obj_ids = list()
            self.visual_admission = list()

        # Parameters
        self.seq_len = seq_len
        self.vocab_size = vocab_size

        # Object-specific tracking
        self.timestamp = 0
        self.last_access_time = {}            # obj_id -> last timestamp
        self.access_count = defaultdict(int)  # obj_id -> number of accesses
        self.total_accesses = 0

        # Bucket-level spatial locality tracking bkt_id -> last timestamp
        self.last_bucket_access_time = defaultdict(int)

        # Rolling sequences (for each object)
        self.obj_seq = defaultdict(lambda: deque(maxlen=self.seq_len))
        self.scalar_seq = defaultdict(lambda: deque(maxlen=self.seq_len))

    def _make_lstm(self, vocab_size):
        model = SimpleLSTM(vocab_size=vocab_size,
                           embed_dim=32,
                           hidden=64,
                           num_scalar_features=5)
        model.load_state_dict(torch.load("lstm_model.pth",
                                         map_location=self.device))
        model.to(self.device)
        return model

    def _make_gru(self, vocab_size):
        model = SimpleGRU(vocab_size=vocab_size,
                          embed_dim=32,
                          hidden=64,
                          num_scalar_features=5)
        model.load_state_dict(torch.load("gru_model.pth",
                                         map_location=self.device))
        model.to(self.device)
        return model

    def _log_norm(self, x, scale):
        return math.log1p(x) / scale

    def _get_bucket_id(self, obj_id):
        # We will always assume 16MB, which is appropriate for block caches
        bucket_size = (1024 ** 2) * 8  # 16 MB
        return obj_id & ~(bucket_size - 1)

    def build_features(self, obj_id, obj_size):
        """
        Update feature state for given object, and produce
        (seq_ids, scalar_seq_tensor) exactly as in training.
        """
        self.timestamp += 1
        self.total_accesses += 1
        now = self.timestamp
        self.access_count[obj_id] += 1

        # Compute time since last access
        last_ts = self.last_access_time.get(obj_id, now)
        time_since_last = now - last_ts if last_ts != now else 0
        self.last_access_time[obj_id] = now

        # Compute bucket-level recency (spatial locality)
        bkt_id = self._get_bucket_id(obj_id)
        last_bkt_ts = self.last_bucket_access_time.get(bkt_id, now)
        time_since_last_bkt_access = (
            now - last_bkt_ts) if last_bkt_ts != now else 0
        self.last_bucket_access_time[bkt_id] = now

        # Compute access frequency
        freq = self.access_count[obj_id] / self.total_accesses

        # Compute delta_t (time since previous *any* access)
        delta_t = time_since_last  # no global last ts needed per obj

        # Normalize exactly like dataset
        delta_t_norm = self._log_norm(delta_t, 10.0)
        size_norm = self._log_norm(obj_size, 20.0)
        tsl_norm = self._log_norm(time_since_last, 10.0)
        freq_norm = min(freq, 1.0)
        tsb_norm = self._log_norm(time_since_last_bkt_access, 10.0)

        # Append to object’s sequence buffers
        scalar_vec = [delta_t_norm, size_norm, tsl_norm, freq_norm, tsb_norm]
        self.obj_seq[obj_id].append(obj_id % self.vocab_size)  # Hacky
        self.scalar_seq[obj_id].append(scalar_vec)

        # Pad sequences to seq_len
        obj_ids = list(self.obj_seq[obj_id])
        scalars = list(self.scalar_seq[obj_id])
        pad_len = self.seq_len - len(obj_ids)
        if pad_len > 0:
            obj_ids = [0] * pad_len + obj_ids
            scalars = [[0.0] * 5] * pad_len + scalars

        # Convert to tensors
        obj_seq_t = torch.tensor(
            [obj_ids],
            dtype=torch.long,
            device=self.device)
        scalar_seq_t = torch.tensor(
            [scalars],
            dtype=torch.float32,
            device=self.device)
        return obj_seq_t, scalar_seq_t

    def _calc_threshold(self):
        avg_obj_size = self.obj_sum / self.total_reqs       # Unit: bytes
        reuse_distance = self.cache_size / avg_obj_size     # Unit: requests
        return 1 / np.log1p(reuse_distance)

    # Model inference of 'reuse_score' to perform admission
    def predict(self, obj_id, obj_size,
                alpha=100.0, beta=0.0):
        obj_seq_t, scalar_seq_t = self.build_features(obj_id, obj_size)
        thresh = self._calc_threshold()  # TODO: Tolerance?

        with torch.no_grad():
            if hasattr(self, 'model'):
                y_pred = self.model(obj_seq_t, scalar_seq_t).item()
            else:  # Ensemble configuration
                y_pred = np.mean([
                    model(obj_seq_t, scalar_seq_t).item()
                    for model in self.weak_models])
        p_admit = 1 / (1 + math.exp(-alpha * (y_pred - thresh)))
        return p_admit > 0.5


'''

PluginAdmissioner Hook Functions

'''


def init_hook():
    # Set plot_admission to True to enable admission plotting
    return AdmissionerStats(
        1810018,                # Vocab size
        cache_size,             # Cache size
        plot_admission=True,
        backend=sys.argv[1])    # Backing model


def admit_hook(data, request):
    data.obj_sum = data.obj_sum + request.obj_size
    data.total_reqs = data.total_reqs + 1
    admit = data.predict(request.obj_id, request.obj_size)
    if data.plot_admission:
        data.visual_obj_ids.append(request.obj_id)
        data.visual_admission.append(admit)
    data.admits = data.admits + 1 if admit else data.admits
    return admit


def clone_hook():
    assert False  # Not needed


def update_hook(data, request, cs):
    # Update feature dataset - TODO: not sure if we should do model inference
    data.build_features(request.obj_id, request.obj_size)


def free_hook(data):
    if data.plot_admission:
        df = pd.DataFrame({
            'Timestamp': list(range(len(data.visual_obj_ids))),
            'Obj_ID': data.visual_obj_ids,
            'Admitted': data.visual_admission,
        })
        not_admitted = df[df['Admitted'] == False]
        admitted = df[df['Admitted'] == True]

        plt.figure(figsize=(20, 10))
        plt.scatter(not_admitted['Timestamp'],
                    not_admitted['Obj_ID'],
                    color='red',
                    s=0.01)
        plt.scatter(admitted['Timestamp'],
                    admitted['Obj_ID'],
                    color='green',
                    s=0.01)
        plt.savefig('admission_patterns.png')

    # Log to stderr so we can dump it in a seperate log
    print(f'Admit Ratio: {data.admits / data.total_reqs}', file=sys.stderr)


'''

Simulation Configuration

'''
custom_admissioner = lcs.PluginAdmissioner(
    "TestModel",
    init_hook,
    admit_hook,
    clone_hook,
    update_hook,
    free_hook,
)
cache = lcs.LRU(
    cache_size=cache_size,
    admissioner=custom_admissioner
)

URI = f"s3://cache-datasets/cache_dataset_oracleGeneral/2020_alibabaBlock/{trace}.oracleGeneral.zst"
reader = lcs.TraceReader(
    trace=URI,
    trace_type=lcs.TraceType.ORACLE_GENERAL_TRACE,
    reader_init_params=lcs.ReaderInitParam(ignore_obj_size=False),
)
req_miss_ratio, byte_miss_ratio = cache.process_trace(reader)
print(f"Request miss ratio: {req_miss_ratio}, Byte miss ratio: {byte_miss_ratio:}")
del cache
