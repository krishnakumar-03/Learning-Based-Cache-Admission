#!/usr/bin/env python3
from collections import defaultdict, deque
import matplotlib.pyplot as plt
import libcachesim as lcs
import torch.nn as nn
import pandas as pd
import torch
import math
import sys


'''

Model Class Definitions

'''


class SimpleGRU(nn.Module):

    def __init__(self,
                 vocab_size,
                 embed_dim=32,
                 hidden=64,
                 num_scalar_features=4,
                 dropout=0.2):
        super(SimpleGRU, self).__init__()
        self.embed = nn.Embedding(vocab_size + 1,
                                  embed_dim,
                                  padding_idx=0)
        self.gru = nn.GRU(embed_dim + num_scalar_features,
                          hidden,
                          num_layers=1,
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
                 num_scalar_features=4):
        super().__init__()
        self.embed = nn.Embedding(vocab_size + 1,
                                  embed_dim,
                                  padding_idx=0)
        self.lstm = nn.LSTM(embed_dim + num_scalar_features,
                            hidden,
                            num_layers=1,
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
                 seq_len=32,
                 plot_admission=False,
                 backend='lstm'):
        self.plot_admission = plot_admission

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
                                         map_location="cpu"))
        return model

    def _make_gru(self, vocab_size):
        model = SimpleGRU(vocab_size=vocab_size,
                          embed_dim=32,
                          hidden=64,
                          num_scalar_features=5)
        model.load_state_dict(torch.load("gru_model.pth",
                                         map_location="cpu"))
        return model

    def _log_norm(self, x, scale):
        return math.log1p(x) / scale

    def _get_bucket_id(self, obj_id):
        # We will always assume 16MB, which is appropriate for block caches
        bucket_size = (1024 ** 2) * 8  # 16 MB
        return obj_id & ~(bucket_size - 1)

    def _build_features(self, obj_id, obj_size):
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
        last_bkt_ts = self.last_bucket_access_time(bkt_id, now)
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
            scalars = [[0.0] * 4] * pad_len + scalars

        # Convert to tensors
        obj_seq_t = torch.tensor([obj_ids], dtype=torch.long)
        scalar_seq_t = torch.tensor([scalars], dtype=torch.float32)
        return obj_seq_t, scalar_seq_t

    # Model inference of 'reuse_score'
    def predict(self, obj_id, obj_size):
        obj_seq_t, scalar_seq_t = self._build_features(obj_id, obj_size)
        if hasattr(self, 'model'):
            with torch.no_grad():
                y_pred = self.model(obj_seq_t, scalar_seq_t).item()
            return y_pred > 0.01  # TODO: Configurable threshold

        # Ensemble methods
        vote_yes_count = 0
        for model in self.weak_models:
            with torch.no_grad():
                y_pred = model(obj_seq_t, scalar_seq_t).item()
            if y_pred > 0.01:  # TODO: Configurable threshold
                vote_yes_count = vote_yes_count + 1

        # Majority vote scheme, never admit when tie
        return vote_yes_count / len(self.weak_models) > 0.5


'''

PluginAdmissioner Hook Functions

'''


def init_hook():
    # Set plot_admission to True to enable admission plotting
    return AdmissionerStats(1810018, plot_admission=False, backend='lstm')


def admit_hook(data, request):
    admit = data.predict(request.obj_id, request.obj_size)
    if data.plot_admission:
        data.visual_obj_ids.append(request.obj_id)
        data.visual_admission.append(admit)
    return admit


def clone_hook():
    pass


def update_hook(data, request, cs):
    pass


def free_hook(data):
    if not data.plot_admission:
        return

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


'''

Simulation Configuration

'''
assert len(sys.argv) == 3
trace, wss = sys.argv[1], int(sys.argv[2])

custom_admissioner = lcs.PluginAdmissioner(
    "TestModel",
    init_hook,
    admit_hook,
    clone_hook,
    update_hook,
    free_hook,
)
cache = lcs.LRU(
    cache_size=int(wss * 0.25),
    admissioner=custom_admissioner
)

URI = f"s3://cache-datasets/cache_dataset_oracleGeneral/2020_alibabaBlock/{trace}.oracleGeneral.zst"
reader = lcs.TraceReader(
    trace=URI,
    trace_type=lcs.TraceType.ORACLE_GENERAL_TRACE,
    reader_init_params=lcs.ReaderInitParam(ignore_obj_size=False),
)
req_miss_ratio, byte_miss_ratio = cache.process_trace(reader)
print(f"Request miss ratio: {
      req_miss_ratio:.4f}, Byte miss ratio: {byte_miss_ratio:.4f}")
del cache
