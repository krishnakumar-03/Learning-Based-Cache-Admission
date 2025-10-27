#!/usr/bin/env python3
import pandas as pd
import traceback
import botocore
import boto3
import csv
import sys
import os

''' For usage of model '''
from collections import defaultdict, deque
import torch.nn as nn
import torch

''' Simulation library '''
import libcachesim as lcs


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #

'''

These classes and functions will speecify how we create the LRU caches for
running our proposed solution

'''

class SimpleLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=32, hidden=64, num_scalar_features=4):
        super().__init__()
        self.embed = nn.Embedding(vocab_size + 1, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim + num_scalar_features, hidden, num_layers=1, batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, obj_seq, scalar_seq):
        emb = self.embed(obj_seq)
        x = torch.cat([emb, scalar_seq], dim=-1)
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.fc(last).squeeze(-1)


class AdmissionerStats:
    def __init__(self, vocab_size, seq_len=32):
        # Model setup
        self.model = SimpleLSTM(vocab_size=vocab_size, embed_dim=32, hidden=64, num_scalar_features=4)
        self.model.load_state_dict(torch.load("lstm_model.pth", map_location="cpu"))
        self.model.eval()
        print("[Admissioner] Model initialized")

        # Parameters
        self.seq_len = seq_len
        self.vocab_size = vocab_size

        # Object-specific tracking
        self.timestamp = 0
        self.last_access_time = {}           # obj_id -> last timestamp
        self.access_count = defaultdict(int) # obj_id -> number of accesses
        self.total_accesses = 0

        # Rolling sequences (for each object)
        self.obj_seq = defaultdict(lambda: deque(maxlen=self.seq_len))
        self.scalar_seq = defaultdict(lambda: deque(maxlen=self.seq_len))

    def _log_norm(self, x, scale):
        return math.log1p(x) / scale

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

        # Compute access frequency
        freq = self.access_count[obj_id] / self.total_accesses

        # Compute delta_t (time since previous *any* access)
        delta_t = time_since_last  # no global last ts needed per obj

        # Normalize exactly like dataset
        delta_t_norm = self._log_norm(delta_t, 10.0)
        size_norm = self._log_norm(obj_size, 20.0)
        tsl_norm = self._log_norm(time_since_last, 10.0)
        freq_norm = min(freq, 1.0)

        scalar_vec = [delta_t_norm, size_norm, tsl_norm, freq_norm]

        # Append to object’s sequence buffers
        self.obj_seq[obj_id].append(obj_id % self.vocab_size)  # map to vocab range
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

    def predict(self, obj_id, obj_size):
        obj_seq_t, scalar_seq_t = self._build_features(obj_id, obj_size)
        with torch.no_grad():
            y_pred = self.model(obj_seq_t, scalar_seq_t).item()
        return y_pred


def init_hook():
    return AdmissionerStats(1810018)


def admit_hook(data, request):
    y_pred = data.predict(request.obj_id, request.obj_size)
    return y_pred > 0.01


def clone_hook():
    pass


def update_hook(data, request, cs):
    pass


def free_hook(data):
    pass


def simple_lstm_admissioner(cache_size: int):
    admissioner = lcs.PluginAdmissioner(
        "SimpleLSTM",
        init_hook,
        admit_hook,
        clone_hook,
        update_hook,
        free_hook,
    )
    cache = lcs.LRU(
        cache_size=cache_size,
        admissioner=admissioner
    )


'''

These functions will specify how we create the LRU caches for running our
baselines.

'''

def adapt_size_admissioner(cache_size: int):
    admissioner = lcs.SizeProbabilisticAdmissioner()
    return lcs.LRU(admissioner=admissioner,
                   cache_size=cache_size)


def size_prob_admissioner(cache_size: int):
    admissioner = lcs.SizeProbabilisticAdmissioner()
    return lcs.LRU(admissioner=admissioner,
                   cache_size=cache_size)


def size_admissioner(cache_size: int):
    admissioner = lcs.SizeAdmissioner()
    return lcs.LRU(admissioner=admissioner,
                   cache_size=cache_size)


def prob_admissioner(cache_size: int):
    admissioner = lcs.ProbAdmissioner()
    return lcs.LRU(admissioner=admissioner,
                   cache_size=cache_size)


def bloomfilter_admissioner(cache_size: int):
    admissioner = lcs.BloomFilterAdmissioner()
    return lcs.LRU(admissioner=admissioner,
                   cache_size=cache_size)


def no_admissioner(cache_size: int):
    return lcs.LRU(cache_size=cache_size)


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #

'''

For running the simulations themselves at varying cache sizes.

'''

def run_simulations(uri, wss, mk_cache):
    ret = dict()

    # We will run all workloads at the following percentages of the WSS
    for percent in [0.25, 0.50, 0.75, 1.00]:
        cache_size = int(percent * wss)

        reader = lcs.TraceReader(trace=uri,
            trace_type=lcs.TraceType.ORACLE_GENERAL_TRACE,
            reader_init_params=lcs.ReaderInitParam(ignore_obj_size=False))
        cache = mk_cache(cache_size)

        # Process the trace, keep track of the request miss ratio (bytes)
        _, byte_miss_ratio = cache.process_trace(reader)
        ret[percent] = byte_miss_ratio

        # This thing is being stupid and leaving fds open, so close them. It
        # is hacky but it gets the job done for now.
        for fd in range(3, 4096):
            try:
                os.close(fd)
            except OSError:
                pass  # Fuck it lmao

    # We utilize the byte miss ratio to acknowledge the fact that cache misses
    # on larger objects are technically more costly
    return ret


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #

''' Specify the trace metadata csv and output csv paths '''
trace_meta = pd.read_csv(f'{sys.argv[1]}-meta.csv')
output_csv = f'{sys.argv[1]}-results.csv'


''' Establish connection to S3 '''
prefix = f"cache_dataset_oracleGeneral/{sys.argv[1]}"
bucket_name = "cache-datasets"
s3 = boto3.client(
    "s3",
    config=botocore.client.Config(signature_version=botocore.UNSIGNED)
)
response = s3.list_objects_v2(Bucket=bucket_name, Prefix=prefix)


''' Walk through all traces, run each one if the metadata exists '''
results = dict()
for obj in response.get("Contents", []):
    key = obj["Key"]
    if not key.endswith(".zst"):
        continue

    trace_name = key.split("/")[-1]
    if not (trace_meta['trace_name'] == trace_name).any():
        continue

    try:
        wss = trace_meta.loc[trace_meta['trace_name'] == trace_name, 'total_size_bytes'].iloc[0]
        uri = f's3://{bucket_name}/{key}'
        print(f'Processing: {key} -> {trace_name}')

        # Run simulation here, replace no_admissioner to run a different round
        # of simulations with a different configuration
        miss_ratios = run_simulations(uri, wss, no_admissioner)
        results[trace_name] = miss_ratios
        print(f' - done: {miss_ratios}')

    except Exception as e:
        print(f'❌ Error processing {trace_name}: {e}')
        traceback.print_exc()
        results[trace_name] = None

    df = pd.DataFrame(results).T
    df.to_csv(output_csv)
