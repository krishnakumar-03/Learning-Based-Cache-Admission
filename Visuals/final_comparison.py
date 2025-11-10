#!/usr/bin/env python3
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd
import sys

excel = pd.ExcelFile(sys.argv[1])
names = [
    'Trace',
    'TotalSizeGB',
    'No\nAdmissionerRaw',
    'No\nAdmissioner',
    'Bloom\nFilterRaw',
    'Bloom\nFilter',
    'ProbabilisticRaw',
    'Probabilistic',
    'Size\nProbabilisticRaw',
    'Size\nProbabilistic',
    'Adapt\nSizeRaw',
    'Adapt\nSize',
    'S3\nFIFORaw',
    'S3\nFIFO',
    'WTiny\nLFURaw',
    'WTiny\nLFU',
    'Simple\nLSTMRaw',
    'Simple\nLSTM',
    'Simple\nGRURaw',
    'Simple\nGRU',
    'Simple\nEnsembleRaw',
    'Simple\nEnsemble',
]
df = excel.parse('(Final) 25% Analysis', skiprows=3, header=None, names=names)
df = df.dropna()


def mk_plot(df, columns, filename):
    avg_diffs = df[columns].abs().mean()
    plt.figure(figsize=(5, 3))

    colors = ['orange' if 'Simple' in col else 'skyblue' for col in avg_diffs.index]
    avg_diffs.plot(kind='bar', color=colors, edgecolor='black')

    existing_patch = mpatches.Patch(color='skyblue', label='Existing Admissioners')
    proposed_patch = mpatches.Patch(color='orange', label='Our Admissioners')
    plt.legend(handles=[existing_patch, proposed_patch], loc='lower left')

    plt.ylabel('Average Difference')
    plt.xticks(rotation=60)
    plt.tight_layout()
    plt.grid(axis='y')
    plt.savefig(filename)


basic = [
    'No\nAdmissioner',
    'Bloom\nFilter',
    'Probabilistic',
    'Size\nProbabilistic',
    'Simple\nLSTM',
    'Simple\nGRU',
    'Simple\nEnsemble',
]
sota = [
    'Adapt\nSize',
    'S3\nFIFO',
    'WTiny\nLFU',
    'Simple\nEnsemble',
]

mk_plot(df, basic, 'basic_comparison.svg')
mk_plot(df, sota, 'sota_comparison.svg')
