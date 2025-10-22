#!/usr/bin/env python3
import matplotlib.pyplot as plt
import pandas as pd
import sys

df = pd.read_csv(sys.argv[1])
print(df)

optimal_col = 'Optimal'
columns_to_compare = [col for col in df.columns if col != optimal_col]

plt.figure(figsize=(4, 3))
avg_diffs = df[columns_to_compare].sub(df[optimal_col], axis=0).abs().mean()
avg_diffs.plot(kind='bar', color='skyblue', edgecolor='black')
plt.axhline(avg_diffs[-1], linestyle=':', color='r')

plt.ylabel("Average Difference")
plt.tight_layout()
plt.grid(axis='y')
plt.savefig('baseline_comparison.png')
