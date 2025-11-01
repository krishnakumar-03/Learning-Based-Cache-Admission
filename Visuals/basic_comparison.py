#!/usr/bin/env python3
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd
import sys

'''

The purpose of this diagram is to show that our proposed admissioners hold up
against basic admission policies. We intentionally exclude SOTA and save such
admission algorithms for a specific comparison against SOTA.

'''

# pass the '25% Analysis' from the google sheet
df = pd.read_csv(sys.argv[1])
df.columns = df.columns.str.replace(' ', '\n', regex=False)
print(df)

optimal_col = 'Optimal'
columns_to_compare = [col for col in df.columns if col != optimal_col]

# Our models will have 'Simple' in their corresponding column name
plt.figure(figsize=(5, 2.5))
avg_diffs = df[columns_to_compare].sub(df[optimal_col], axis=0).abs().mean()
colors = ['orange' if 'Simple' in col else 'skyblue' for col in avg_diffs.index]
avg_diffs.plot(kind='bar', color=colors, edgecolor='black')

# Labels
existing_patch = mpatches.Patch(color='skyblue', label='Existing Admissioners')
proposed_patch = mpatches.Patch(color='orange', label='Our Admissioners')
plt.legend(handles=[existing_patch, proposed_patch], loc='lower left')

plt.ylabel("Average Difference")
plt.tight_layout()
plt.grid(axis='y')
plt.savefig('basic_comparison.png')
