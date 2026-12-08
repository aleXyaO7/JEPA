"""Summarise ablation eval logs: success rate mean +- std over seeds per condition x offset.

  python summarize_ablation.py results/ablation/eval/h1 [results/ablation/eval/h3 ...]
Writes <dir>/summary.json and prints a markdown table.
"""
import collections
import glob
import json
import os
import re
import sys

import numpy as np

for d in sys.argv[1:]:
    res = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(d, '*.log'))):
        m = re.search(r"'success_rate': ([\d.]+)", open(f, errors='ignore').read())
        if m:
            key = re.sub(r'__seed\d+$', '', os.path.basename(f)[:-4])
            res[key].append(float(m.group(1)))
    out = {k: {'mean': float(np.mean(v)), 'std': float(np.std(v)), 'per_seed': v} for k, v in res.items()}
    json.dump(out, open(os.path.join(d, 'summary.json'), 'w'), indent=2)
    print(f'## {d}\n| condition | offset | success % (mean ± std over seeds) | seeds |\n|---|---|---|---|')
    for k, v in sorted(out.items()):
        cond, off = k.rsplit('__offset', 1)
        print(f"| {cond} | {off} | {v['mean']:.1f} ± {v['std']:.1f} | {len(v['per_seed'])} |")
