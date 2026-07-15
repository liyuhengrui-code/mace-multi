#!/usr/bin/env python3
"""Compare geometry and reference-force distributions for selected DORTS data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METRICS = ("max_force_eV_A", "force_rms_eV_A", "min_distance_A")


def plot_metric(pool, selected, name, output):
    finite_pool=pool[np.isfinite(pool)]; finite_selected=selected[np.isfinite(selected)]
    low,high=np.quantile(finite_pool,[0.001,0.999]); bins=np.linspace(low,high,81)
    fig,ax=plt.subplots(figsize=(7,4.5)); ax.hist(finite_pool,bins=bins,density=True,alpha=.55,label="clean pool")
    ax.hist(finite_selected,bins=bins,density=True,alpha=.55,label="selected 20%")
    ax.set_xlabel(name); ax.set_ylabel("density"); ax.legend(); fig.tight_layout(); fig.savefig(output,dpi=180); plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics-dir",type=Path,required=True)
    parser.add_argument("--selected-manifest",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--expected-pool",type=int,default=689831)
    parser.add_argument("--expected-selected",type=int,default=137966)
    args=parser.parse_args(); args.output_dir.mkdir(parents=True,exist_ok=True)
    files=sorted(args.diagnostics_dir.glob("metrics_part_*.csv.gz"))
    if not files: raise FileNotFoundError(f"no metrics_part CSV files in {args.diagnostics_dir}")
    frames=[pd.read_csv(path,usecols=["dorts_key",*METRICS]) for path in files]
    pool=pd.concat(frames,ignore_index=True); pool=pool.drop_duplicates("dorts_key")
    pool=pool[(pool["max_force_eV_A"] <= 60.0) & (pool["min_distance_A"] >= 0.65)].copy()
    if len(pool)!=args.expected_pool: raise ValueError(f"diagnostic pool count {len(pool)} != {args.expected_pool}")
    selected_manifest=pd.read_csv(args.selected_manifest,usecols=lambda name:name in {"key","dorts_key"})
    key_col="dorts_key" if "dorts_key" in selected_manifest else "key"
    selected=pool[pool["dorts_key"].isin(set(selected_manifest[key_col]))]
    if len(selected)!=args.expected_selected: raise ValueError(f"selected diagnostic count {len(selected)} != {args.expected_selected}")
    quantiles=[0,.01,.1,.25,.5,.75,.9,.99,1]; summary={"status":"passed","pool_count":len(pool),"selected_count":len(selected),"metrics":{}}
    for metric in METRICS:
        plot_metric(pool[metric].to_numpy(),selected[metric].to_numpy(),metric,args.output_dir/f"{metric}_comparison.png")
        table=pd.DataFrame({"quantile":quantiles,"pool":pool[metric].quantile(quantiles).values,
                            "selected":selected[metric].quantile(quantiles).values})
        table["delta"]=table["selected"]-table["pool"]; table.to_csv(args.output_dir/f"{metric}_quantiles.csv",index=False)
        summary["metrics"][metric]={"pool_mean":float(pool[metric].mean()),"selected_mean":float(selected[metric].mean()),
                                     "pool_p99":float(pool[metric].quantile(.99)),"selected_p99":float(selected[metric].quantile(.99))}
    (args.output_dir/"geometry_force_summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2)); return 0


if __name__=="__main__": raise SystemExit(main())
