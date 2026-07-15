#!/usr/bin/env python3
"""Compare the final DORTS AL selection against the cleaned training pool."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ELEMENT_RE = re.compile(r"[A-Z][a-z]?")


def element_presence(frame: pd.DataFrame) -> pd.Series:
    counts = {}
    for formula in frame["formula"].fillna(""):
        for element in set(ELEMENT_RE.findall(str(formula))): counts[element] = counts.get(element, 0) + 1
    return pd.Series(counts, dtype=float).sort_index()


def comparison_table(pool: pd.Series, selected: pd.Series, pool_n: int, selected_n: int) -> pd.DataFrame:
    index = pool.index.union(selected.index)
    result = pd.DataFrame({"pool_count":pool.reindex(index,fill_value=0),
                           "selected_count":selected.reindex(index,fill_value=0)})
    result["pool_fraction"] = result["pool_count"] / pool_n
    result["selected_fraction"] = result["selected_count"] / selected_n
    result["fraction_delta"] = result["selected_fraction"] - result["pool_fraction"]
    return result


def bar_plot(table: pd.DataFrame, title: str, output: Path) -> None:
    x=np.arange(len(table)); width=.4
    fig,ax=plt.subplots(figsize=(max(7,len(table)*.7),4.5))
    ax.bar(x-width/2,table["pool_fraction"],width,label="clean pool")
    ax.bar(x+width/2,table["selected_fraction"],width,label="selected 20%")
    ax.set_xticks(x,table.index,rotation=45,ha="right"); ax.set_ylabel("fraction"); ax.set_title(title); ax.legend()
    fig.tight_layout(); fig.savefig(output,dpi=180); plt.close(fig)


def normalized_entropy(counts: pd.Series) -> float:
    values = counts.to_numpy(dtype=float)
    values = values[values > 0]
    if len(values) <= 1:
        return 0.0
    probabilities = values / values.sum()
    return float(-(probabilities * np.log(probabilities)).sum() / np.log(len(values)))


def parent_frequency_plot(pool_counts: pd.Series, selected_counts: pd.Series, output: Path) -> None:
    selected_counts = selected_counts.reindex(pool_counts.index, fill_value=0)
    pool_values = pool_counts.to_numpy(dtype=float) + 1.0
    selected_values = selected_counts.to_numpy(dtype=float) + 1.0
    maximum = int(max(pool_values.max(), selected_values.max()))
    bins = np.geomspace(1, maximum + 1, 50)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(pool_values, bins=bins, density=True, alpha=.55, label="clean pool")
    ax.hist(selected_values, bins=bins, density=True, alpha=.55, label="selected 20%")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("1 + structures per parent / reaction family")
    ax.set_ylabel("parent density")
    ax.legend()
    fig.tight_layout(); fig.savefig(output, dpi=180); plt.close(fig)


def uncertainty_plot(pool: pd.Series, selected: pd.Series, name: str, output: Path) -> None:
    finite_pool = pool[np.isfinite(pool)].to_numpy(dtype=float)
    finite_selected = selected[np.isfinite(selected)].to_numpy(dtype=float)
    low, high = np.quantile(finite_pool, [0.001, 0.999])
    bins = np.linspace(low, high, 81)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(finite_pool, bins=bins, density=True, alpha=.55, label="clean pool")
    ax.hist(finite_selected, bins=bins, density=True, alpha=.55, label="selected 20%")
    ax.set_xlabel(f"zero-shot {name}")
    ax.set_ylabel("density")
    ax.legend()
    fig.tight_layout(); fig.savefig(output, dpi=180); plt.close(fig)


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-manifest",type=Path,required=True)
    parser.add_argument("--selected-manifest",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--target-count",type=int,default=137966)
    parser.add_argument("--uncertainty-scores",type=Path)
    parser.add_argument("--uncertainty-key",default="force_std_mean")
    args=parser.parse_args(); args.output_dir.mkdir(parents=True,exist_ok=True)
    pool=pd.read_csv(args.pool_manifest); selected=pd.read_csv(args.selected_manifest)
    pool_key=pool["dorts_key"] if "dorts_key" in pool else pool["key"]
    selected_key=selected["dorts_key"] if "dorts_key" in selected else selected["key"]
    assert len(pool)==689831 and pool_key.nunique()==len(pool)
    assert len(selected)==args.target_count and selected_key.nunique()==len(selected)
    assert set(selected_key).issubset(set(pool_key))

    config=comparison_table(pool["config_type"].value_counts(),selected["config_type"].value_counts(),len(pool),len(selected))
    config.to_csv(args.output_dir/"config_type_comparison.csv"); bar_plot(config,"DORTS config type distribution",args.output_dir/"config_type_comparison.png")
    elements=comparison_table(element_presence(pool),element_presence(selected),len(pool),len(selected))
    elements.to_csv(args.output_dir/"element_presence_comparison.csv"); bar_plot(elements,"Element presence per structure",args.output_dir/"element_presence_comparison.png")

    pool_parents = pool["parent_id"].value_counts()
    selected_parents = selected["parent_id"].value_counts()
    parents = comparison_table(pool_parents, selected_parents, len(pool), len(selected))
    parents["selection_rate"] = parents["selected_count"] / parents["pool_count"]
    parents.sort_values(["pool_count", "selected_count"], ascending=False).to_csv(
        args.output_dir/"parent_reaction_family_comparison.csv"
    )
    top_parent_ids = pool_parents.head(30).index
    bar_plot(
        parents.loc[top_parent_ids],
        "Top parent / reaction-family distribution",
        args.output_dir/"top_parent_reaction_family_comparison.png",
    )
    parent_frequency_plot(
        pool_parents,
        selected_parents,
        args.output_dir/"parent_reaction_family_frequency.png",
    )

    atom_min = int(min(pool["n_atoms"].min(), selected["n_atoms"].min()))
    atom_max = int(max(pool["n_atoms"].max(), selected["n_atoms"].max()))
    bins = np.arange(atom_min - 0.5, atom_max + 1.5, 1.0)
    fig,ax=plt.subplots(figsize=(7,4.5)); ax.hist(pool["n_atoms"],bins=bins,density=True,alpha=.55,label="clean pool")
    ax.hist(selected["n_atoms"],bins=bins,density=True,alpha=.55,label="selected 20%")
    ax.set_xlabel("number of atoms"); ax.set_ylabel("density"); ax.legend(); fig.tight_layout()
    fig.savefig(args.output_dir/"n_atoms_distribution.png",dpi=180); plt.close(fig)

    if "selection_round" in selected:
        rounds=selected["selection_round"].value_counts().sort_index(); rounds.rename("count").to_csv(args.output_dir/"selection_round_counts.csv")
    if "selection_bucket" in selected:
        buckets=selected["selection_bucket"].value_counts(); buckets.rename("count").to_csv(args.output_dir/"selection_bucket_counts.csv")
    uncertainty_summary = None
    if args.uncertainty_scores:
        scores = pd.read_csv(args.uncertainty_scores, usecols=["dorts_key", args.uncertainty_key])
        if len(scores) != len(pool) or scores["dorts_key"].nunique() != len(scores):
            raise ValueError("uncertainty score table must contain one unique row per cleaned-pool structure")
        if set(scores["dorts_key"]) != set(pool_key):
            raise ValueError("uncertainty score keys must exactly match the cleaned training pool")
        selected_scores = scores[scores["dorts_key"].isin(set(selected_key))]
        if len(selected_scores) != len(selected):
            raise ValueError("selected uncertainty score count does not match selected manifest")
        quantiles = [0, .01, .1, .25, .5, .75, .9, .99, 1]
        uncertainty_table = pd.DataFrame({
            "quantile": quantiles,
            "pool": scores[args.uncertainty_key].quantile(quantiles).values,
            "selected": selected_scores[args.uncertainty_key].quantile(quantiles).values,
        })
        uncertainty_table["delta"] = uncertainty_table["selected"] - uncertainty_table["pool"]
        uncertainty_table.to_csv(args.output_dir/"zero_shot_uncertainty_quantiles.csv", index=False)
        uncertainty_plot(
            scores[args.uncertainty_key],
            selected_scores[args.uncertainty_key],
            args.uncertainty_key,
            args.output_dir/"zero_shot_uncertainty_distribution.png",
        )
        uncertainty_summary = {
            "source": str(args.uncertainty_scores.resolve()),
            "metric": args.uncertainty_key,
            "pool_mean": float(scores[args.uncertainty_key].mean()),
            "selected_mean": float(selected_scores[args.uncertainty_key].mean()),
            "pool_p99": float(scores[args.uncertainty_key].quantile(.99)),
            "selected_p99": float(selected_scores[args.uncertainty_key].quantile(.99)),
        }

    summary={"status":"passed","pool_count":len(pool),"selected_count":len(selected),
             "selected_fraction":len(selected)/len(pool),"pool_unique_parents":int(pool["parent_id"].nunique()),
             "selected_unique_parents":int(selected["parent_id"].nunique()),
             "parent_coverage_fraction":float(selected["parent_id"].nunique()/pool["parent_id"].nunique()),
             "pool_parent_normalized_entropy":normalized_entropy(pool_parents),
             "selected_parent_normalized_entropy":normalized_entropy(selected_parents),
             "pool_top10_parent_fraction":float(pool_parents.head(10).sum()/len(pool)),
             "selected_top10_parent_fraction":float(selected_parents.head(10).sum()/len(selected)),
             "pool_n_atoms_quantiles":pool["n_atoms"].quantile([0,.25,.5,.75,.9,.99,1]).to_dict(),
             "selected_n_atoms_quantiles":selected["n_atoms"].quantile([0,.25,.5,.75,.9,.99,1]).to_dict(),
             "max_abs_config_fraction_delta":float(config["fraction_delta"].abs().max()),
             "max_abs_element_fraction_delta":float(elements["fraction_delta"].abs().max()),
             "zero_shot_uncertainty":uncertainty_summary}
    (args.output_dir/"distribution_summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2)); return 0


if __name__=="__main__": raise SystemExit(main())
