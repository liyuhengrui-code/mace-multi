from pathlib import Path
import csv
import importlib.util
import tempfile
from collections import Counter


ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def score_rows(count=1000):
    return [{"dorts_key": f"k{i}", "parent_id": f"p{i % 200}",
             "config_type": ["reactant", "product", "ts", "F_forw", "F_rev"][i % 5],
             "force_std_mean": str(i / count), "force_std_max": str((i + 1) / count)}
            for i in range(count)]


def test_selection_uses_mean_and_excludes_p99_extremes():
    module = load_script("select_dorts_candidates")
    selected, summary = module.select_rows(score_rows(), budget=100, parent_cap=2,
                                            exclude_quantile=0.95)
    assert len(selected) == 100
    assert len({row["dorts_key"] for row in selected}) == 100
    assert summary["score_key"] == "force_std_mean"
    assert summary["extreme_selected"] == 0
    assert max(float(row["force_std_mean"]) for row in selected) < summary["excluded_threshold"]
    assert summary["middle_quantile_range"] == [0.5, 0.7]


def test_budget_doubles_and_stops_at_target():
    module = load_script("prepare_dorts_al_round")
    assert module.next_batch_size(0, 137966, 689831) == 500
    assert module.next_batch_size(500, 137966, 689331) == 500
    assert module.next_batch_size(128000, 137966, 561831) == 9966


def test_filter_score_pool_builds_exact_key_difference():
    module = load_script("filter_dorts_score_pool")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        scores = root / "scores.csv"
        excluded = root / "excluded.csv"
        output = root / "remaining.csv"
        fields = ["dorts_key", "force_std_mean", "force_std_max", "energy_std"]
        with scores.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows([
                {"dorts_key": "a", "force_std_mean": 1, "force_std_max": 2, "energy_std": 3},
                {"dorts_key": "b", "force_std_mean": 2, "force_std_max": 3, "energy_std": 4},
                {"dorts_key": "c", "force_std_mean": 3, "force_std_max": 4, "energy_std": 5},
            ])
        with excluded.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["dorts_key"])
            writer.writeheader()
            writer.writerow({"dorts_key": "b"})
        assert module.main([
            "--scores", str(scores),
            "--exclude-manifest", str(excluded),
            "--output", str(output),
            "--expected-input", "3",
            "--expected-output", "2",
        ]) == 0
        with output.open(newline="", encoding="utf-8") as handle:
            assert [row["dorts_key"] for row in csv.DictReader(handle)] == ["a", "c"]


def test_coverage_reserve_accounts_for_cumulative_selection():
    module = load_script("select_dorts_candidates")
    candidates = [
        {"dorts_key": "common", "parent_id": "p1", "config_type": "reactant",
         "formula": "H2", "force_std_mean": "0.2", "force_std_max": "0.3"},
        {"dorts_key": "missing", "parent_id": "p2", "config_type": "ts",
         "formula": "CO", "force_std_mean": "0.1", "force_std_max": "0.2"},
    ]
    current = [
        {"dorts_key": f"old-{index}", "parent_id": f"old-p{index}",
         "config_type": "reactant", "formula": "H2"}
        for index in range(5)
    ]
    selected = module._coverage_ranked(
        candidates,
        count=1,
        already=set(),
        parent_counts=Counter(),
        parent_cap=5,
        current_selected=current,
    )
    assert [row["dorts_key"] for row in selected] == ["missing"]


def test_uncertainty_error_correlation_reports_perfect_monotonic_values():
    module = load_script("analyze_dorts_uncertainty_error_correlation")
    frame = module.pd.DataFrame({"uncertainty": [1.0, 2.0, 3.0, 4.0],
                                "error": [2.0, 4.0, 6.0, 8.0]})
    result = module.correlations(frame, "uncertainty", "error")
    assert result["count"] == 4
    assert abs(result["pearson"] - 1.0) < 1e-12
    assert abs(result["spearman"] - 1.0) < 1e-12
    assert abs(result["kendall"] - 1.0) < 1e-12
