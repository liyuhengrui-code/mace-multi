import argparse
from pathlib import Path
from typing import Optional

import torch

from mace import data
from mace.data.atomic_data import get_data_loader
from mace.mace_module import PotentialModule
from mace.tools.committee_uncertainty import (
    score_committee_uncertainty,
    sort_uncertainty_records,
    summarize_uncertainty_records,
    write_uncertainty_summary,
    write_uncertainty_records,
)
from mace.tools.utils import AtomicNumberTable


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export committee uncertainty scores for screening structures.",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to a trained PotentialModule Lightning checkpoint.",
    )
    parser.add_argument(
        "--data_dir",
        required=True,
        help="Path to a sharded HDF5 dataset directory to score.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output .jsonl or .csv file for uncertainty records.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Batch size for scoring.",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Device used for scoring.",
    )
    parser.add_argument(
        "--format",
        dest="file_format",
        choices=("jsonl", "csv"),
        default=None,
        help="Output format. Defaults to csv for .csv paths, otherwise jsonl.",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=None,
        help="Only export the top K structures by uncertainty_score.",
    )
    parser.add_argument(
        "--summary-output",
        dest="summary_output",
        default=None,
        help=(
            "Output JSON file for uncertainty distribution statistics. "
            "Defaults to <output-stem>.summary.json."
        ),
    )
    parser.add_argument(
        "--no-summary",
        dest="write_summary",
        action="store_false",
        default=True,
        help="Do not write uncertainty distribution summary JSON.",
    )
    return parser


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    return build_arg_parser().parse_args(argv)


def default_summary_output_path(output_path: Path) -> Path:
    return output_path.with_name(f"{output_path.stem}.summary.json")


def run(args: argparse.Namespace):
    device = torch.device(args.device)
    module = PotentialModule.load_from_checkpoint(
        args.checkpoint,
        map_location=args.device,
    )
    model = module.potential
    if hasattr(model, "to"):
        model.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False

    z_table = AtomicNumberTable([int(z) for z in model.atomic_numbers.tolist()])
    dataset = data.dataset_from_sharded_hdf5(
        str(args.data_dir),
        r_max=float(model.r_max),
        z_table=z_table,
        heads=None,
        head=None,
    )
    data_loader = get_data_loader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
    )

    records = score_committee_uncertainty(model, data_loader, device=device)
    if getattr(args, "write_summary", True):
        output_path_for_summary = Path(args.output)
        summary_output = getattr(args, "summary_output", None)
        summary_path = (
            Path(summary_output)
            if summary_output
            else default_summary_output_path(output_path_for_summary)
        )
        summary = summarize_uncertainty_records(records)
        write_uncertainty_summary(summary, summary_path)
        print(f"Wrote uncertainty summary to {summary_path}")

    records = sort_uncertainty_records(records, top_k=args.top_k)
    output_path = write_uncertainty_records(
        records,
        Path(args.output),
        file_format=args.file_format,
    )
    print(f"Wrote {len(records)} uncertainty records to {output_path}")
    return records


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
