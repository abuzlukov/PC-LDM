import argparse
import json
import logging
from pathlib import Path

from src.utils import load_texture_dataset
from src.grid_search import run_single_job

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run texture classification feature extraction.")
    parser.add_argument("--config", type=Path, required=True, help="Path to experiment JSON config.")
    parser.add_argument("--datasets", nargs="+", default=None, help="Filter by dataset names.")
    parser.add_argument("--runs", nargs="+", default=None, help="Filter by run names.")
    parser.add_argument("--force", action="store_true", help="Re-run jobs even if in manifest.")
    return parser.parse_args()


def main():
    args = parse_args()

    repo_root = Path(__file__).resolve().parent

    config_path = args.config if args.config.exists() else repo_root / args.config
    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)

    output_dir = Path(config["output_dir"])
    common_params = config.get("common_params", {})
    datasets_cfg = config["datasets"]
    runs_cfg = config["runs"]

    selected_runs = [
        run
        for run in runs_cfg
        if run.get("enabled", True)
        and (args.datasets is None or run["dataset"] in args.datasets)
        and (args.runs is None or run.get("name") in args.runs)
    ]

    if not selected_runs:
        logger.warning("No matching enabled runs found.")
        return

    loaded_datasets = {}

    for run in selected_runs:
        ds_name = run["dataset"]
        if ds_name not in datasets_cfg:
            raise KeyError(f"Dataset '{ds_name}' referenced in run is not defined in 'datasets'.")

        if ds_name not in loaded_datasets:
            ds_params = datasets_cfg[ds_name]
            ds_params["base_dir"] = repo_root / Path(ds_params["base_dir"]).expanduser()
            loaded_datasets[ds_name] = load_texture_dataset(
                base_dir=ds_params["base_dir"],
                patch_size=ds_params.get("patch_size"),
                crop_size=ds_params.get("crop_size"),
                file_pattern=ds_params.get("file_pattern", "*.png"),
            )

        try:
            run_single_job(
                dataset_name=ds_name,
                vignettes=loaded_datasets[ds_name],
                job_params=run,
                common_params=common_params,
                output_dir=output_dir,
                force=args.force,
            )
        except Exception:
            logger.exception("Job failed for dataset=%s, run=%s", ds_name, run.get("name"))


if __name__ == "__main__":
    main()