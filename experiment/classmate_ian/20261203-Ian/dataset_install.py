#!/usr/bin/env python3
"""Install the raw CPT and IFT datasets for LoRA, QPA, and EQPA.

By default, download all four datasets. Save each in Hugging Face
DatasetDict format so the same local data can be reused by all three methods.

Examples:
    python dataset_install.py
    python dataset_install.py --max-rows 1000
    python dataset_install.py --datasets openwebmath metamathqa --output-dir ~/data

Use --datasets wikitext-2-raw-v1 for the original WikiText-2 installer behavior.
Before downloading StarCoder-Python, accept access at
https://huggingface.co/datasets/bigcode/starcoderdata and authenticate with
`hf auth login` or the HF_TOKEN environment variable.
"""

import argparse
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Optional, Tuple


# Block 1. Map the paper's dataset names to upstream repositories and raw columns.
@dataclass(frozen=True)
class DatasetSpec:
    repo_id: str
    training_columns: Tuple[str, ...]
    data_dir: Optional[str] = None
    config: Optional[str] = None
    gated: bool = False
    required_splits: Tuple[str, ...] = ("train",)

FORGETTING_DATASETS = {
    "hellaswag": DatasetSpec(
        "Rowan/hellaswag", ("ctx", "endings", "label")
    ),
    "winogrande": DatasetSpec(
        "allenai/winogrande",
        ("sentence", "option1", "option2", "answer"),
        config="winogrande_xl",
    ),
    "arc-challenge": DatasetSpec(
        "allenai/ai2_arc",
        ("question", "choices", "answerKey"),
        config="ARC-Challenge",
    ),
}
PAPER_DATASETS = {
    "starcoder-python": DatasetSpec(
        "bigcode/starcoderdata", ("content",), data_dir="python", gated=True
    ),
    "openwebmath": DatasetSpec("open-web-math/open-web-math", ("text",)),
    "magicoder-evol-instruct-110k": DatasetSpec(
        "ise-uiuc/Magicoder-Evol-Instruct-110K", ("instruction", "response")
    ),
    "metamathqa": DatasetSpec("meta-math/MetaMathQA", ("query", "response")),
    "humaneval": DatasetSpec(
    "openai/openai_humaneval",
    ("task_id", "prompt", "canonical_solution", "test", "entry_point"),
    required_splits=("test",),
    ),
    "gsm8k": DatasetSpec(
        "openai/gsm8k",
        ("question", "answer"),
        config="main",
        required_splits=("train", "test"),
    ),
}
WIKITEXT_NAME = "wikitext-2-raw-v1"
DATASETS = {
    **PAPER_DATASETS,
    **FORGETTING_DATASETS,
    WIKITEXT_NAME: DatasetSpec("Salesforce/wikitext", ("text",), config=WIKITEXT_NAME),
}


# Block 2. Select datasets, local storage, and an optional smoke-test row cap.
def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--datasets", nargs="+", choices=tuple(DATASETS), default=list(DATASETS),
        help="Dataset names to install. Defaults to the four CPT/IFT datasets.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path.home() / "Desktop" / "datasets",
        help="Parent of each saved dataset directory (default: ~/Desktop/datasets).",
    )
    parser.add_argument(
        "--cache-dir", type=Path,
        help="Hugging Face cache for full downloads. Can be on a separate disk.",
    )
    parser.add_argument(
        "--max-rows", type=int,
        help="Stream only the first N training rows per CPT/IFT dataset for a smoke test.",
    )
    args = parser.parse_args(argv)
    if args.max_rows is not None:
        if args.max_rows <= 0:
            parser.error("--max-rows must be positive.")
        if WIKITEXT_NAME in args.datasets:
            parser.error("The legacy WikiText-2 option installs all splits without --max-rows.")
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.cache_dir is not None:
        args.cache_dir = str(args.cache_dir.expanduser().resolve())
    return args


# Block 3. Load the source with its original columns and split names.
def hub_options(spec):
    options = {}
    if spec.config is not None:
        options["name"] = spec.config
    if spec.data_dir is not None:
        options["data_dir"] = spec.data_dir
    if spec.gated:
        options["token"] = True
    return options


def stream_first_rows(repo_id, options, max_rows):
    from datasets import load_dataset

    source = load_dataset(repo_id, split="train", streaming=True, **options)
    yield from islice(source, max_rows)


# Block 4. Validate the result and publish it only after saving has completed.
def describe(dataset, spec):
    for name in spec.required_splits:
        if name not in dataset or len(dataset[name]) == 0:
            raise ValueError(f"Expected a nonempty {name} split.")
        missing = set(spec.training_columns) - set(dataset[name][0].keys())
        if missing:
            columns = ", ".join(sorted(missing))
            raise ValueError(f"Expected {name} columns are missing: {columns}.")
    return ", ".join(f"{name}={len(split):,} rows" for name, split in dataset.items())


def install_dataset(name, spec, output_dir, cache_dir, max_rows):
    from datasets import Dataset, DatasetDict, load_dataset, load_from_disk

    directory_name = name if max_rows is None else f"{name}-first-{max_rows}-rows"
    destination = output_dir / directory_name
    if destination.exists():
        existing = load_from_disk(str(destination))
        if not isinstance(existing, DatasetDict):
            raise ValueError(f"Expected a DatasetDict at {destination}.")
        print(f"Already installed: {destination} ({describe(existing, spec)})", flush=True)
        return

    print(f"Installing {name} from {spec.repo_id} ...", flush=True)
    options = hub_options(spec)
    if max_rows is None:
        dataset = load_dataset(spec.repo_id, cache_dir=cache_dir, **options)
        splits = describe(dataset, spec)
        with TemporaryDirectory(prefix=f".{name}-", dir=output_dir) as temporary:
            save_dataset(dataset, Path(temporary), destination)
    else:
        # Build the small Arrow dataset from the stream with a temporary local cache.
        with TemporaryDirectory(prefix=f".{name}-", dir=output_dir) as temporary:
            staging = Path(temporary)
            sample = Dataset.from_generator(
                stream_first_rows,
                gen_kwargs={"repo_id": spec.repo_id, "options": options, "max_rows": max_rows},
                cache_dir=str(staging / "cache"),
            )
            dataset = DatasetDict({"train": sample})
            splits = describe(dataset, spec)
            save_dataset(dataset, staging, destination)
    print(f"Saved: {destination} ({splits})", flush=True)


def save_dataset(dataset, staging, destination):
    # Stage on the same filesystem so a failed download/save never leaves a
    # partial dataset under the final directory name.
    saved = staging / "dataset"
    dataset.save_to_disk(str(saved))
    saved.rename(destination)


# Block 5. Run selected installations and report errors without skipping other datasets.
def main(argv=None):
    args = parse_args(argv)
    try:
        import datasets
    except ImportError as error:
        print(f"Could not import Hugging Face datasets: {error}", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    failures = []
    for name in dict.fromkeys(args.datasets):
        spec = DATASETS[name]
        try:
            install_dataset(name, spec, args.output_dir, args.cache_dir, args.max_rows)
        except Exception as error:
            failures.append(name)
            print(f"{name}: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
            if spec.gated:
                print(
                    "If this is an access error, accept the dataset terms at "
                    f"https://huggingface.co/datasets/{spec.repo_id}, then run "
                    "`hf auth login` or set HF_TOKEN using the same account.",
                    file=sys.stderr, flush=True,
                )
    if failures:
        print(f"Install failed for: {', '.join(failures)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

