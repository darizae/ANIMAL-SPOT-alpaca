#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import sys
import textwrap
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.pipeline_config import atomic_write_text, load_pipeline_config


TEMPLATE_CFG = textwrap.dedent(
    """\
    ######################################################################
    # ANIMAL-SPOT TRAINING CONFIG FILE
    # Generated locally by tools/training_factory.py.
    # Inline comments explain every setting so this file can be inspected,
    # copied, and adjusted directly when needed.
    ######################################################################

    ################
    ### src_dir = Directory containing the ANIMAL-SPOT source tree.
    ################
    src_dir={src_dir}

    ################
    ### debug = Enable detailed debug logging for the training run.
    ################
    debug=true

    ################
    ### data_dir = Directory containing the prepared dataset and split CSVs.
    ################
    data_dir={data_dir}

    ################
    ### cache_dir = Directory for cached spectrograms. Useful for repeated runs.
    ################
    cache_dir={cache_dir}

    ################
    ### model_dir = Directory where the final trained model is written.
    ################
    model_dir={model_dir}

    ################
    ### checkpoint_dir = Directory for intermediate training checkpoints.
    ################
    checkpoint_dir={checkpoint_dir}

    ################
    ### log_dir = Directory for training logs.
    ################
    log_dir={log_dir}

    ################
    ### summary_dir = Directory for TensorBoard summaries and figures.
    ################
    summary_dir={summary_dir}

    ################
    ### noise_dir = Optional directory with noise WAVs for augmentation.
    ### Keep this as None to disable an external noise directory.
    ################
    noise_dir=None

    ################
    ### start_from_scratch = Start a fresh run instead of restoring from a checkpoint.
    ################
    start_from_scratch=true

    ################
    ### max_train_epochs = Maximum number of training epochs.
    ################
    max_train_epochs={max_train_epochs}

    ################
    ### jit_save = Save the final model with torch.jit when true, torch.save otherwise.
    ################
    jit_save=false

    ################
    ### epochs_per_eval = Evaluate the validation split after this many epochs.
    ################
    epochs_per_eval={epochs_per_eval}

    ################
    ### batch_size = Number of training examples processed per optimizer step.
    ################
    batch_size={batch_size}

    ################
    ### num_workers = DataLoader worker processes used for loading training data.
    ################
    num_workers={num_workers}

    ################
    ### device = Requested execution device. auto prefers CUDA, then MPS, then CPU.
    ################
    device={device}

    ################
    ### lr = Initial learning rate.
    ################
    lr={lr}

    ################
    ### beta1 = Adam beta1 coefficient.
    ################
    beta1={beta1}

    ################
    ### lr_patience_epochs = Reduce the learning rate after this many stagnant epochs.
    ################
    lr_patience_epochs={lr_patience_epochs}

    ################
    ### lr_decay_factor = Multiplicative factor applied when the scheduler reduces LR.
    ################
    lr_decay_factor={lr_decay_factor}

    ################
    ### early_stopping_patience_epochs = Stop after this many stagnant epochs.
    ################
    early_stopping_patience_epochs={early_stopping_patience_epochs}

    ################
    ### filter_broken_audio = Move extremely quiet or invalid files out of the dataset when true.
    ################
    filter_broken_audio=false

    ################
    ### sequence_len = Fixed training clip length in milliseconds.
    ################
    sequence_len={sequence_len}

    ################
    ### freq_compression = Frequency compression mode used for spectrogram inputs.
    ################
    freq_compression={freq_compression}

    ################
    ### n_freq_bins = Number of frequency bins after compression.
    ################
    n_freq_bins={n_freq_bins}

    ################
    ### n_fft = FFT window size in samples.
    ################
    n_fft={n_fft}

    ################
    ### hop_length = FFT hop length in samples.
    ################
    hop_length={hop_length}

    ################
    ### sr = Audio sample rate used for training.
    ################
    sr={sr}

    ################
    ### augmentation = Enable ANIMAL-SPOT data augmentation during training.
    ################
    augmentation=true

    ################
    ### resnet = ResNet backbone depth.
    ################
    resnet={resnet}

    ################
    ### conv_kernel_size = Kernel size of the initial convolution.
    ################
    conv_kernel_size={conv_kernel_size}

    ################
    ### num_classes = Number of output classes.
    ################
    num_classes={num_classes}

    ################
    ### max_pool = Initial pooling strategy used by the network.
    ################
    max_pool={max_pool}

    ################
    ### min_max_norm = Use min-max normalization instead of the default 0/1-dB normalization.
    ################
    min_max_norm=true

    ################
    ### fmin = Minimum frequency in Hz retained in the spectrogram.
    ################
    fmin={fmin}

    ################
    ### fmax = Maximum frequency in Hz retained in the spectrogram.
    ################
    fmax={fmax}
    """
)


REQUIRED_SPLITS = ("train.csv", "val.csv", "test.csv")


def load_training_defaults() -> dict[str, object]:
    json_path = REPO_ROOT / "tools" / "train_variants.json"
    if not json_path.exists():
        raise FileNotFoundError(f"Missing training variants JSON: {json_path}")
    config = json.loads(json_path.read_text(encoding="utf-8"))
    globals_config = config.get("globals")
    if not isinstance(globals_config, dict):
        raise ValueError(f"{json_path} must contain a 'globals' object")
    return globals_config


def discover_datasets(training_data_root: Path) -> list[Path]:
    datasets = sorted(
        path for path in training_data_root.iterdir()
        if path.is_dir() and path.name.startswith("dataset_")
    )
    if not datasets:
        raise RuntimeError(f"No dataset_* folders found under {training_data_root}")
    return datasets


def validate_dataset(dataset_dir: Path) -> None:
    missing = [name for name in REQUIRED_SPLITS if not (dataset_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{dataset_dir} missing required split files: {missing}")

    referenced_files: set[Path] = set()
    for split_name in REQUIRED_SPLITS:
        split_path = dataset_dir / split_name
        for raw_line in split_path.read_text(encoding="utf-8").splitlines():
            filename = raw_line.strip()
            if not filename:
                continue
            referenced_files.add(dataset_dir / filename)

    missing_files = sorted(str(path) for path in referenced_files if not path.is_file())
    if missing_files:
        raise FileNotFoundError(
            f"{dataset_dir} references missing WAV files:\n" + "\n".join(missing_files)
        )


def variant_name(index: int, dataset_dir: Path) -> str:
    return f"v{index}_{dataset_dir.name.removeprefix('dataset_')}"


def render_training_config(
    *,
    dataset_dir: Path,
    variant: str,
    defaults: dict[str, object],
    device: str,
    num_workers: int,
    training_root: Path,
    src_dir: Path,
) -> str:
    run_root = training_root / "models" / variant
    return TEMPLATE_CFG.format(
        src_dir=src_dir,
        data_dir=dataset_dir,
        cache_dir=training_root / "cache",
        model_dir=run_root / "models",
        checkpoint_dir=run_root / "checkpoints",
        log_dir=run_root / "logs",
        summary_dir=run_root / "summaries",
        max_train_epochs=defaults["max_train_epochs"],
        epochs_per_eval=defaults["epochs_per_eval"],
        batch_size=defaults["batch_size"],
        num_workers=num_workers,
        device=device,
        lr=defaults["lr"],
        beta1=defaults["beta1"],
        lr_patience_epochs=defaults["lr_patience_epochs"],
        lr_decay_factor=defaults["lr_decay_factor"],
        early_stopping_patience_epochs=defaults["early_stopping_patience_epochs"],
        sequence_len=defaults["sequence_len"],
        freq_compression=defaults["freq_compression"],
        n_freq_bins=defaults["n_freq_bins"],
        n_fft=defaults["n_fft"],
        hop_length=defaults["hop_length"],
        sr=defaults["sr"],
        resnet=defaults["resnet"],
        conv_kernel_size=defaults["conv_kernel_size"],
        num_classes=defaults["num_classes"],
        max_pool=defaults["max_pool"],
        fmin=defaults["fmin"],
        fmax=defaults["fmax"],
    )


def prune_stale_configs(cfg_root: Path, expected_variants: set[str]) -> list[Path]:
    removed: list[Path] = []
    if not cfg_root.exists():
        return removed
    for path in sorted(cfg_root.iterdir()):
        if path.is_dir() and path.name not in expected_variants:
            shutil.rmtree(path)
            removed.append(path)
    return removed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prune", action="store_true", help="Remove stale generated cfg directories.")
    args = parser.parse_args(argv)

    config = load_pipeline_config()
    defaults = load_training_defaults()
    training_data_root = config.training_data_root
    if not training_data_root.is_dir():
        raise FileNotFoundError(f"TRAINING_DATA_ROOT not found: {training_data_root}")

    datasets = discover_datasets(training_data_root)
    for dataset_dir in datasets:
        validate_dataset(dataset_dir)

    cfg_root = REPO_ROOT / "TRAINING" / "cfg"
    cfg_root.mkdir(parents=True, exist_ok=True)

    written_paths: list[Path] = []
    expected_variants: set[str] = set()
    for index, dataset_dir in enumerate(datasets, start=1):
        variant = variant_name(index, dataset_dir)
        expected_variants.add(variant)
        cfg_dir = cfg_root / variant
        cfg_path = cfg_dir / "alpaca_server.cfg"
        rendered = render_training_config(
            dataset_dir=dataset_dir.resolve(),
            variant=variant,
            defaults=defaults,
            device=config.device,
            num_workers=config.num_workers,
            training_root=config.training_root,
            src_dir=config.src_dir,
        )
        atomic_write_text(cfg_path, rendered)
        written_paths.append(cfg_path)

    removed = prune_stale_configs(cfg_root, expected_variants) if args.prune else []

    print(f"Generated {len(written_paths)} training config file(s):")
    for path in written_paths:
        print(path.relative_to(REPO_ROOT))
    if removed:
        print("Pruned stale config directories:")
        for path in removed:
            print(path.relative_to(REPO_ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
