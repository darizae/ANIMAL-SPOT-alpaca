from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


DEFAULT_ENV: dict[str, str] = {
    "DATA_ROOT": "data",
    "TRAINING_CORPUS": "training_corpus_v1",
    "BENCHMARK_CORPUS": "benchmark_corpus_v1",
    "TRAINING_DATA_ROOT": "data/training_corpus_v1",
    "TRAINING_ROOT": "TRAINING/runs",
    "BENCHMARK_ROOT": "BENCHMARK",
    "SRC_DIR": "ANIMAL-SPOT",
    "RF_MODEL": "RANDOM_FOREST/models/rf_actually_with_logits_neg1.pkl",
    "DEVICE": "auto",
    "JOBS": "1",
    "NUM_WORKERS": "0",
    "RF_THRESHOLD": "0.40",
    "RF_NFFT": "2048",
    "RF_HOP": "1024",
    "RF_NMFCC": "13",
    "INCLUDE_DELTAS": "1",
}

PATH_ENV_KEYS = {
    "DATA_ROOT",
    "TRAINING_DATA_ROOT",
    "TRAINING_ROOT",
    "BENCHMARK_ROOT",
    "SRC_DIR",
    "RF_MODEL",
    "BENCHMARK_CORPUS_BASE",
}
DEVICE_CHOICES = {"auto", "cpu", "cuda", "mps"}
_ENV_VAR_PATTERN = re.compile(r"\$(\w+)|\$\{([^}]+)\}")


class DeviceResolutionError(RuntimeError):
    pass


@dataclass(frozen=True)
class DeviceSelection:
    requested: str
    resolved: str


@dataclass(frozen=True)
class PipelineConfig:
    repo_root: Path
    data_root: Path
    training_corpus: str
    benchmark_corpus: str
    training_data_root: Path
    training_corpus_root: Path
    benchmark_corpus_root: Path
    benchmark_corpus_base: Path
    training_root: Path
    benchmark_root: Path
    src_dir: Path
    rf_model: Path
    device: str
    jobs: int
    num_workers: int
    rf_threshold: float
    rf_nfft: int
    rf_hop: int
    rf_nmfcc: int
    include_deltas: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "repo_root": str(self.repo_root),
            "data_root": str(self.data_root),
            "training_corpus": self.training_corpus,
            "benchmark_corpus": self.benchmark_corpus,
            "training_data_root": str(self.training_data_root),
            "training_corpus_root": str(self.training_corpus_root),
            "benchmark_corpus_root": str(self.benchmark_corpus_root),
            "benchmark_corpus_base": str(self.benchmark_corpus_base),
            "training_root": str(self.training_root),
            "benchmark_root": str(self.benchmark_root),
            "src_dir": str(self.src_dir),
            "rf_model": str(self.rf_model),
            "device": self.device,
            "jobs": self.jobs,
            "num_workers": self.num_workers,
            "rf_threshold": self.rf_threshold,
            "rf_nfft": self.rf_nfft,
            "rf_hop": self.rf_hop,
            "rf_nmfcc": self.rf_nmfcc,
            "include_deltas": self.include_deltas,
        }


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _strip_optional_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def _expand_value(value: str, env: Mapping[str, str]) -> str:
    def replace(match: re.Match[str]) -> str:
        key = match.group(1) or match.group(2)
        return env.get(key, match.group(0))

    return _ENV_VAR_PATTERN.sub(replace, value)


def parse_dotenv(
    path: Path,
    *,
    repo_root_path: Path | None = None,
    base_env: Mapping[str, str] | None = None,
) -> OrderedDict[str, str]:
    repo_root_path = repo_root_path or repo_root()
    merged_env = dict(base_env or {})
    merged_env.setdefault("REPO_ROOT", str(repo_root_path))
    parsed: OrderedDict[str, str] = OrderedDict()
    if not path.exists():
        return parsed
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, raw_value = line.split("=", 1)
        key = key.strip()
        value = _strip_optional_quotes(raw_value.strip())
        value = _expand_value(value, {**merged_env, **parsed})
        parsed[key] = value
    return parsed


def load_repo_env(
    *,
    repo_root_path: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> OrderedDict[str, str]:
    repo_root_path = repo_root_path or repo_root()
    return parse_dotenv(
        repo_root_path / ".env",
        repo_root_path=repo_root_path,
        base_env=environ or os.environ,
    )


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value: {value!r}")


def resolve_repo_path(value: str | os.PathLike[str], repo_root_path: Path | None = None) -> Path:
    repo_root_path = repo_root_path or repo_root()
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = repo_root_path / path
    return path.resolve()


def _pick_config_value(
    key: str,
    *,
    overrides: Mapping[str, Any],
    environ: Mapping[str, str],
    dotenv_values: Mapping[str, str],
) -> Any:
    if key in overrides and overrides[key] is not None:
        return overrides[key]
    if key in environ and environ[key] != "":
        return environ[key]
    if key in dotenv_values and dotenv_values[key] != "":
        return dotenv_values[key]
    return DEFAULT_ENV[key]


def load_pipeline_config(
    *,
    overrides: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
    repo_root_path: Path | None = None,
) -> PipelineConfig:
    repo_root_path = repo_root_path or repo_root()
    overrides = dict(overrides or {})
    environ = dict(environ or os.environ)
    dotenv_values = load_repo_env(repo_root_path=repo_root_path, environ=environ)

    values: dict[str, Any] = {}
    for key in DEFAULT_ENV:
        values[key] = _pick_config_value(
            key,
            overrides=overrides,
            environ=environ,
            dotenv_values=dotenv_values,
        )

    if "BENCHMARK_CORPUS_BASE" in overrides and overrides["BENCHMARK_CORPUS_BASE"] is not None:
        benchmark_corpus_base_value = overrides["BENCHMARK_CORPUS_BASE"]
    elif "BENCHMARK_CORPUS_BASE" in environ and environ["BENCHMARK_CORPUS_BASE"] != "":
        benchmark_corpus_base_value = environ["BENCHMARK_CORPUS_BASE"]
    elif "BENCHMARK_CORPUS_BASE" in dotenv_values and dotenv_values["BENCHMARK_CORPUS_BASE"] != "":
        benchmark_corpus_base_value = dotenv_values["BENCHMARK_CORPUS_BASE"]
    else:
        benchmark_corpus_base_value = values["DATA_ROOT"]

    resolved_paths = {
        key: resolve_repo_path(str(values[key]), repo_root_path)
        for key in PATH_ENV_KEYS - {"BENCHMARK_CORPUS_BASE"}
    }
    benchmark_corpus_base = resolve_repo_path(str(benchmark_corpus_base_value), repo_root_path)
    data_root = resolved_paths["DATA_ROOT"]
    training_corpus = str(values["TRAINING_CORPUS"])
    benchmark_corpus = str(values["BENCHMARK_CORPUS"])
    training_corpus_root = data_root / training_corpus
    benchmark_corpus_root = benchmark_corpus_base / benchmark_corpus

    jobs = int(values["JOBS"])
    if jobs < 1:
        raise ValueError(f"JOBS must be >= 1, got {jobs}")
    num_workers = int(values["NUM_WORKERS"])
    if num_workers < 0:
        raise ValueError(f"NUM_WORKERS must be >= 0, got {num_workers}")

    device = str(values["DEVICE"]).lower()
    if device not in DEVICE_CHOICES:
        raise ValueError(f"Unsupported device request: {device}")

    return PipelineConfig(
        repo_root=repo_root_path,
        data_root=data_root,
        training_corpus=training_corpus,
        benchmark_corpus=benchmark_corpus,
        training_data_root=resolved_paths["TRAINING_DATA_ROOT"],
        training_corpus_root=training_corpus_root,
        benchmark_corpus_root=benchmark_corpus_root,
        benchmark_corpus_base=benchmark_corpus_base,
        training_root=resolved_paths["TRAINING_ROOT"],
        benchmark_root=resolved_paths["BENCHMARK_ROOT"],
        src_dir=resolved_paths["SRC_DIR"],
        rf_model=resolved_paths["RF_MODEL"],
        device=device,
        jobs=jobs,
        num_workers=num_workers,
        rf_threshold=float(values["RF_THRESHOLD"]),
        rf_nfft=int(values["RF_NFFT"]),
        rf_hop=int(values["RF_HOP"]),
        rf_nmfcc=int(values["RF_NMFCC"]),
        include_deltas=_coerce_bool(values["INCLUDE_DELTAS"]),
    )


def resolve_device(
    requested: str | None,
    *,
    torch_module: Any,
    no_cuda: bool | None = None,
) -> DeviceSelection:
    if requested is None:
        requested = "cpu" if no_cuda is False else "auto"
    requested = requested.lower()
    if requested not in DEVICE_CHOICES:
        raise DeviceResolutionError(f"Unsupported device request: {requested}")

    has_cuda = bool(torch_module.cuda.is_available())
    has_mps = bool(
        hasattr(torch_module, "backends")
        and hasattr(torch_module.backends, "mps")
        and torch_module.backends.mps.is_available()
    )

    if requested == "cpu":
        return DeviceSelection(requested="cpu", resolved="cpu")
    if requested == "cuda":
        if not has_cuda:
            raise DeviceResolutionError("Requested device 'cuda' is unavailable.")
        return DeviceSelection(requested="cuda", resolved="cuda")
    if requested == "mps":
        if not has_mps:
            raise DeviceResolutionError("Requested device 'mps' is unavailable.")
        return DeviceSelection(requested="mps", resolved="mps")
    if has_cuda:
        return DeviceSelection(requested="auto", resolved="cuda")
    if has_mps:
        return DeviceSelection(requested="auto", resolved="mps")
    return DeviceSelection(requested="auto", resolved="cpu")


def parse_key_value_config(path: Path) -> OrderedDict[str, str]:
    config: OrderedDict[str, str] = OrderedDict()
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        lower_value = value.lower()
        if lower_value == "true":
            config[key] = ""
        elif lower_value == "false":
            continue
        else:
            config[key] = value
    return config


def config_to_argv(config: Mapping[str, str], *, skip_keys: set[str] | None = None) -> list[str]:
    argv: list[str] = []
    skip_keys = skip_keys or set()
    for key, value in config.items():
        if key in skip_keys:
            continue
        argv.append(f"--{key}")
        if value != "":
            argv.append(str(value))
    return argv


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=path.parent,
        delete=False,
    ) as handle:
        handle.write(text)
        temp_path = Path(handle.name)
    temp_path.replace(path)


def atomic_write_json(path: Path, data: Mapping[str, Any]) -> None:
    atomic_write_text(path, json.dumps(data, indent=2))


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def benchmark_variant_tag(seq_len: float, hop: float, threshold: float) -> str:
    return f"len{int(seq_len * 1000):03d}_hop{int(hop * 1000):03d}_th{int(threshold * 100):02d}"


def validate_benchmark_variants(variants: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tags: set[str] = set()
    validated: list[dict[str, Any]] = []
    for variant in variants:
        seq_len = float(variant["seq_len"])
        hop = float(variant["hop"])
        threshold = float(variant["threshold"])
        if seq_len <= 0:
            raise ValueError(f"seq_len must be > 0, got {seq_len}")
        if hop <= 0:
            raise ValueError(f"hop must be > 0, got {hop}")
        if hop > seq_len:
            raise ValueError(f"hop must be <= seq_len, got hop={hop}, seq_len={seq_len}")
        if not 0 <= threshold <= 1:
            raise ValueError(f"threshold must be within [0, 1], got {threshold}")
        tag = benchmark_variant_tag(seq_len, hop, threshold)
        if tag in tags:
            raise ValueError(f"Duplicate benchmark variant tag: {tag}")
        tags.add(tag)
        validated.append({"seq_len": seq_len, "hop": hop, "threshold": threshold, "tag": tag})
    return validated
