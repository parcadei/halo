"""The offline preparation tool's run around the bake, behind ``scripts/before_training/prepare_dataset.py``:
arguments, input, staging and the publish to a local path, S3 or the Hub."""

import contextlib
import hashlib
import json
import logging
import mmap
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field

import pyarrow as pa
import pyarrow.parquet as pq
import transformers
from accelerate import PartialState
from datasets import Dataset, DatasetDict
from datasets.table import InMemoryTable
from filelock import FileLock, Timeout
from huggingface_hub import HfApi, upload_folder
from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError
from transformers import AutoConfig, AutoProcessor, AutoTokenizer, PreTrainedTokenizer

try:
    import gigatoken
except ImportError:
    gigatoken = None

from halo.checkpoint.atomic import DISPLACED_SUFFIX, clear_staging_path
from halo.data.collators.collator_rules import reject_unpackable_family
from halo.data.conversation import TEMPLATE_COLUMN_KNOBS
from halo.data.pipeline.coordinated_map import (
    _PACK_BATCH_ROWS,
    dataset_num_proc_override,
    ensure_cache_dir,
    resolve_map_num_proc,
    run_load_rank_first,
    scratch_dataset_maps,
)
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.preprocessed import preparation as _preparation_module
from halo.data.preprocessed.metadata import PreprocessedDatasetMetadata, PreprocessingConfig
from halo.data.preprocessed.native_text_engine import (
    build_2list_i32_ipc_templates,
    ensure_bpe_lib_async,
    is_compiler_available,
    is_native_bpe_eligible_json,
    stream_parquet_bpe_bfd_to_ipc_native,
)
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.shard_index import write_stamped_sidecar
from halo.data.preprocessed.text_batch import (
    _get_awkward,
    _try_resolve_native_bpe_model,
    start_bfd_planner_pool,
    start_hf_parity_session,
)
from halo.data.render_columns import reject_missing_render_column
from halo.data.sources.loading import (
    _PARQUET_CODEC_MAP,
    _parquet_content_fingerprint_from_mm,
    _scan_parquet_column_pages,
    _unpack_string_column_pages,
    load_dataset_from_source,
    split_train_test,
    start_overlapped_local_parquet_load,
)
from halo.data.sources.paths import EVAL_SPLIT_NAMES, METADATA_FILE, parse_dataset_destination, parse_s3_uri
from halo.data.sources.s3_client import S3Client
from halo.data.vlm_detection import VLM_IMAGE_COLUMNS
from halo.data.vlm_render import apply_image_pixel_bounds
from halo.hardware import available_cpu_count
from halo.model_loading.tokenizer_setup import (
    adopt_tokenizer_chat_template,
    reject_unrendered_reasoning_effort,
    resolve_tokenizer,
    set_run_chat_template,
)

logger = logging.getLogger(__name__)

# CPUs the bake's default worker count leaves to the tool's own process and the host.
_BAKE_RESERVED_CPUS = 2


@dataclass
class PrepareDatasetArguments:
    """The tool's own flags; the bake's are :class:`PreprocessingConfig`'s."""

    input: str = field(metadata={"help": "Input dataset: an S3 URI, a Hub ID or a local path."})
    output: str = field(metadata={"help": "Destination: an S3 URI, hf://org/name or a local path."})
    test_size: float | None = field(
        default=None, metadata={"help": "Fraction of a single-split input held out as the test split."}
    )
    private: bool = field(default=False, metadata={"help": "Make a Hub dataset private."})
    overwrite: bool = field(default=False, metadata={"help": "Replace an existing output."})
    dry_run: bool = field(default=False, metadata={"help": "Show what would be done without processing."})
    verbose: bool = field(default=False, metadata={"help": "Log at DEBUG."})
    allow_cross_document_linear_attention: bool = field(
        default=False,
        metadata={
            "help": "Bake --pack_sequences rows for a model whose linear-attention layers or other sequence mixers "
            "receive no document boundary. Training them takes the same opt-in; off, the bake is refused as training "
            "would refuse its rows."
        },
    )


def bake_num_proc() -> int:
    """``HALO_DATASET_NUM_PROC``, else every CPU but :data:`_BAKE_RESERVED_CPUS`: the tool runs alone on its host, so
    the training default's share and cap would idle most of a large one."""
    override = dataset_num_proc_override()
    return override if override is not None else max(1, available_cpu_count() - _BAKE_RESERVED_CPUS)


def apply_tokenizer_overrides(tokenizer, config: PreprocessingConfig) -> None:
    """Apply recorded pad/eos/bos/chat-template overrides, then guarantee a pad token; both load paths share it."""
    if config.pad_token:
        tokenizer.pad_token = config.pad_token
    if config.eos_token:
        tokenizer.eos_token = config.eos_token
    if config.bos_token:
        tokenizer.bos_token = config.bos_token
    if config.chat_template:
        set_run_chat_template(tokenizer, config.chat_template)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token


# Preserves test monkeypatching of ``AutoTokenizer`` or ``start_hf_parity_session`` on this module.
_DEFAULT_AUTO_TOKENIZER = AutoTokenizer
_DEFAULT_START_HF_PARITY_SESSION = start_hf_parity_session
_TOKENIZERS_BACKEND = getattr(transformers, "TokenizersBackend", None)
_TOKENIZER_OVERRIDE_FILES = ("special_tokens_map.json", "added_tokens.json", "chat_template.json")
_DEFERRED_UNSET = object()
# Config keys that mutate the loaded Rust tokenizer inside TokenizersBackend.__init__; any presence forces eager load.
_DISQUALIFYING_DEFERRED_TOK_KEYS = frozenset(
    {
        "added_tokens_decoder",
        "fix_mistral_regex",
        "post_processor",
        "tokenizer_truncation",
        "tokenizer_padding",
        "add_bos_token",
        "add_eos_token",
        "model_specific_special_tokens",
    }
)


if _TOKENIZERS_BACKEND is not None:

    class _DeferredLocalTokenizersBackend(_TOKENIZERS_BACKEND):
        """Clean local ``TokenizersBackend`` that defers Rust JSON parse until first HF backend access.

        For raw-text ``gigatoken`` runs, parity is verified against an isolated ``tokenizers.Tokenizer`` child process
        overlapping ``gigatoken`` initialization; any HF backend access, mutation, or parity fallback materializes the
        full ``TokenizersBackend`` in-place with identical attributes.
        """

        @classmethod
        def _create_deferred(cls, tok_json_path: str, init_kwargs: dict) -> "_DeferredLocalTokenizersBackend":
            obj = cls.__new__(cls)
            special_map = dict.fromkeys(cls.SPECIAL_TOKENS_ATTRIBUTES)
            for attr in cls.SPECIAL_TOKENS_ATTRIBUTES:
                val = init_kwargs.get(attr)
                if val is not None:
                    special_map[attr] = val
            raw_extra = init_kwargs.get("extra_special_tokens")
            if raw_extra is None:
                raw_extra = init_kwargs.get("additional_special_tokens")
            extra_tokens = list(raw_extra) if raw_extra is not None else []
            set_raw = object.__setattr__
            set_raw(obj, "_halo_deferred", True)
            set_raw(obj, "_halo_deferred_tok_json_path", tok_json_path)
            set_raw(obj, "_halo_deferred_init_kwargs", dict(init_kwargs))
            set_raw(obj, "_halo_tokenizer_json_path", tok_json_path)
            set_raw(obj, "_halo_verified_vocab_size", None)
            set_raw(obj, "_halo_verified_eos_id", _DEFERRED_UNSET)
            set_raw(obj, "_special_tokens_map", special_map)
            set_raw(obj, "_extra_special_tokens", extra_tokens)
            set_raw(obj, "name_or_path", init_kwargs.get("name_or_path", ""))
            set_raw(obj, "chat_template", init_kwargs.get("chat_template"))
            set_raw(obj, "split_special_tokens", False)
            set_raw(obj, "verbose", bool(init_kwargs.get("verbose", False)))
            return obj

        def _materialize(self) -> None:
            if not self.__dict__.get("_halo_deferred", False):
                return
            tok_json_path = self.__dict__["_halo_deferred_tok_json_path"]
            init_kwargs = dict(self.__dict__["_halo_deferred_init_kwargs"])
            gt_tok = self.__dict__.get("_halo_gigatoken")
            gt_source_path = self.__dict__.get("_halo_gigatoken_source_path")
            hf_session = self.__dict__.get("_halo_hf_parity_session")
            bfd_pool = self.__dict__.get("_halo_bfd_planner_pool")
            object.__setattr__(self, "_halo_deferred", False)
            try:
                _TOKENIZERS_BACKEND.__init__(self, tokenizer_file=tok_json_path, **init_kwargs)
            except BaseException:
                object.__setattr__(self, "_halo_deferred", True)
                raise
            backend = self._tokenizer
            object.__setattr__(self, "_halo_tokenizer_json_path", tok_json_path)
            object.__setattr__(self, "_halo_tokenizer_backend_id", id(backend))
            if gt_tok is not None and gt_source_path == tok_json_path:
                object.__setattr__(self, "_halo_gigatoken", gt_tok)
                object.__setattr__(self, "_halo_gigatoken_source_path", gt_source_path)
                object.__setattr__(self, "_halo_gigatoken_backend_id", id(backend))
            if hf_session is not None:
                object.__setattr__(self, "_halo_hf_parity_session", hf_session)
            if bfd_pool is not None:
                object.__setattr__(self, "_halo_bfd_planner_pool", bfd_pool)

        @property
        def backend_tokenizer(self):
            if self.__dict__.get("_halo_deferred", False):
                self._materialize()
            return self._tokenizer

        def __len__(self) -> int:
            if self.__dict__.get("_halo_deferred", False):
                verified = self.__dict__.get("_halo_verified_vocab_size")
                if verified is not None:
                    return verified
                self._materialize()
            return super().__len__()

        def __getattr__(self, key: str):
            if self.__dict__.get("_halo_deferred", False):
                if key == "eos_token_id":
                    verified_eos = self.__dict__.get("_halo_verified_eos_id", _DEFERRED_UNSET)
                    if verified_eos is not _DEFERRED_UNSET:
                        return verified_eos
                if key in self.SPECIAL_TOKENS_ATTRIBUTES or key == "extra_special_tokens":
                    return super().__getattr__(key)
                self._materialize()
                return getattr(self, key)
            return super().__getattr__(key)

        def __setattr__(self, key: str, value) -> None:
            if self.__dict__.get("_halo_deferred", False):
                if key.startswith("_halo_"):
                    object.__setattr__(self, key, value)
                    return
                self._materialize()
            super().__setattr__(key, value)

        def __getstate__(self) -> dict:
            if self.__dict__.get("_halo_deferred", False):
                self._materialize()
            state = self.__dict__.copy()
            for transient in (
                "_halo_hf_parity_session",
                "_halo_bfd_planner_pool",
                "_halo_gigatoken",
                "_halo_gigatoken_source_path",
                "_halo_gigatoken_backend_id",
                "_halo_native_bpe",
                "_halo_native_bpe_source_path",
            ):
                state.pop(transient, None)
            return state

    _DEFERRED_LOCAL_TOKENIZER_CLS: type | None = _DeferredLocalTokenizersBackend
else:
    _DEFERRED_LOCAL_TOKENIZER_CLS = None


def is_deferred_local_tokenizer(tokenizer: object) -> bool:
    """Whether ``tokenizer`` is an unmaterialized ``_DeferredLocalTokenizersBackend`` instance."""
    return (
        _DEFERRED_LOCAL_TOKENIZER_CLS is not None
        and type(tokenizer) is _DEFERRED_LOCAL_TOKENIZER_CLS
        and bool(tokenizer.__dict__.get("_halo_deferred", False))
    )


def _has_serialized_added_token(value: object) -> bool:
    """Whether ``value`` carries a serialized ``AddedToken`` dict that needs ``AutoTokenizer`` deserialization."""
    if isinstance(value, dict):
        return "__type" in value or any(_has_serialized_added_token(v) for v in value.values())
    if isinstance(value, list):
        return any(_has_serialized_added_token(item) for item in value)
    return False


def _can_defer_local_tokenizer(config: PreprocessingConfig, init_kwargs: dict) -> bool:
    """Whether a clean local ``TokenizersBackend`` can defer HF JSON parsing to an overlapped parity child."""
    if (
        _DEFERRED_LOCAL_TOKENIZER_CLS is None
        or (gigatoken is None and not is_compiler_available())
        or getattr(config, "is_vlm", False)
        or getattr(config, "mode", None) != "text"
        or getattr(config, "train_on_completions_only", False)
        or getattr(config, "tokenizer_backend", "hf") != "hf"
    ):
        return False
    if (
        getattr(config, "pad_token", None)
        or getattr(config, "eos_token", None)
        or getattr(config, "bos_token", None)
        or getattr(config, "chat_template", None)
    ):
        return False
    if init_kwargs.get("split_special_tokens", False):
        return False
    if any(key in init_kwargs for key in _DISQUALIFYING_DEFERRED_TOK_KEYS):
        return False
    if not isinstance(init_kwargs.get("pad_token"), str):
        return False
    named_attrs = set(_DEFERRED_LOCAL_TOKENIZER_CLS.SPECIAL_TOKENS_ATTRIBUTES)
    for key, val in init_kwargs.items():
        if key in named_attrs:
            if val is not None and not isinstance(val, str):
                return False
        elif key in ("extra_special_tokens", "additional_special_tokens"):
            if val is not None and not (isinstance(val, (list, tuple)) and all(isinstance(t, str) for t in val)):
                return False
        elif key.endswith("_token"):
            return False
    return True


def _try_fast_load_local_tokenizer(config: PreprocessingConfig) -> PreTrainedTokenizer | None:
    """Direct ``TokenizersBackend`` load for clean local ``tokenizer.json`` directories, skipping redundant JSON passes."""
    model_dir = getattr(config, "model_name_or_path", None)
    if (
        _TOKENIZERS_BACKEND is None
        or AutoTokenizer is not _DEFAULT_AUTO_TOKENIZER
        or getattr(config, "trust_remote_code", False)
        or not isinstance(model_dir, str)
        or not os.path.isdir(model_dir)
    ):
        return None
    tok_cfg_path = os.path.join(model_dir, "tokenizer_config.json")
    tok_json_path = os.path.join(model_dir, "tokenizer.json")
    if not (os.path.isfile(tok_cfg_path) and os.path.isfile(tok_json_path)):
        return None
    if any(os.path.exists(os.path.join(model_dir, name)) for name in _TOKENIZER_OVERRIDE_FILES):
        return None
    try:
        with open(tok_cfg_path, encoding="utf-8") as fh:
            tok_cfg = json.load(fh)
        if not isinstance(tok_cfg, dict):
            return None
        if (
            tok_cfg.get("tokenizer_class") != "TokenizersBackend"
            or tok_cfg.get("backend", "tokenizers") != "tokenizers"
        ):
            return None
        if "auto_map" in tok_cfg or _has_serialized_added_token(tok_cfg):
            return None
        init_kwargs = {k: v for k, v in tok_cfg.items() if k not in ("tokenizer_class", "backend")}
        chat_template_path = os.path.join(model_dir, "chat_template.jinja")
        if "chat_template" not in init_kwargs and os.path.isfile(chat_template_path):
            with open(chat_template_path, encoding="utf-8") as fh:
                init_kwargs["chat_template"] = fh.read()
        init_kwargs["name_or_path"] = model_dir
        if _can_defer_local_tokenizer(config, init_kwargs):
            if is_compiler_available() and is_native_bpe_eligible_json(tok_json_path):
                ensure_bpe_lib_async()
            return _DEFERRED_LOCAL_TOKENIZER_CLS._create_deferred(tok_json_path, init_kwargs)
        return _TOKENIZERS_BACKEND(tokenizer_file=tok_json_path, **init_kwargs)
    except Exception:
        return None


def _record_local_tokenizer_source(tokenizer: object, model_dir: str) -> None:
    """Attach the clean local ``tokenizer.json`` path on this instance (never cached across loads)."""
    if is_deferred_local_tokenizer(tokenizer) or not os.path.isdir(model_dir):
        return
    tok_json_path = os.path.join(model_dir, "tokenizer.json")
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None and os.path.isfile(tok_json_path):
        with contextlib.suppress(AttributeError, TypeError):
            tokenizer._halo_tokenizer_json_path = tok_json_path
            tokenizer._halo_tokenizer_backend_id = id(backend)


def _gigatoken_prefetch_path(config: PreprocessingConfig) -> str | None:
    """Local ``tokenizer.json`` eligible for overlapped ``gigatoken`` construction during raw-text bakes."""
    model_dir = getattr(config, "model_name_or_path", None)
    if (
        gigatoken is None
        or getattr(config, "is_vlm", False)
        or getattr(config, "mode", None) != "text"
        or getattr(config, "train_on_completions_only", False)
        or not isinstance(model_dir, str)
        or not os.path.isdir(model_dir)
    ):
        return None
    tok_json_path = os.path.join(model_dir, "tokenizer.json")
    return tok_json_path if os.path.isfile(tok_json_path) else None


def _try_load_gigatoken_from_json(tok_json_path: str) -> object | None:
    """Best-effort ``gigatoken.Tokenizer`` construction (plus awkward import warm) from a local ``tokenizer.json``."""
    try:
        gt_tok = gigatoken.Tokenizer(tok_json_path)
        _get_awkward()
        return gt_tok
    except Exception:
        return None


def _attach_prefetched_gigatoken(tokenizer: object, gt_tokenizer: object | None, tok_json_path: str) -> None:
    """Attach a per-instance prefetched ``gigatoken.Tokenizer`` when ``tokenizer`` loaded that same backend."""
    if gt_tokenizer is None:
        return
    if is_deferred_local_tokenizer(tokenizer):
        if tokenizer.__dict__.get("_halo_deferred_tok_json_path") != tok_json_path:
            return
        with contextlib.suppress(AttributeError, TypeError):
            tokenizer._halo_gigatoken = gt_tokenizer
            tokenizer._halo_gigatoken_source_path = tok_json_path
        return
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        return
    with contextlib.suppress(AttributeError, TypeError):
        tokenizer._halo_gigatoken = gt_tokenizer
        tokenizer._halo_gigatoken_source_path = tok_json_path
        tokenizer._halo_gigatoken_backend_id = id(backend)


def _pretrained_kwargs(config: PreprocessingConfig) -> dict[str, bool]:
    """``from_pretrained`` kwargs; pins ``local_files_only=True`` on local directories to skip Hub probes."""
    kwargs: dict[str, bool] = {"trust_remote_code": config.trust_remote_code}
    if os.path.isdir(config.model_name_or_path):
        kwargs["local_files_only"] = True
    return kwargs


def load_tokenizer(config: PreprocessingConfig) -> PreTrainedTokenizer:
    logger.info(f"Loading tokenizer from {config.model_name_or_path}")
    tokenizer = _try_fast_load_local_tokenizer(config)
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(config.model_name_or_path, **_pretrained_kwargs(config))
    apply_tokenizer_overrides(tokenizer, config)
    _record_local_tokenizer_source(tokenizer, config.model_name_or_path)

    if not is_deferred_local_tokenizer(tokenizer):
        logger.info(f"Tokenizer vocab size: {len(tokenizer)}")
    logger.info(f"Pad token: {tokenizer.pad_token}")
    logger.info(f"EOS token: {tokenizer.eos_token}")

    return tokenizer


_DEFAULT_LOAD_TOKENIZER = load_tokenizer


def load_vlm_processor(config: PreprocessingConfig):
    logger.info(f"Loading VLM processor from {config.model_name_or_path}")
    processor = AutoProcessor.from_pretrained(config.model_name_or_path, **_pretrained_kwargs(config))
    apply_image_pixel_bounds(processor, config.min_pixels, config.max_pixels)
    tokenizer = resolve_tokenizer(processor)
    apply_tokenizer_overrides(tokenizer, config)
    adopt_tokenizer_chat_template(processor)

    logger.info(f"VLM processor type: {type(processor).__name__}")
    logger.info(f"Tokenizer vocab size: {len(tokenizer)}")

    return processor


def load_input_dataset(args: PrepareDatasetArguments) -> DatasetDict:
    """A DatasetDict with a ``train`` split, its test split cut by ``test_size`` when set."""
    logger.info(f"Loading dataset from {args.input}")

    dataset = load_dataset_from_source(args.input)

    if isinstance(dataset, Dataset):
        if args.test_size:
            logger.info(f"Creating train/test split with test_size={args.test_size}")
            dataset = split_train_test(dataset, args.test_size)
        else:
            logger.info("No test split, using entire dataset as train")
            dataset = DatasetDict({"train": dataset})
    elif "train" not in dataset:
        # Only train and test are baked, so a split set without train would publish an artifact holding no rows.
        raise ValueError(
            f"{args.input} has no 'train' split ({sorted(dataset)}). Point --input at the split to "
            "prepare: an '@<split>' suffix on a Hub ID, or the split's own directory of a saved DatasetDict."
        )
    elif args.test_size:
        # The most common input form loads as a DatasetDict; splitting only a bare Dataset would drop --test_size.
        held_out = [name for name in EVAL_SPLIT_NAMES if name in dataset]
        if held_out:
            raise ValueError(
                f"--test_size was given but {args.input} already carries an eval split ({held_out}). "
                "Drop the flag, or point --input at the train split alone."
            )
        logger.info(f"Creating train/test split with test_size={args.test_size}")
        dataset = DatasetDict({**dataset, **split_train_test(dataset["train"], args.test_size)})

    for split, ds in dataset.items():
        logger.info(f"  {split}: {len(ds)} examples")
        if ds.column_names:
            logger.info(f"    columns: {ds.column_names}")

    return dataset


_DEFAULT_LOAD_INPUT_DATASET = load_input_dataset


def require_declared_columns(dataset: DatasetDict, config: PreprocessingConfig, source: str) -> None:
    """Refuse a column knob naming no column of the baked splits, before a map worker dies on a bare ``KeyError`` or an
    optional column is silently left out."""
    rendered = "text_field" if config.mode == "text" else "conversation_field"
    for knob in (rendered, *TEMPLATE_COLUMN_KNOBS, "images_field"):
        column = getattr(config, knob)
        if column:
            reject_missing_render_column(dataset, source, knob, column)


def save_to_s3(output_dir: str, s3_uri: str, overwrite: bool = False):
    logger.info(f"Uploading to S3: {s3_uri}")
    bucket, key = parse_s3_uri(s3_uri)
    S3Client(bucket=bucket).push_folder(output_dir, key, subfolder=None, overwrite=overwrite, show_progress=True)
    logger.info(f"Uploaded to {s3_uri}")


def stage_local_output(dest: str, overwrite: bool = False) -> str:
    """The sibling of ``dest`` a local output bakes into, on its filesystem so the publish is a rename. An existing
    ``dest`` without ``overwrite`` raises here, before the bake."""
    if os.path.exists(dest) and not overwrite:
        raise FileExistsError(f"Output path already exists: {dest}. Use --overwrite to replace.")
    return clear_staging_path(dest)


def stage_remote_output(output_type: str, output_key: str, scratch: str, args: PrepareDatasetArguments) -> str:
    """The directory an S3 or Hub output bakes into, beside ``scratch``. The destination is probed first, so an existing
    one without ``--overwrite``, and on S3 a missing bucket or credentials that may not read it, raise before the bake;
    credentials that may read but not write fail at the upload."""
    if output_type == "s3":
        bucket, key = parse_s3_uri(args.output)
        exists = S3Client(bucket=bucket).exists(key)
    else:
        exists = HfApi().repo_exists(output_key, repo_type="dataset")
    if exists and not args.overwrite:
        raise FileExistsError(f"Dataset already exists at {args.output}. Use --overwrite to replace.")
    return clear_staging_path(scratch)


def publish_local_output(staged: str, dest: str) -> None:
    """Swap the baked ``staged`` tree in as ``dest`` whole: removing the old one first, a run dying mid-write would
    leave a partial tree whose ``metadata.json`` still reads as preprocessed."""
    previous = clear_staging_path(dest, DISPLACED_SUFFIX)
    rotated = os.path.exists(dest)
    if rotated:
        os.rename(dest, previous)
    try:
        os.rename(staged, dest)
    except OSError:
        # Never leave the destination missing while the old dataset sits under a scratch name.
        if rotated:
            os.rename(previous, dest)
        raise
    shutil.rmtree(previous, ignore_errors=True)
    logger.info(f"Saved to {dest}")


def save_to_hf_hub(output_dir: str, repo_id: str, private: bool = False):
    """Upload the staged dataset to the Hub, ``metadata.json`` (the completion marker) cleared first and uploaded
    last, so an interrupted upload reads as raw rather than as a truncated preprocessed dataset. The old bake's files
    the new one lacks go with the upload."""
    logger.info(f"Uploading to HuggingFace Hub: {repo_id}")

    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", private=private, exist_ok=True)

    with contextlib.suppress(EntryNotFoundError, RepositoryNotFoundError):
        api.delete_file(METADATA_FILE, repo_id=repo_id, repo_type="dataset")

    upload_folder(
        folder_path=output_dir,
        repo_id=repo_id,
        repo_type="dataset",
        ignore_patterns=[METADATA_FILE],
        # A sharded bake replaced by an unsharded one would otherwise keep its shard index, which the loader reads
        # first. The dataset card stays.
        delete_patterns=["dataset_dict.json", "train/*", "test/*"],
    )
    api.upload_file(
        path_or_fileobj=os.path.join(output_dir, METADATA_FILE),
        path_in_repo=METADATA_FILE,
        repo_id=repo_id,
        repo_type="dataset",
    )
    logger.info(f"Uploaded to https://huggingface.co/datasets/{repo_id}")


def publish_remote_output(staged: str, output_type: str, output_key: str, args: PrepareDatasetArguments) -> None:
    """Upload ``staged`` and remove it. A failed upload keeps it and names it: only the upload is left to redo."""
    try:
        if output_type == "s3":
            save_to_s3(staged, args.output, args.overwrite)
        else:
            save_to_hf_hub(staged, output_key, args.private)
    except Exception as e:
        finish = (
            f" `python scripts/before_training/s3.py push {staged} {args.output} --overwrite` finishes the publish."
            if output_type == "s3"
            else ""
        )
        raise RuntimeError(
            f"Publishing the bake to {args.output} failed ({type(e).__name__}: {e}). The baked dataset is kept at "
            f"{staged} until the next run to this output.{finish}"
        ) from e
    shutil.rmtree(staged)


def bake_scratch_path(destination: str) -> str:
    """The directory a bake holds intermediate maps in, named after the destination so a rerun reaps a killed one's."""
    return os.path.join(ensure_cache_dir(), f"prepare-dataset-{hashlib.md5(destination.encode()).hexdigest()}")


def bake(
    dataset: DatasetDict, tokenizer_or_processor, config: PreprocessingConfig, output_dir: str, scratch: str
) -> None:
    """Every intermediate map writes ``scratch``, cleared of a killed bake's first and removed afterwards, since no
    later run re-reads them."""
    logger.info(f"Processing dataset into {output_dir}")
    shutil.rmtree(scratch, ignore_errors=True)
    with scratch_dataset_maps(scratch):
        metadata = preprocess_dataset(
            dataset=dataset, tokenizer_or_processor=tokenizer_or_processor, config=config, output_dir=output_dir
        )["metadata"]

    logger.info("=" * 60)
    logger.info("Preprocessing Complete")
    logger.info("=" * 60)
    logger.info(f"Train examples: {metadata.total_train_examples}")
    logger.info(f"Test examples: {metadata.total_test_examples}")
    logger.info(f"Num shards: {metadata.num_shards}")
    if config.is_vlm:
        logger.info(f"VLM mode: {metadata.is_vlm}")
        logger.info(f"Has pixel_values: {metadata.has_pixel_values}")
    else:
        logger.info(f"Packed: {metadata.packed}")
    logger.info("=" * 60)


_DEFAULT_BAKE = bake
_DEFAULT_PREPROCESS_DATASET = preprocess_dataset
_STREAM_INT32_MAX = (1 << 31) - 1


def _try_stream_bake_local_parquet_native(
    args: PrepareDatasetArguments,
    config: PreprocessingConfig,
    tokenizer,
    staged: str,
) -> bool:
    """Zero-materialization C99 streaming Parquet -> Snappy/ZSTD -> SIMD BPE -> BFD -> direct ``writev`` Arrow IPC."""
    if (
        not isinstance(args.input, str)
        or not args.input.lower().endswith(".parquet")
        or not os.path.isfile(args.input)
        or args.test_size is not None
        or not getattr(config, "pack_sequences", False)
        or getattr(config, "packing_strategy", None) != "bfd"
        or getattr(config, "num_shards", 1) != 1
        or getattr(config, "is_vlm", False)
        or getattr(config, "mode", None) != "text"
        or getattr(config, "train_on_completions_only", False)
        or getattr(config, "images_field", None)
        or any(getattr(config, knob, None) for knob in TEMPLATE_COLUMN_KNOBS)
    ):
        return False

    try:
        pf = pq.ParquetFile(args.input)
        meta = pf.metadata
        if meta.num_row_groups != 1 or meta.num_rows <= 0:
            return False
        rg = meta.row_group(0)
        arrow_schema = pf.schema_arrow
        pq_schema = pf.schema
        if len(arrow_schema) != rg.num_columns or len(pq_schema) != rg.num_columns:
            return False
        col_names = arrow_schema.names
        if config.text_field not in col_names or any(name in VLM_IMAGE_COLUMNS for name in col_names):
            return False
        col_idx = col_names.index(config.text_field)
        field = arrow_schema.field(col_idx)
        col_meta = rg.column(col_idx)
        pq_col = pq_schema.column(col_idx)
        is_str = pa.types.is_string(field.type)
        is_large_str = pa.types.is_large_string(field.type)
        codec_key = col_meta.compression
        if not (
            (is_str or is_large_str)
            and codec_key in _PARQUET_CODEC_MAP
            and pq_col.max_repetition_level == 0
            and pq_col.max_definition_level in (0, 1)
            and (
                pq_col.max_definition_level == 0
                or (
                    col_meta.statistics is not None
                    and col_meta.statistics.has_null_count
                    and col_meta.statistics.null_count == 0
                )
            )
        ):
            return False
        codec_name = _PARQUET_CODEC_MAP[codec_key]
        if codec_name not in (None, "snappy", "zstd"):
            return False
    except (OSError, ValueError, pa.ArrowException):
        return False

    reject_unrendered_reasoning_effort(tokenizer, config.reasoning_effort_field)
    list_i32 = pa.list_(pa.int32())
    empty_ds = Dataset(
        InMemoryTable(pa.table({"input_ids": pa.array([], type=list_i32), "seq_lengths": pa.array([], type=list_i32)}))
    )
    templates = build_2list_i32_ipc_templates(empty_ds._data.table.schema)
    if templates is None:
        return False
    schema_hdr, rb_tmpl = templates

    has_def = pq_col.max_definition_level == 1
    col_start = col_meta.dictionary_page_offset if col_meta.has_dictionary_page else col_meta.data_page_offset
    col_end = col_start + col_meta.total_compressed_size
    num_proc = resolve_map_num_proc(config.num_proc)
    split_special_tokens = bool(getattr(tokenizer, "split_special_tokens", False))

    with open(args.input, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as file_mm:
        mv = memoryview(file_mm)
        try:
            pages = _scan_parquet_column_pages(mv, col_start, col_end, meta.num_rows, min_pages=1)
            if pages is None:
                return False
            has_dict = bool(pages) and pages[0][0][0] == 2
            plain_start = 1 if has_dict else 0
            while plain_start < len(pages) and pages[plain_start][0][0] == 0 and pages[plain_start][0][3][1] != 0:
                plain_start += 1
            dict_pages = pages[:plain_start]
            plain_pages = pages[plain_start:]
            if any(h[0] != 0 or h[3][1] != 0 for h, _, _ in plain_pages):
                return False

            # Overlap 128-bit file content fingerprint with dict-prefix decode (zero wall-clock cost).
            with ThreadPoolExecutor(max_workers=1) as fp_pool:
                fp_future = fp_pool.submit(_parquet_content_fingerprint_from_mm, file_mm)
                dict_arr: pa.Array | None = None
                if dict_pages:
                    codec = pa.Codec(codec_name) if codec_name is not None else None
                    raw_dict: list[pa.Buffer] = []
                    for hdr, s, e in dict_pages:
                        smv = mv[s:e]
                        try:
                            if codec is None:
                                raw_dict.append(pa.py_buffer(smv.tobytes()))
                            else:
                                raw_dict.append(codec.decompress(pa.py_buffer(smv), int(hdr[1])))
                        finally:
                            smv.release()
                    dict_chunked = _unpack_string_column_pages(
                        dict_pages, raw_dict, is_large=is_large_str, has_def_levels=has_def
                    )
                    if dict_chunked is None:
                        return False
                    dict_arr = dict_chunked.combine_chunks()
                file_fp = fp_future.result()

            page_comp_offs = [s for _, s, _ in plain_pages]
            page_comp_lens = [e - s for _, s, e in plain_pages]
            page_uncomp_lens = [int(h[1]) for h, _, _ in plain_pages]
            page_n_vals = [int(h[3][0]) for h, _, _ in plain_pages]
            page_row_starts: list[int] = []
            cur_row = len(dict_arr) if dict_arr is not None else 0
            for nv in page_n_vals:
                page_row_starts.append(cur_row)
                cur_row += nv
            if cur_row != meta.num_rows:
                return False

            logger.info(f"Loading dataset from {args.input}")
            logger.info("No test split, using entire dataset as train")
            logger.info(f"  train: {meta.num_rows} examples")
            logger.info(f"    columns: {col_names}")
            logger.info(f"Processing dataset into {staged}")
            logger.info(f"Tokenizing and packing train split ({meta.num_rows} examples)...")

            train_dir = os.path.join(staged, "train")

            def _run_stream():
                native_model = _try_resolve_native_bpe_model(
                    tokenizer, split_special_tokens=split_special_tokens, num_proc=num_proc
                )
                if native_model is None:
                    return None
                eos_id = native_model.eos_id if is_deferred_local_tokenizer(tokenizer) else tokenizer.eos_token_id
                add_eos = config.append_eos and eos_id is not None
                if eos_id is not None and not (0 <= eos_id <= _STREAM_INT32_MAX):
                    return None
                os.makedirs(train_dir, exist_ok=True)
                streamed = stream_parquet_bpe_bfd_to_ipc_native(
                    native_model,
                    file_buf=file_mm,
                    codec_name=codec_name,
                    has_def_levels=has_def,
                    page_comp_offs=page_comp_offs,
                    page_comp_lens=page_comp_lens,
                    page_uncomp_lens=page_uncomp_lens,
                    page_n_vals=page_n_vals,
                    page_row_starts=page_row_starts,
                    dict_arr=dict_arr,
                    n_docs=meta.num_rows,
                    seq_length=config.max_length,
                    batch_rows=_PACK_BATCH_ROWS,
                    eos_id=eos_id,
                    add_eos=add_eos,
                    num_proc=num_proc,
                    out_dir=train_dir,
                    schema_hdr=schema_hdr,
                    rb_tmpl=rb_tmpl,
                )
                if streamed is None:
                    shutil.rmtree(train_dir, ignore_errors=True)
                    return None
                total_bins, total_kept, shard_files = streamed
                if meta.num_rows > 0 and total_kept == 0:
                    raise ValueError(
                        f"Every example in the 'train' split was dropped during tokenization "
                        f"({meta.num_rows} → 0). The usual cause is a wrong field name (check conversation_field / text_field) "
                        f"or an assistant_message_template that does not match the rendered assistant turn, "
                        f"not max_length={config.max_length}. Inspect one raw example against the config."
                    )
                report_rejected_rows(
                    meta.num_rows,
                    total_kept,
                    f"tokenization of 'train' (rows over max_length={config.max_length})",
                )
                return total_bins, total_kept, shard_files, native_model.backend_hash, eos_id

            stream_res = run_load_rank_first(_run_stream, operation_name="tokenizing and packing train")
            if stream_res is None:
                return False
            total_bins, total_kept, shard_files, backend_hash, eos_id = stream_res
        finally:
            mv.release()

    if not shard_files:
        shutil.rmtree(staged, ignore_errors=True)
        return False

    fp_payload = (
        f"ds:{file_fp}|{meta.num_rows}|{total_kept}|{config.text_field}"
        f"|{config.max_length}|{config.append_eos}|bfd|{eos_id}|{split_special_tokens}|{backend_hash}"
    )
    fingerprint = hashlib.sha256(fp_payload.encode("utf-8")).hexdigest()[:32]
    state = {
        "_data_files": [{"filename": fname} for fname in shard_files],
        "_fingerprint": fingerprint,
        "_format_columns": None,
        "_format_kwargs": {},
        "_format_type": None,
        "_output_all_columns": False,
        "_split": "train",
    }
    with open(os.path.join(train_dir, "state.json"), "w", encoding="utf-8") as state_fh:
        json.dump(state, state_fh, indent=2, sort_keys=True)
    empty_ds._info.write_to_directory(train_dir)
    with open(os.path.join(staged, "dataset_dict.json"), "w", encoding="utf-8") as dict_fh:
        json.dump({"splits": ["train"]}, dict_fh)

    metadata = PreprocessedDatasetMetadata(
        model_name=config.model_name_or_path,
        tokenizer_vocab_size=len(tokenizer),
        rendered_chat_template=None,
        eos_token_ids=None,
        final_turn_closer_ids=None,
        max_length=config.max_length,
        packed=True,
        packing_strategy="bfd",
        train_on_completions_only=False,
        is_vlm=False,
        has_pixel_values=False,
        num_shards=1,
        total_train_examples=total_bins,
        total_test_examples=0,
        config=asdict(config),
    )
    write_stamped_sidecar(os.path.join(staged, METADATA_FILE), metadata)
    logger.info(f"Saved metadata to {os.path.join(staged, METADATA_FILE)}")
    logger.info("=" * 60)
    logger.info("Preprocessing Complete")
    logger.info("=" * 60)
    logger.info(f"Train examples: {metadata.total_train_examples}")
    logger.info(f"Test examples: {metadata.total_test_examples}")
    logger.info(f"Num shards: {metadata.num_shards}")
    logger.info(f"Packed: {metadata.packed}")
    logger.info("=" * 60)
    return True


def run_dataset_preparation(args: PrepareDatasetArguments, config: PreprocessingConfig) -> None:
    """Refused under a multi-process launch and while another run bakes the same output; a dry run stops after the
    summary. The destination is checked before the input loads; a local output is baked beside it and swapped in."""
    state = PartialState()
    if state.num_processes > 1:
        # The publish does not coordinate: every rank would push one artifact to one S3 key, directory or Hub repo.
        sys.exit(
            f"prepare_dataset.py is a single-process tool but was launched with {state.num_processes} "
            "processes. Launch it with plain python, not torchrun/accelerate."
        )

    # Output-side classification: a bare "org/name" stays local; only an explicit hf:// uploads.
    output_type, output_bucket, output_key = parse_dataset_destination(args.output)

    if args.allow_cross_document_linear_attention and not config.pack_sequences:
        raise ValueError("--allow_cross_document_linear_attention needs --pack_sequences: only packed rows cross.")
    if (
        not getattr(config, "is_vlm", False)
        and getattr(config, "mode", None) == "text"
        and is_compiler_available()
        and isinstance(getattr(config, "model_name_or_path", None), str)
        and os.path.isdir(config.model_name_or_path)
        and is_native_bpe_eligible_json(os.path.join(config.model_name_or_path, "tokenizer.json"))
    ):
        ensure_bpe_lib_async()
    if config.pack_sequences:
        hf_config = AutoConfig.from_pretrained(config.model_name_or_path, **_pretrained_kwargs(config))
        reject_unpackable_family(
            hf_config,
            allow_cross_document_linear_attention=args.allow_cross_document_linear_attention,
            flag="--pack_sequences",
        )

    logger.info("=" * 60)
    logger.info(f"Dataset Preprocessing ({'VLM' if config.is_vlm else 'Text SFT'})")
    logger.info("=" * 60)
    logger.info(f"Input: {args.input}")
    logger.info(f"Output: {args.output} (type: {output_type})")
    logger.info(f"Model: {config.model_name_or_path}")
    logger.info(f"Max length: {config.max_length}")
    if not config.is_vlm:
        logger.info(f"Pack sequences: {config.pack_sequences}")
    logger.info(f"Num shards: {config.num_shards}")
    logger.info("=" * 60)

    if args.dry_run:
        logger.info("DRY RUN - no changes will be made")
        return

    # The parsed key, not args.output: the parser strips a file:// prefix and an S3 key's trailing slashes, so every
    # spelling of one output takes one lock.
    if output_type == "local":
        destination = os.path.abspath(output_key)
    elif output_type == "s3":
        destination = f"s3://{output_bucket}/{output_key}"
    else:
        destination = args.output
    scratch = bake_scratch_path(destination)
    try:
        held = FileLock(f"{scratch}.lock").acquire(timeout=0)
    except Timeout:
        sys.exit(
            f"Another prepare_dataset.py is baking {args.output}: two bakes of one output remove each other's scratch "
            "and staged output. Wait for it to finish, or bake to another --output."
        )
    with held:
        if output_type == "local":
            staged = stage_local_output(destination, args.overwrite)
        else:
            staged = stage_remote_output(output_type, output_key, scratch, args)
        load_model = load_vlm_processor if config.is_vlm else load_tokenizer
        local_tok_json = (
            os.path.join(config.model_name_or_path, "tokenizer.json")
            if (
                not getattr(config, "is_vlm", False)
                and getattr(config, "mode", None) == "text"
                and not getattr(config, "train_on_completions_only", False)
                and isinstance(config.model_name_or_path, str)
                and os.path.isdir(config.model_name_or_path)
            )
            else None
        )
        if local_tok_json is not None and not os.path.isfile(local_tok_json):
            local_tok_json = None
        use_native_bpe = (
            local_tok_json is not None
            and load_model is _DEFAULT_LOAD_TOKENIZER
            and load_input_dataset is _DEFAULT_LOAD_INPUT_DATASET
            and AutoTokenizer is _DEFAULT_AUTO_TOKENIZER
            and start_hf_parity_session is _DEFAULT_START_HF_PARITY_SESSION
            and _DEFERRED_LOCAL_TOKENIZER_CLS is not None
            and getattr(config, "tokenizer_backend", "hf") == "hf"
            and not config.trust_remote_code
            and not config.pad_token
            and not config.eos_token
            and not config.bos_token
            and not config.chat_template
            and is_compiler_available()
            and is_native_bpe_eligible_json(local_tok_json)
        )
        prefetch_gt_path = None if use_native_bpe else _gigatoken_prefetch_path(config)
        launch_hf_parity = (
            prefetch_gt_path is not None
            and load_model is _DEFAULT_LOAD_TOKENIZER
            and AutoTokenizer is _DEFAULT_AUTO_TOKENIZER
            and _DEFERRED_LOCAL_TOKENIZER_CLS is not None
            and getattr(config, "tokenizer_backend", "hf") == "hf"
            and not config.trust_remote_code
            and not config.pad_token
            and not config.eos_token
            and not config.bos_token
            and not config.chat_template
        )
        launch_bfd_pool = (
            not use_native_bpe
            and not getattr(config, "is_vlm", False)
            and getattr(config, "mode", None) == "text"
            and getattr(config, "pack_sequences", False)
            and getattr(config, "packing_strategy", None) == "bfd"
            and not getattr(config, "train_on_completions_only", False)
            and getattr(config, "tokenizer_backend", "hf") == "hf"
        )
        launch_overlapped_parquet = (
            prefetch_gt_path is not None
            and load_model is _DEFAULT_LOAD_TOKENIZER
            and load_input_dataset is _DEFAULT_LOAD_INPUT_DATASET
            and AutoTokenizer is _DEFAULT_AUTO_TOKENIZER
            and args.test_size is None
        )
        bfd_pool = None
        hf_parity_session = None
        parquet_session = None
        tokenizer_or_processor = None
        try:
            if use_native_bpe:
                # Native C99 Tekken BPE + fused BFD run in-process without forks, gigatoken, or awkward.
                tokenizer_or_processor = load_model(config)
                can_stream_local = (
                    output_type == "local"
                    and bake is _DEFAULT_BAKE
                    and preprocess_dataset is _DEFAULT_PREPROCESS_DATASET
                    and _preparation_module.tokenize_dataset is _preparation_module._DEFAULT_TOKENIZE_DATASET
                    and _preparation_module.coordinated_pack is _preparation_module._DEFAULT_COORDINATED_PACK
                )
                if can_stream_local:
                    try:
                        if _try_stream_bake_local_parquet_native(args, config, tokenizer_or_processor, staged):
                            publish_local_output(staged, destination)
                            logger.info("Done!")
                            return
                    except BaseException:
                        shutil.rmtree(staged, ignore_errors=True)
                        raise
                dataset = load_input_dataset(args)
            else:
                # Fork on the single-threaded main thread before any worker threads or Rayon pools exist:
                # BFD planner first (minimal mmap footprint), then HF parity, then Parquet coordinator.
                if launch_bfd_pool:
                    bfd_pool = start_bfd_planner_pool(resolve_map_num_proc(config.num_proc))
                if launch_hf_parity:
                    hf_parity_session = start_hf_parity_session(prefetch_gt_path)
                if launch_overlapped_parquet:
                    parquet_session = start_overlapped_local_parquet_load(args.input)

                if parquet_session is not None:
                    # Parquet coordinator + HF parity child run with independent GILs while parent builds gigatoken.
                    tokenizer_or_processor = load_model(config)
                    gt_tok = _try_load_gigatoken_from_json(prefetch_gt_path)
                    _attach_prefetched_gigatoken(tokenizer_or_processor, gt_tok, prefetch_gt_path)
                    dataset = parquet_session.finish_dataset_dict()
                    parquet_session.close()
                    parquet_session = None
                    if dataset is None:
                        dataset = load_input_dataset(args)
                    else:
                        logger.info(f"Loading dataset from {args.input}")
                        logger.info("No test split, using entire dataset as train")
                        for split, ds in dataset.items():
                            logger.info(f"  {split}: {len(ds)} examples")
                            if ds.column_names:
                                logger.info(f"    columns: {ds.column_names}")
                else:
                    with ThreadPoolExecutor(max_workers=3 if prefetch_gt_path else 2) as pool:
                        # Submit dataset load first so its GIL-free Parquet decompression starts immediately beside gigatoken.
                        dataset_future = pool.submit(load_input_dataset, args)
                        model_future = pool.submit(load_model, config)
                        gt_future = (
                            pool.submit(_try_load_gigatoken_from_json, prefetch_gt_path) if prefetch_gt_path else None
                        )
                        tokenizer_or_processor = model_future.result()
                        dataset = dataset_future.result()
                        if gt_future is not None:
                            _attach_prefetched_gigatoken(tokenizer_or_processor, gt_future.result(), prefetch_gt_path)

            if hf_parity_session is not None:
                if (
                    is_deferred_local_tokenizer(tokenizer_or_processor)
                    and tokenizer_or_processor.__dict__.get("_halo_deferred_tok_json_path") == prefetch_gt_path
                ):
                    tokenizer_or_processor._halo_hf_parity_session = hf_parity_session
                else:
                    hf_parity_session.close()
                    hf_parity_session = None
            if bfd_pool is not None:
                with contextlib.suppress(AttributeError, TypeError):
                    tokenizer_or_processor._halo_bfd_planner_pool = bfd_pool
            require_declared_columns(dataset, config, args.input)
            try:
                bake(dataset, tokenizer_or_processor, config, staged, scratch)
                if output_type == "local":
                    publish_local_output(staged, destination)
            except BaseException:
                shutil.rmtree(staged, ignore_errors=True)
                raise
        finally:
            if parquet_session is not None:
                parquet_session.close()
            if hf_parity_session is not None:
                hf_parity_session.close()
            if bfd_pool is not None:
                if tokenizer_or_processor is not None:
                    with contextlib.suppress(AttributeError, TypeError):
                        tokenizer_or_processor.__dict__.pop("_halo_bfd_planner_pool", None)
                bfd_pool.close()
        if output_type != "local":
            publish_remote_output(staged, output_type, output_key, args)

    logger.info("Done!")
