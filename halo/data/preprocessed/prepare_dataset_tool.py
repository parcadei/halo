"""The offline preparation tool's run around the bake, behind ``scripts/before_training/prepare_dataset.py``:
arguments, input, staging and the publish to a local path, S3 or the Hub."""

import contextlib
import hashlib
import json
import logging
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any

import transformers
from accelerate import PartialState
from datasets import Dataset, DatasetDict, DatasetInfo, Features, Sequence, SplitDict, SplitInfo, Value
from filelock import FileLock, Timeout
from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError
from transformers import AutoConfig, AutoTokenizer, PreTrainedTokenizer

from halo.checkpoint.atomic import DISPLACED_SUFFIX, clear_staging_path
from halo.data.collators.collator_rules import reject_unpackable_family
from halo.data.conversation import TEMPLATE_COLUMN_KNOBS
from halo.data.deferred_imports import defer_data_exports
from halo.data.pipeline.coordinated_map import (
    dataset_num_proc_override,
    ensure_cache_dir,
    resolve_map_num_proc,
    scratch_dataset_maps,
)
from halo.data.preprocessed import preparation as preparation_module
from halo.data.preprocessed.metadata import PreprocessedDatasetMetadata, PreprocessingConfig
from halo.data.preprocessed.native_text_engine import (
    build_2list_i32_ipc_templates,
    ensure_bpe_lib_async,
    ensure_native_lib_async,
    is_compiler_available,
    is_native_bpe_eligible_json,
    stream_decompressed_pages_bfd_to_ipc_native,
    try_load_native_bpe,
)
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.shard_index import write_stamped_sidecar
from halo.data.preprocessed.text_batch import _get_awkward, start_bfd_planner_pool, start_hf_parity_session
from halo.data.render_columns import reject_missing_render_column
from halo.data.sources.loading import (
    decompress_single_parquet_column_pages,
    load_dataset_from_source,
    open_projected_parquet_page_leases,
    split_train_test,
    start_overlapped_local_parquet_load,
)
from halo.data.sources.paths import EVAL_SPLIT_NAMES, METADATA_FILE, parse_dataset_destination, parse_s3_uri
from halo.data.vlm_detection import VLM_IMAGE_COLUMNS
from halo.env import env_flag
from halo.hardware import available_cpu_count
from halo.model_loading.tokenizer_setup import adopt_tokenizer_chat_template, resolve_tokenizer, set_run_chat_template

logger = logging.getLogger(__name__)

_resolve_deferred = defer_data_exports(
    globals(),
    {
        "HfApi": "huggingface_hub",
        "upload_folder": "huggingface_hub",
        "AutoProcessor": "transformers",
        "apply_image_pixel_bounds": "halo.data.vlm_render",
        "S3Client": "halo.data.sources.s3_client",
        "gigatoken": None,
    },
)

HfApi: Any
upload_folder: Any
AutoProcessor: Any
apply_image_pixel_bounds: Any
S3Client: Any
gigatoken: Any


def __getattr__(name: str) -> Any:
    return _resolve_deferred(name)


def _hf_api() -> Any:
    try:
        return HfApi
    except NameError:
        return __getattr__("HfApi")


def _upload_folder() -> Any:
    try:
        return upload_folder
    except NameError:
        return __getattr__("upload_folder")


def _auto_processor() -> Any:
    try:
        return AutoProcessor
    except NameError:
        return __getattr__("AutoProcessor")


def _apply_image_pixel_bounds() -> Any:
    try:
        return apply_image_pixel_bounds
    except NameError:
        return __getattr__("apply_image_pixel_bounds")


def _s3_client() -> Any:
    try:
        return S3Client
    except NameError:
        return __getattr__("S3Client")


def _gigatoken() -> Any:
    try:
        return gigatoken
    except NameError:
        return __getattr__("gigatoken")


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
        or getattr(config, "is_vlm", False)
        or getattr(config, "mode", None) != "text"
        or getattr(config, "train_on_completions_only", False)
        or getattr(config, "tokenizer_backend", "hf") != "hf"
        or (not is_compiler_available() and _gigatoken() is None)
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


def _try_fast_load_local_tokenizer(
    config: PreprocessingConfig, *, start_pq_lib: bool = True
) -> PreTrainedTokenizer | None:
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
                if start_pq_lib:
                    ensure_native_lib_async()
                else:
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
        getattr(config, "is_vlm", False)
        or getattr(config, "mode", None) != "text"
        or getattr(config, "train_on_completions_only", False)
        or not isinstance(model_dir, str)
        or not os.path.isdir(model_dir)
    ):
        return None
    tok_json_path = os.path.join(model_dir, "tokenizer.json")
    return tok_json_path if os.path.isfile(tok_json_path) and _gigatoken() is not None else None


def _try_load_gigatoken_from_json(tok_json_path: str) -> object | None:
    """Best-effort ``gigatoken.Tokenizer`` construction (plus awkward import warm) from a local ``tokenizer.json``."""
    try:
        gt_tok = _gigatoken().Tokenizer(tok_json_path)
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
    processor = _auto_processor().from_pretrained(config.model_name_or_path, **_pretrained_kwargs(config))
    _apply_image_pixel_bounds()(processor, config.min_pixels, config.max_pixels)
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
    _s3_client()(bucket=bucket).push_folder(output_dir, key, subfolder=None, overwrite=overwrite, show_progress=True)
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
        exists = _s3_client()(bucket=bucket).exists(key)
    else:
        exists = _hf_api()().repo_exists(output_key, repo_type="dataset")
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

    api = _hf_api()()
    api.create_repo(repo_id, repo_type="dataset", private=private, exist_ok=True)

    with contextlib.suppress(EntryNotFoundError, RepositoryNotFoundError):
        api.delete_file(METADATA_FILE, repo_id=repo_id, repo_type="dataset")

    _upload_folder()(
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
_STREAM_BFD_BATCH_ROWS = 1_000


def _try_stream_bake_local_parquet_native(
    args: PrepareDatasetArguments,
    config: PreprocessingConfig,
    staged: str,
    local_tok_json: str,
    *,
    overlap: bool = False,
) -> bool:
    """Column-projected dynamic PyArrow codec -> L2-hot C99 BPE -> BFD -> incremental ``writev`` Arrow IPC bake.

    Returns ``True`` when the full local artifact + metadata are staged, or ``False`` to fall back transparently.
    """
    if (
        args.test_size is not None
        or config.num_shards != 1
        or not config.pack_sequences
        or config.packing_strategy != "bfd"
        or not isinstance(args.input, str)
        or not args.input.lower().endswith(".parquet")
        or not os.path.isfile(args.input)
        or preparation_module.tokenize_dataset is not preparation_module._DEFAULT_TOKENIZE_DATASET
        or preparation_module.coordinated_pack is not preparation_module._DEFAULT_COORDINATED_PACK
    ):
        return False

    # Build verified Arrow IPC Schema + 280B RecordBatch templates directly from Features (avoids Dataset creation).
    packed_features = Features({"input_ids": Sequence(Value("int32")), "seq_lengths": Sequence(Value("int32"))})
    ipc_templates = build_2list_i32_ipc_templates(packed_features.arrow_schema)
    if ipc_templates is None:
        return False
    schema_hdr, rb_tmpl = ipc_templates

    num_proc = resolve_map_num_proc(config.num_proc)
    tokenizer = _try_fast_load_local_tokenizer(config, start_pq_lib=False)
    if tokenizer is None or not is_deferred_local_tokenizer(tokenizer):
        return False
    if overlap and num_proc < 2:
        return False
    decode_workers = min(4, num_proc // 4 or 1) if overlap else 0
    with contextlib.ExitStack() as resources:
        leased = None
        if overlap:
            leased = resources.enter_context(
                open_projected_parquet_page_leases(
                    args.input, config.text_field, decode_workers=decode_workers, batch_rows=_STREAM_BFD_BATCH_ROWS
                )
            )
            if leased is None:
                return False
            raw_plain, plain_n_vals, has_def, dict_arr = (), leased.n_vals, leased.has_def, leased.dict_arr
            num_rows, schema_names = leased.num_rows, leased.schema_names
            file_fp = ""
        else:
            decompressed = decompress_single_parquet_column_pages(args.input, config.text_field, num_threads=num_proc)
            if decompressed is None:
                return False
            raw_plain, plain_n_vals, has_def, dict_arr, num_rows, file_fp, schema_names = decompressed

        # Fail closed to the standard path on any missing declared column or unconsumed image column so exact errors fire.
        col_set = set(schema_names)
        for knob in ("text_field", *TEMPLATE_COLUMN_KNOBS, "images_field"):
            col_name = getattr(config, knob)
            if col_name and col_name not in col_set:
                return False
        if (col_set & set(VLM_IMAGE_COLUMNS)) - {config.images_field}:
            return False

        native_model = try_load_native_bpe(
            local_tok_json,
            eos_token=tokenizer.eos_token,
            specials=list(tokenizer.all_special_tokens),
            num_proc=num_proc - decode_workers,
        )
        if native_model is None:
            return False

        logger.info(f"Loading tokenizer from {config.model_name_or_path}")
        logger.info(f"Pad token: {tokenizer.pad_token}")
        logger.info(f"EOS token: {tokenizer.eos_token}")
        logger.info(f"Loading dataset from {args.input}")
        logger.info("No test split, using entire dataset as train")
        logger.info(f"  train: {num_rows} examples")
        logger.info(f"    columns: {schema_names}")
        logger.info(f"Processing dataset into {staged}")
        logger.info(f"Tokenizing and packing train split ({num_rows} examples)...")
        logger.info("[tokenizing and packing train] Main (rank 0)...")

        split_dir = os.path.join(staged, "train")
        try:
            os.makedirs(split_dir, exist_ok=True)
            streamed = stream_decompressed_pages_bfd_to_ipc_native(
                native_model,
                raw_plain=raw_plain,
                n_vals_list=plain_n_vals,
                has_def_levels=has_def,
                dict_arr=dict_arr,
                n_docs=num_rows,
                seq_length=config.max_length,
                batch_rows=_STREAM_BFD_BATCH_ROWS,
                eos_id=native_model.eos_id,
                add_eos=bool(config.append_eos and native_model.eos_id is not None),
                num_proc=num_proc,
                out_dir=split_dir,
                schema_hdr=schema_hdr,
                rb_tmpl=rb_tmpl,
                page_sizes=leased.sizes if leased is not None else (),
                page_acquire=leased.pages.acquire if leased is not None else None,
                page_release=leased.pages.release if leased is not None else None,
                decode_workers=decode_workers,
            )
            if streamed is not None and leased is not None:
                try:
                    file_fp = leased.fingerprint.result()
                except (OSError, ValueError):
                    streamed = None
        except BaseException:
            shutil.rmtree(split_dir, ignore_errors=True)
            raise
        finally:
            vocab_size = native_model.vocab_size
            backend_hash = native_model.backend_hash
            native_model.close()

    if streamed is None or streamed[0] <= 0 or not streamed[2]:
        shutil.rmtree(split_dir, ignore_errors=True)
        return False

    total_bins, total_kept, shard_files = streamed
    rejected = num_rows - total_kept
    pct = (100.0 * rejected / num_rows) if num_rows else 0.0
    logger.info(
        f"Filtered out {rejected}/{num_rows} examples ({pct:.1f}%) rejected during tokenization of 'train' "
        f"(rows over max_length={config.max_length})"
    )
    logger.info("[tokenizing and packing train] Main (rank 0) completed")

    fp_hash = hashlib.sha256(
        f"{file_fp}|{backend_hash}|{config.max_length}|{config.append_eos}|{config.packing_strategy}".encode()
    ).hexdigest()[:16]
    state = {
        "_data_files": [{"filename": fname} for fname in shard_files],
        "_fingerprint": fp_hash,
        "_format_columns": None,
        "_format_kwargs": {},
        "_format_type": None,
        "_output_all_columns": False,
        "_split": "train",
    }
    with open(os.path.join(split_dir, "state.json"), "w", encoding="utf-8") as state_fh:
        json.dump(state, state_fh, indent=2, sort_keys=True)
    info = DatasetInfo(
        features=packed_features,
        splits=SplitDict({"train": SplitInfo(name="train", num_examples=total_bins)}),
    )
    info.write_to_directory(split_dir)
    with open(os.path.join(staged, "dataset_dict.json"), "w", encoding="utf-8") as dict_fh:
        json.dump({"splits": ["train"]}, dict_fh)

    metadata = PreprocessedDatasetMetadata(
        model_name=config.model_name_or_path,
        tokenizer_vocab_size=vocab_size,
        rendered_chat_template=None,
        eos_token_ids=None,
        final_turn_closer_ids=None,
        max_length=config.max_length,
        packed=True,
        packing_strategy=config.packing_strategy,
        train_on_completions_only=config.train_on_completions_only,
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


@dataclass(frozen=True)
class _PreparationAccelPlan:
    """Resolved acceleration mode and background-session flags for one preparation run."""

    load_model: Any
    local_tok_json: str | None
    use_native_bpe: bool
    prefetch_gt_path: str | None
    launch_hf_parity: bool
    launch_bfd_pool: bool
    launch_overlapped_parquet: bool


def _maybe_start_native_lib_build(
    args: PrepareDatasetArguments, config: PreprocessingConfig, output_type: str
) -> None:
    """Kick off async compilation of the native C99 library needed for an eligible local text bake."""
    if not (
        not getattr(config, "is_vlm", False)
        and getattr(config, "mode", None) == "text"
        and is_compiler_available()
        and isinstance(getattr(config, "model_name_or_path", None), str)
        and os.path.isdir(config.model_name_or_path)
        and is_native_bpe_eligible_json(os.path.join(config.model_name_or_path, "tokenizer.json"))
    ):
        return
    if (
        output_type == "local"
        and config.num_shards == 1
        and config.pack_sequences
        and config.packing_strategy == "bfd"
        and args.test_size is None
        and isinstance(args.input, str)
        and args.input.lower().endswith(".parquet")
    ):
        ensure_bpe_lib_async()
    else:
        ensure_native_lib_async()


def _log_preparation_banner(args: PrepareDatasetArguments, config: PreprocessingConfig, output_type: str) -> None:
    """Log the standard preprocessing run summary banner."""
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


def _resolve_bake_destination(output_type: str, output_bucket: str | None, output_key: str, raw_output: str) -> str:
    """Canonical destination string shared by scratch hashing, locking, and local staging."""
    if output_type == "local":
        return os.path.abspath(output_key)
    if output_type == "s3":
        return f"s3://{output_bucket}/{output_key}"
    return raw_output


def _find_local_text_tokenizer_json(config: PreprocessingConfig) -> str | None:
    """Return the local ``tokenizer.json`` path for an eligible raw-text run, else ``None``."""
    if (
        getattr(config, "is_vlm", False)
        or getattr(config, "mode", None) != "text"
        or getattr(config, "train_on_completions_only", False)
        or not isinstance(config.model_name_or_path, str)
        or not os.path.isdir(config.model_name_or_path)
    ):
        return None
    path = os.path.join(config.model_name_or_path, "tokenizer.json")
    return path if os.path.isfile(path) else None


def _has_clean_deferred_hf_tokenizer_config(config: PreprocessingConfig, load_model: Any) -> bool:
    """Whether ``config`` uses the unpatched default HF tokenizer loader with no override knobs."""
    return (
        load_model is _DEFAULT_LOAD_TOKENIZER
        and AutoTokenizer is _DEFAULT_AUTO_TOKENIZER
        and _DEFERRED_LOCAL_TOKENIZER_CLS is not None
        and getattr(config, "tokenizer_backend", "hf") == "hf"
        and not config.trust_remote_code
        and not config.pad_token
        and not config.eos_token
        and not config.bos_token
        and not config.chat_template
    )


def _plan_preparation_acceleration(
    args: PrepareDatasetArguments, config: PreprocessingConfig
) -> _PreparationAccelPlan:
    """Classify whether this run uses native C99 BPE, overlapped fork sessions, or standard loading."""
    load_model = load_vlm_processor if config.is_vlm else load_tokenizer
    local_tok_json = _find_local_text_tokenizer_json(config)
    use_native_bpe = (
        local_tok_json is not None
        and load_input_dataset is _DEFAULT_LOAD_INPUT_DATASET
        and start_hf_parity_session is _DEFAULT_START_HF_PARITY_SESSION
        and _has_clean_deferred_hf_tokenizer_config(config, load_model)
        and is_compiler_available()
        and is_native_bpe_eligible_json(local_tok_json)
    )
    prefetch_gt_path = None if use_native_bpe else _gigatoken_prefetch_path(config)
    launch_hf_parity = prefetch_gt_path is not None and _has_clean_deferred_hf_tokenizer_config(config, load_model)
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
    return _PreparationAccelPlan(
        load_model=load_model,
        local_tok_json=local_tok_json,
        use_native_bpe=use_native_bpe,
        prefetch_gt_path=prefetch_gt_path,
        launch_hf_parity=launch_hf_parity,
        launch_bfd_pool=launch_bfd_pool,
        launch_overlapped_parquet=launch_overlapped_parquet,
    )


def _try_native_stream_bake_and_publish(
    args: PrepareDatasetArguments,
    config: PreprocessingConfig,
    staged: str,
    destination: str,
    local_tok_json: str,
) -> bool:
    """Attempt direct local Parquet -> native BPE -> BFD -> Arrow IPC bake and atomic local publish."""
    if bake is not _DEFAULT_BAKE:
        return False
    streamed = (
        env_flag("HALO_PARQUET_PAGE_OVERLAP", default=False)
        and _try_stream_bake_local_parquet_native(args, config, staged, local_tok_json, overlap=True)
    ) or _try_stream_bake_local_parquet_native(args, config, staged, local_tok_json)
    if not streamed:
        return False
    try:
        publish_local_output(staged, destination)
    except BaseException:
        shutil.rmtree(staged, ignore_errors=True)
        raise
    return True


def _load_overlapped_parquet_inputs(
    args: PrepareDatasetArguments,
    config: PreprocessingConfig,
    plan: _PreparationAccelPlan,
    parquet_session: Any,
) -> tuple[Any, DatasetDict]:
    """Load tokenizer and prefetched gigatoken while the forked Parquet coordinator finishes."""
    tokenizer_or_processor = plan.load_model(config)
    gt_tok = _try_load_gigatoken_from_json(plan.prefetch_gt_path)
    _attach_prefetched_gigatoken(tokenizer_or_processor, gt_tok, plan.prefetch_gt_path)
    dataset = parquet_session.finish_dataset_dict()
    parquet_session.close()
    if dataset is None:
        return tokenizer_or_processor, load_input_dataset(args)
    logger.info(f"Loading dataset from {args.input}")
    logger.info("No test split, using entire dataset as train")
    for split, ds in dataset.items():
        logger.info(f"  {split}: {len(ds)} examples")
        if ds.column_names:
            logger.info(f"    columns: {ds.column_names}")
    return tokenizer_or_processor, dataset


def _load_threaded_inputs(
    args: PrepareDatasetArguments,
    config: PreprocessingConfig,
    plan: _PreparationAccelPlan,
) -> tuple[Any, DatasetDict]:
    """Load dataset, model/tokenizer, and optional gigatoken prefetch concurrently."""
    with ThreadPoolExecutor(max_workers=3 if plan.prefetch_gt_path else 2) as pool:
        # Submit dataset load first so its GIL-free Parquet decompression starts immediately beside gigatoken.
        dataset_future = pool.submit(load_input_dataset, args)
        model_future = pool.submit(plan.load_model, config)
        gt_future = (
            pool.submit(_try_load_gigatoken_from_json, plan.prefetch_gt_path) if plan.prefetch_gt_path else None
        )
        tokenizer_or_processor = model_future.result()
        dataset = dataset_future.result()
        if gt_future is not None:
            _attach_prefetched_gigatoken(tokenizer_or_processor, gt_future.result(), plan.prefetch_gt_path)
    return tokenizer_or_processor, dataset


def _attach_hf_parity_session(
    tokenizer_or_processor: Any, hf_parity_session: Any, prefetch_gt_path: str | None
) -> Any:
    """Attach a forked HF parity session to its matching deferred tokenizer, or close it immediately."""
    if hf_parity_session is None:
        return None
    if (
        is_deferred_local_tokenizer(tokenizer_or_processor)
        and tokenizer_or_processor.__dict__.get("_halo_deferred_tok_json_path") == prefetch_gt_path
    ):
        tokenizer_or_processor._halo_hf_parity_session = hf_parity_session
        return hf_parity_session
    hf_parity_session.close()
    return None


def _cleanup_preparation_sessions(
    parquet_session: Any, hf_parity_session: Any, bfd_pool: Any, tokenizer_or_processor: Any
) -> None:
    """Idempotently close any background fork sessions and detach transient pool handles."""
    if parquet_session is not None:
        parquet_session.close()
    if hf_parity_session is not None:
        hf_parity_session.close()
    if bfd_pool is not None:
        if tokenizer_or_processor is not None:
            with contextlib.suppress(AttributeError, TypeError):
                tokenizer_or_processor.__dict__.pop("_halo_bfd_planner_pool", None)
        bfd_pool.close()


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
    _maybe_start_native_lib_build(args, config, output_type)
    if config.pack_sequences:
        hf_config = AutoConfig.from_pretrained(config.model_name_or_path, **_pretrained_kwargs(config))
        reject_unpackable_family(
            hf_config,
            allow_cross_document_linear_attention=args.allow_cross_document_linear_attention,
            flag="--pack_sequences",
        )

    _log_preparation_banner(args, config, output_type)
    if args.dry_run:
        logger.info("DRY RUN - no changes will be made")
        return

    # The parsed key, not args.output: the parser strips a file:// prefix and an S3 key's trailing slashes, so every
    # spelling of one output takes one lock.
    destination = _resolve_bake_destination(output_type, output_bucket, output_key, args.output)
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
        plan = _plan_preparation_acceleration(args, config)
        bfd_pool = None
        hf_parity_session = None
        parquet_session = None
        tokenizer_or_processor = None
        try:
            if (
                plan.use_native_bpe
                and output_type == "local"
                and plan.local_tok_json is not None
                and _try_native_stream_bake_and_publish(args, config, staged, destination, plan.local_tok_json)
            ):
                logger.info("Done!")
                return
            if plan.use_native_bpe:
                # Native C99 Parquet unpack + Tekken BPE + fused BFD run in-process without forks, gigatoken, or awkward.
                tokenizer_or_processor = plan.load_model(config)
                dataset = load_input_dataset(args)
            else:
                # Fork on the single-threaded main thread before any worker threads or Rayon pools exist:
                # BFD planner first (minimal mmap footprint), then HF parity, then Parquet coordinator.
                if plan.launch_bfd_pool:
                    bfd_pool = start_bfd_planner_pool(resolve_map_num_proc(config.num_proc))
                if plan.launch_hf_parity:
                    hf_parity_session = start_hf_parity_session(plan.prefetch_gt_path)
                if plan.launch_overlapped_parquet:
                    parquet_session = start_overlapped_local_parquet_load(args.input)

                if parquet_session is not None:
                    # Parquet coordinator + HF parity child run with independent GILs while parent builds gigatoken.
                    tokenizer_or_processor, dataset = _load_overlapped_parquet_inputs(
                        args, config, plan, parquet_session
                    )
                    parquet_session = None
                else:
                    tokenizer_or_processor, dataset = _load_threaded_inputs(args, config, plan)

            hf_parity_session = _attach_hf_parity_session(
                tokenizer_or_processor, hf_parity_session, plan.prefetch_gt_path
            )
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
            _cleanup_preparation_sessions(parquet_session, hf_parity_session, bfd_pool, tokenizer_or_processor)
        if output_type != "local":
            publish_remote_output(staged, output_type, output_key, args)

    logger.info("Done!")
