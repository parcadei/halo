"""Local text data entry points defer dependencies without changing their named exports."""

import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize("enabled", ["1", "0"])
def test_text_import_closure_and_named_exports(enabled):
    probe = """
import os
import sys

from halo.data.preprocessed import prepare_dataset_tool, tokenization
from scripts.before_training import prepare_dataset

deferred = {
    "halo.data.pipeline.vlm_rows",
    "halo.data.vlm_render",
    "halo.data.sources.s3_client",
    "halo.data.sources.s3_dataset_store",
    "s3fs",
}
if os.environ["HALO_TEXT_LAZY_IMPORTS"] == "1":
    assert not (deferred & sys.modules.keys()), deferred & sys.modules.keys()
    assert "gigatoken" not in sys.modules
    assert "awkward" not in sys.modules
else:
    assert deferred <= sys.modules.keys(), deferred - sys.modules.keys()
assert "halo.model_loading.model_preparation" not in sys.modules
assert "halo.checkpoint.tools.offline_export" not in sys.modules

from halo.data.pipeline.vlm_rows import build_vlm_history
from halo.data.preprocessed.prepare_dataset_tool import AutoProcessor, HfApi, S3Client, upload_folder
from halo.data.preprocessed.tokenization import build_vlm_history as public_vlm_history
from halo.data.sources.s3_client import S3Client as transport
from huggingface_hub import HfApi as hub_api, upload_folder as hub_upload
from transformers import AutoProcessor as auto_processor

assert public_vlm_history is build_vlm_history
assert AutoProcessor is auto_processor
assert HfApi is hub_api
assert upload_folder is hub_upload
assert S3Client is transport
"""
    subprocess.run(
        [sys.executable, "-c", probe],
        env=os.environ | {"HALO_TEXT_LAZY_IMPORTS": enabled},
        check=True,
        timeout=90,
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
