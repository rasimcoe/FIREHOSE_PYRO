import os
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def legacy_dir() -> Path:
    """Checkout of the legacy IDL FIREHOSE repo; tests using it skip if absent."""
    d = os.environ.get("FIREHOSE_LEGACY_DIR")
    if not d or not Path(d).is_dir():
        pytest.skip("set FIREHOSE_LEGACY_DIR to a checkout of rasimcoe/FIREHOSE")
    return Path(d)
