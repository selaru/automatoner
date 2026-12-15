"""Code that runs both inside Automatoner and inside the packages it exports.

Each module here is copied as-is into an export (a Lambda zip, a container), so training, batch scoring and the
deployed function share one implementation. Keep them free of imports from the rest of Automatoner:
`featurizer` uses the standard library only, `scoring` adds numpy and onnxruntime, `waf_blocker` adds boto3.
"""
from __future__ import annotations

from pathlib import Path

_HERE = Path(__file__).resolve().parent


def source(module: str) -> str:
    """The source text of a runtime module, for writing into an export."""
    return (_HERE / f"{module}.py").read_text(encoding="utf-8")
