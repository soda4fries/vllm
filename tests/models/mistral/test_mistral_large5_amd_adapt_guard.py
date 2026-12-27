# SPDX-License-Identifier: Apache-2.0
"""Reject incompatible Strix drafts before the worker starts."""

import pytest

from vllm.config import VllmConfig


@pytest.mark.parametrize(
    ("flags", "error"),
    [
        (("ADAPT_ROWS", "TREE4"), "ADAPT_ROWS cannot use TREE4"),
        (("RUNNER_UP",), "RUNNER_UP requires ADAPT_ROWS"),
    ],
)
def test_incompatible_windows(monkeypatch, flags, error):
    for flag in flags:
        monkeypatch.setenv("VLLM_ROCM_ML5_GFX1151_" + flag, "1")
    with pytest.raises(ValueError, match=error):
        VllmConfig.__post_init__(object())
