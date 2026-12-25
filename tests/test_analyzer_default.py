from __future__ import annotations

from pathlib import Path

import app


def test_active_application_is_icbhi_zip_only_and_has_ten_requested_pages():
    source=Path(app.__file__).read_text(encoding="utf-8")
    expected=["Analyzer","ICBHI Dataset","Data Preprocessing","Feature Engineering","ML Pipeline",
              "Respiratory Classification","Audio Fault Classification","Model Comparison",
              "Asthma-related Respiratory Analysis","Reports"]
    for page in expected:
        assert page in source
    assert "upload a WAV" not in source.casefold()
    assert "/api/dataset/recordings" in source
    assert "cps" not in source.casefold()
    assert "reference-recording" not in source
