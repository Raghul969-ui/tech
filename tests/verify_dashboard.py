"""Exercise the running local API and each Streamlit page against the imported corpus."""
import json
import os
from pathlib import Path

import httpx
from streamlit.testing.v1 import AppTest


def check():
    url = os.getenv("PULMOSCOPE_API_URL", "http://127.0.0.1:8000")
    client = httpx.Client(base_url=url, timeout=120, trust_env=False)
    status = client.get("/health").raise_for_status().json()
    assert status["dataset_recordings"] == 920 and status["annotated_cycles"] == 6898
    assert status["registered_models"] >= 2
    print(status, flush=True)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=180)
    app.run()
    results = {}
    def verify():
        assert not app.exception, [str(e.value) for e in app.exception]
        assert not app.error, [str(e.value) for e in app.error]
        assert "loaded" in " ".join(c.value for c in app.sidebar.caption)
    verify()
    pages = app.sidebar.radio[0].options
    assert len(pages) == 10
    buttons = {"Data Preprocessing":"Preprocess selected", "Feature Engineering":"Extract/cache",
               "Respiratory Classification":"Run registered", "Audio Fault Classification":"Classify selected",
               "Asthma-related Respiratory Analysis":"Show actual cycle", "Reports":"Generate report"}
    for page in pages:
        if page != pages[0]:
            app.sidebar.radio[0].set_value(page).run()
        verify()
        if page in buttons:
            button = next(b for b in app.button if b.label.startswith(buttons[page]))
            button.click().run()
            verify()
        if page == "Analyzer":
            assert len(app.get("plotly_chart")) >= 6
        if page == "ICBHI Dataset":
            assert [m.value for m in app.metric][:3] == ["920", "126", "6898"]
        if page == "Feature Engineering":
            assert len(app.dataframe) >= 2
        if page == "Respiratory Classification":
            assert any("Model output" in m.value for m in app.success), [w.value for w in app.warning]
        if page == "Audio Fault Classification":
            assert any("fault_prediction" in str(e.value) for e in app.json)
        if page == "Model Comparison":
            assert app.get("plotly_chart") and "ICBHI score" in app.dataframe[0].value.columns
            next(r for r in app.radio if r.label == "Compare").set_value("audio_fault").run()
            verify()
            assert app.get("plotly_chart") and "F1-score (macro)" in app.dataframe[0].value.columns
        if page == "Reports":
            assert app.get("download_button")
        results[page] = {"passed": True, "charts":len(app.get("plotly_chart")),
                         "tables":len(app.dataframe), "action":buttons.get(page, "render")}
        print(page, results[page], flush=True)
    Path("artifacts/dashboard_verification.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    check()
