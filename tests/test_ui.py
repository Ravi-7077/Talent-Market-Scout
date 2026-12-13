import pytest
from streamlit.testing.v1 import AppTest

from scout import config, llm


def test_ui_clarify_flow(monkeypatch):
    monkeypatch.setattr(config, "OFFLINE", True); monkeypatch.setattr(config, "JOBS_PROVIDER", "mock"); llm.set_llm(None)
    at = AppTest.from_file(str(__import__("pathlib").Path(__file__).parent.parent / "app.py"), default_timeout=60).run()
    at.text_input[0].set_value("Engineer, Texas").run(); at.button[0].click().run()
    assert at.form_submit_button, "clarify form should be shown"
    at.text_input[0].set_value("Data engineer"); at.text_input[1].set_value("Austin")
    at.form_submit_button[0].click().run()
    assert not at.exception and any("Talent Market Brief" in m.value for m in at.markdown)
