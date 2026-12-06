from streamlit.testing.v1 import AppTest

from forensiface.detect.detector import PROJECT_ROOT

APP = str(PROJECT_ROOT / "app" / "streamlit_app.py")


def test_page_renders_all_tabs_and_asks_for_a_case_first():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert len(at.tabs) == 4  # ui-v2: Workstation, Custody, Case, Demo (was 8 tabs in ui-v1)
    assert any("Local only" in m.value for m in at.sidebar.markdown)
    # nothing can run before a case is open, and the open button is disabled without input
    assert any("Open a case" in i.value for i in at.info)
    assert at.button[0].disabled


def test_streamlit_telemetry_is_off_and_server_is_local():
    config = (PROJECT_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert "gatherUsageStats = false" in config and 'address = "127.0.0.1"' in config
