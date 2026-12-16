from pathlib import Path
from streamlit.testing.v1 import AppTest

ROOT=Path(__file__).resolve().parents[1]

def test_app_demo():
    app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=30).run()
    assert not app.exception
    assert len(app.metric)==3
    assert len(app.dataframe)==1
    app.sidebar.slider[0].set_value(0.0).run()
    assert not app.exception
    app.sidebar.selectbox[0].select("Murky / hazy").run()
    assert not app.exception
    app.sidebar.button[0].click().run()
    assert not app.exception
    app.radio[0].set_value("Upload image").run()
    assert not app.exception
    assert any("Upload an underwater" in i.value for i in app.info)
