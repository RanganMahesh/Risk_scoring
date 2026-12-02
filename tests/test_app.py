from pathlib import Path

from streamlit.testing.v1 import AppTest

import main


APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_analysis_persists_without_another_model_call(monkeypatch):
    calls = []

    def model(context):
        calls.append(context)
        return {"summary_fact_ids": ["TKT-5562", "USG-1001@2026-09"], "action": "network_escalation"}

    monkeypatch.setattr(main, "call_model", model)
    app = AppTest.from_file(APP).run()
    assert not app.checkbox
    assert not app.date_input
    assert not app.selectbox
    assert app.text_input(key="channel").value == "Inbound call"
    app.button[0].click().run()
    assert not app.exception
    analysis = app.session_state["analysis"]
    assert analysis["state"]["response"]["risk"]["score"] == 6
    assert any("High" in item.value and "score 6" in item.value for item in app.error)
    assert any("Network escalation" in item.value for item in app.success)
    app.run()
    assert len(calls) == 1
    app.text_input(key="customer_id").set_value("CUST-9999")
    app.button[0].click().run()
    assert not app.exception
    assert app.session_state["analysis"]["state"]["response"]["risk"] is None
    assert len(calls) == 1


def test_supervisor_can_approve_in_the_ui(monkeypatch):
    monkeypatch.setattr(main, "call_model", lambda context: {
        "summary_fact_ids": ["CALL-9034"], "action": "plan_review",
    })
    app = AppTest.from_file(APP).run()
    app.text_input(key="customer_id").set_value("CUST-1004")
    app.button[0].click().run()
    assert not app.exception
    assert app.button[0].disabled
    app.button(key="approve_review").click().run()
    assert not app.exception
    state = app.session_state["analysis"]["state"]
    assert state["review_decision"] == "approved"
    assert state["response"]["recommended_action"]["action"] == "plan_review"
    assert not app.button[0].disabled


def test_supervisor_can_reject_and_start_another_analysis(monkeypatch):
    monkeypatch.setattr(main, "call_model", lambda context: {
        "summary_fact_ids": ["CALL-9034"], "action": "plan_review",
    })
    app = AppTest.from_file(APP).run()
    app.text_input(key="customer_id").set_value("CUST-1004")
    app.button[0].click().run()
    app.button(key="reject_review").click().run()
    assert not app.exception
    state = app.session_state["analysis"]["state"]
    assert state["review_decision"] == "rejected"
    assert state["response"]["recommended_action"] is None
    app.text_input(key="customer_id").set_value("CUST-9999")
    app.button[0].click().run()
    assert app.session_state["analysis"]["state"]["response"]["customer_id"] == "CUST-9999"
