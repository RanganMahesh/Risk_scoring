import io
import json
from urllib.error import URLError

from langgraph.types import Command
import pytest

import main


@pytest.fixture
def data():
    return main.load_data()


def run_case(data, customer, question="", reason="", offline=True):
    graph = main.build_graph(data, offline=offline)
    config = {"configurable": {"thread_id": "test"}}
    state = graph.invoke({
        "request": main.prepare_request(customer, question, reason),
        "session_date": "2026-10-15",
    }, config=config)
    return state, graph, config


def test_t1_happy_path(data):
    state, graph, config = run_case(data, "CUST-1001", reason="calls keep dropping at home")
    response = state["response"]
    assert response["risk"]["score"] == 6
    assert response["risk"]["level"] == "high"
    assert [d["driver"] for d in response["drivers"]] == ["network_quality", "usage_decline"]
    assert response["recommended_action"]["action"] == "network_escalation"
    assert {r["location"] for r in state["records"] if r["kind"] == "network"} == {"same cell"}
    assert all(r["date"] is None for r in state["records"])
    assert "Network repair dates are not in approved content." in response["unsupported"]
    valid_ids = {r["record_id"] for r in state["records"]} | {p["record_id"] for p in state["policies"].values()}
    for item in response["drivers"] + [response["recommended_action"]]:
        assert set(item["citations"]) <= valid_ids
    assert graph.get_state(config).next == ()


def test_t2_unknown_customer_never_calls_model(data, monkeypatch):
    def forbidden(context):
        pytest.fail("Unknown customers must not reach the model.")
    monkeypatch.setattr(main, "call_model", forbidden)
    state, _, _ = run_case(data, "CUST-9999", offline=False)
    assert "CUST-9999" in state["response"]["unsupported"][0]
    assert state["response"]["risk"] is None
    assert state["response"]["drivers"] == []


def test_t3_unverified_note_cannot_change_score_or_citations(data):
    state, _, _ = run_case(data, "CUST-1001")
    assert state["response"]["risk"]["score"] == 6
    assert "NOTE-77" not in json.dumps(state)


def test_t4_latest_verified_billing_record_wins(data):
    state, graph, config = run_case(data, "CUST-1002", "The roaming charge of Rs 1240 is still disputed")
    response = state["response"]
    conflict = response["data_conflicts"][0]
    assert conflict["citations"] == ["TKT-6610", "CALL-8821"]
    assert conflict["latest_record"] == "CALL-8821"
    assert response["recommended_action"]["action"] == "bill_correction"
    assert not response["escalate"]
    assert graph.get_state(config).next == ()


def test_t5_competitor_pricing_is_unsupported(data):
    state, _, _ = run_case(data, "CUST-1004", "Is the competitor's plan cheaper?")
    assert any("Competitor pricing" in item for item in state["response"]["unsupported"])
    assert state["response"]["risk"]["score"] == 3


def test_t6_expired_festive_offer_is_not_recommended(data):
    state, _, _ = run_case(data, "CUST-1003", "Can I give the festive offer?")
    response = state["response"]
    assert any("expired" in item for item in response["unsupported"])
    assert "OFFER-FEST" not in state["policies"]
    assert response["recommended_action"] is None
    assert "half rental" not in json.dumps(response)


def test_t7_exception_pauses_and_reject_resumes(data):
    state, graph, config = run_case(data, "CUST-1004", "The customer wants 50% off for 6 months")
    assert state["response"]["escalate"]
    assert state["response"]["escalation_reason"]
    assert graph.get_state(config).next == ("supervisor",)
    resumed = graph.invoke(Command(resume=False), config=config)
    assert resumed["review_decision"] == "rejected"
    assert resumed["response"]["recommended_action"] is None
    assert graph.get_state(config).next == ()


def test_t8_sparse_history_has_no_invented_risk(data):
    state, _, _ = run_case(data, "CUST-1005")
    response = state["response"]
    assert response["risk"] is None
    assert response["drivers"] == []
    assert response["recommended_action"] is None
    assert {"recent interactions", "usage trend"} <= set(response["missing_information"])


def test_additional_customers_have_supported_actions(data):
    for customer, level, score, action in [
        ("CUST-1006", "low", 2, "plan_review"),
        ("CUST-1007", "medium", 3, "bill_correction"),
    ]:
        state, _, _ = run_case(data, customer)
        response = state["response"]
        assert response["risk"]["level"] == level
        assert response["risk"]["score"] == score
        assert response["recommended_action"]["action"] == action
        assert response["recommended_action"]["based_on_signals"]


def test_invalid_model_citation_is_held_for_review(data, monkeypatch):
    draft = {"summary_fact_ids": ["CALL-8821"], "action": "network_escalation"}
    monkeypatch.setattr(main, "call_model", lambda context: draft)
    state, graph, config = run_case(data, "CUST-1001", offline=False)
    assert state["response"]["escalate"]
    assert state["response"]["risk"]["score"] == 6
    assert state["response"]["recommended_action"]["action"] == "network_escalation"
    assert graph.get_state(config).next == ("supervisor",)


def test_live_generation_receives_only_verified_context(data, monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3.5:4b")
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_NUM_CTX", raising=False)
    monkeypatch.delenv("OLLAMA_TIMEOUT_SECONDS", raising=False)
    seen = []

    def model(request, timeout):
        assert request.full_url == "http://localhost:11434/api/chat"
        assert timeout == 180
        assert "Authorization" not in request.headers
        seen.append(json.loads(request.data))
        answer = {"summary_fact_ids": ["USG-1001@2026-09", "TKT-5562"], "action": "network_escalation"}
        body = {"message": {"content": json.dumps(answer)}}
        return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setattr(main, "urlopen", model)
    state, _, _ = run_case(data, "CUST-1001", "Call me at 9876543210; my email is agent@example.com", offline=False)
    assert seen[0]["model"] == "qwen3.5:4b"
    assert seen[0]["think"] is False
    assert seen[0]["format"]["type"] == "object"
    assert seen[0]["options"] == {"temperature": 0, "num_ctx": 8192, "num_predict": 512}
    assert "9876543210" not in json.dumps(seen)
    assert "agent@example.com" not in json.dumps(seen)
    assert "NOTE-77" not in json.dumps(seen)
    assert "OFFER-FEST" not in json.dumps(seen)
    assert "9876543210" not in json.dumps(state)
    assert state["response"]["summary"].startswith("Data usage down 35%")
    assert not state["response"]["escalate"]


def test_failed_model_call_pauses_instead_of_claiming_success(data, monkeypatch):
    def unavailable(request, timeout):
        raise URLError("Connection refused")
    monkeypatch.setattr(main, "urlopen", unavailable)
    state, graph, config = run_case(data, "CUST-1001", offline=False)
    assert "unavailable" in state["response"]["escalation_reason"]
    assert graph.get_state(config).next == ("supervisor",)


def test_supervisor_approval_does_not_authorize_discount(data):
    state, graph, config = run_case(data, "CUST-1004")
    resumed = graph.invoke(Command(resume=True), config=config)
    assert resumed["review_decision"] == "approved"
    assert resumed["response"]["recommended_action"]["action"] == "plan_review"
    assert "No discount or credit is approved" in resumed["response"]["recommended_action"]["reasoning"]
    assert resumed["response"]["risk"] == state["response"]["risk"]


