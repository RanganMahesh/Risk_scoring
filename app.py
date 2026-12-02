from datetime import date
import json
from uuid import uuid4

from langgraph.types import Command
import streamlit as st

from main import WEIGHTS, build_graph, load_data, load_env, prepare_request


st.set_page_config(page_title="Telecom Churn Insight", layout="wide")
load_env()
data = load_data()

if "analysis" not in st.session_state:
    st.session_state.analysis = None

analysis = st.session_state.analysis
pending = bool(analysis and analysis["graph"].get_state(analysis["config"]).next)

st.title("Telecom Churn Insight Assistant")
st.caption("Review churn signals, inspect the evidence, and choose a policy-approved next step.")
left, right = st.columns([1, 1.6], gap="large")

with left:
    st.subheader("Customer request")
    with st.form("customer_request"):
        customer_id = st.text_input("Customer ID", value="CUST-1001", key="customer_id")
        question = st.text_area(
            "Agent question", value="Why might this customer leave, and what should I do?",
            height=68,
        )
        reason = st.text_area("Customer's stated reason", value="calls keep dropping at home", height=68)
        channel_column, date_column = st.columns(2)
        channel = channel_column.selectbox(
            "Channel", ["inbound_call", "chat", "email"],
            format_func=lambda value: value.replace("_", " ").title(),
        )
        session_date = date_column.date_input("Session date", value=date.fromisoformat(data["demo_date"]))
        offline = st.checkbox("Offline demo (no model call)", key="offline")
        submitted = st.form_submit_button("Analyse", type="primary", disabled=pending, width="stretch")

    st.caption("Sample customers: CUST-1001 to CUST-1006. Sample records use October 15, 2026.")
    if pending:
        st.info("Complete supervisor review or clear the result before starting another analysis.")

    if submitted:
        st.session_state.analysis = None
        try:
            request = prepare_request(customer_id.strip(), question, reason, channel)
            graph = build_graph(data, offline=offline)
            config = {"configurable": {"thread_id": str(uuid4())}}
            with st.spinner("Reviewing customer records..."):
                result = graph.invoke({
                    "request": request, "session_date": session_date.isoformat(),
                }, config=config)
            st.session_state.analysis = {
                "graph": graph, "config": config, "state": result,
                "offline": offline, "session_date": session_date.isoformat(),
            }
            st.rerun()
        except (ValueError, RuntimeError) as error:
            st.error(str(error))

    if st.button("Clear result", key="clear_result", disabled=st.session_state.analysis is None):
        st.session_state.analysis = None
        st.rerun()

with right:
    analysis = st.session_state.analysis
    if analysis is None:
        st.info("Enter a customer ID and select Analyse to review churn risk and the recommended action.")
    else:
        state = analysis["state"]
        response = state["response"]
        pending = bool(analysis["graph"].get_state(analysis["config"]).next)
        mode = "Offline demo" if analysis["offline"] else "Ollama"
        st.subheader(f"Result for {response['customer_id']}")
        st.caption(f"{mode} | Session date: {analysis['session_date']}")

        st.markdown("#### Churn risk")
        risk = response["risk"]
        if risk is None:
            st.info("Unknown: insufficient evidence to assign a risk score.")
        else:
            show_risk = {"high": st.error, "medium": st.warning, "low": st.success}[risk["level"]]
            show_risk(f"{risk['level'].capitalize()} risk | Score {risk['score']}")
            signal_labels = {
                "network_complaints_3plus": "3+ network complaints",
                "billing_dispute_open": "Open billing dispute",
                "competitor_or_port_out": "Competitor or port-out intent",
                "usage_drop_30pct": "Usage decline over 30%",
                "repeat_contact": "Repeat contact",
            }
            breakdown = [f"{signal_labels[name]} +{WEIGHTS[name]}" for name in risk["signals_used"]]
            st.caption("; ".join(breakdown) if breakdown else "No weighted churn signals were found.")

        st.markdown("#### Recommended action")
        action = response["recommended_action"]
        if pending:
            st.warning("Pending supervisor review. The recommendation is a proposed next step.")
        if action:
            st.info(action["action"].replace("_", " ").capitalize())
            st.write(action["reasoning"])
            st.caption("Sources: " + ", ".join(action["citations"]))
            st.caption("Follow-up: " + action["follow_up"].replace("_", " "))
        else:
            st.info("No retention action recommended.")

        if pending:
            st.markdown("#### Supervisor review")
            st.warning(response["escalation_reason"])
            approve, reject = st.columns(2)
            approved = approve.button("Approve next step", key="approve_review", width="stretch")
            rejected = reject.button("Reject next step", key="reject_review", width="stretch")
            if approved or rejected:
                analysis["state"] = analysis["graph"].invoke(
                    Command(resume=approved), config=analysis["config"],
                )
                st.session_state.analysis = analysis
                st.rerun()
            st.caption("Training review only. No offer or account change is executed.")
        elif state.get("review_decision"):
            st.info(f"Supervisor review completed: {state['review_decision']}.")
        else:
            st.caption("Supervisor review: not required.")

        st.markdown("#### Summary")
        st.write(response["summary"])
        if response["drivers"]:
            st.markdown("#### Dissatisfaction drivers")
            st.table([
                {
                    "Driver": driver["driver"].replace("_", " ").capitalize(),
                    "Evidence": driver["evidence"],
                    "Sources": ", ".join(driver["citations"]),
                }
                for driver in response["drivers"]
            ], hide_index=True, width="stretch")

        for conflict in response["data_conflicts"]:
            st.warning("Conflicting records: " + ", ".join(conflict["citations"]))
            st.write(conflict["resolution"])
            if conflict["latest_record"]:
                st.caption("Record used: " + conflict["latest_record"])

        if response["missing_information"]:
            st.markdown("#### Missing information")
            for item in response["missing_information"]:
                st.warning(item)
        if response["unsupported"]:
            st.markdown("#### Unsupported information")
            for item in response["unsupported"]:
                st.info(item)

        st.download_button(
            "Download response JSON", data=json.dumps(response, indent=2),
            file_name=f"insight_{response['customer_id']}.json", mime="application/json",
        )
