from uuid import uuid4

from langgraph.types import Command
import streamlit as st

from main import WEIGHTS, build_graph, load_data, load_env, prepare_request


st.set_page_config(page_title="Telecom Churn Insight", layout="wide")
load_env()
data = load_data()
st.markdown("""
<style>
.block-container {max-width: 1000px; padding-top: 1.5rem; padding-bottom: 1.5rem;}
[data-testid="stVerticalBlock"] {gap: 0.6rem;}
[data-testid="stMarkdownContainer"] p, [data-testid="stTextInput"] input {font-size: 14px;}
[data-testid="stMarkdownContainer"] p {margin-bottom: 0 !important;}
[data-testid="stCaptionContainer"] {margin-bottom: 0 !important;}
[data-testid="stCaptionContainer"] p {margin-bottom: 0 !important; line-height: 1.3;}
[data-testid="stWidgetLabel"] p {font-size: 13px; color: #646464;}
[data-testid="stAlert"] {padding: 0.45rem 0.65rem; border-radius: 7px;}
[data-testid="stFormSubmitButton"] button {
    min-width: 130px; background: #eaf2ff; color: #1f2937; border: 2px solid #3b82f6;
}
[data-testid="stTable"] th, [data-testid="stTable"] td {font-size: 13px; padding: 0.4rem;}
hr {margin: 0.25rem 0 !important;}
</style>
""", unsafe_allow_html=True)

if "analysis" not in st.session_state:
    st.session_state.analysis = None

analysis = st.session_state.analysis
pending = bool(analysis and analysis["graph"].get_state(analysis["config"]).next)

with st.container(border=True):
    st.markdown("**Telecom Churn Insight Assistant**")
    st.divider()
    left, right = st.columns([1, 1.15], gap="large")

    with left:
        with st.form("customer_request", border=False):
            customer_id = st.text_input("Customer ID", value="CUST-1001", key="customer_id")
            question = st.text_input("Agent question", value="Why might this customer leave?")
            channel = st.text_input("Channel", value="Inbound call", key="channel")
            reason = st.text_input("Customer's stated reason", value="Calls keep dropping at home")
            submitted = st.form_submit_button("Analyse", disabled=pending)

        if submitted:
            st.session_state.analysis = None
            try:
                request = prepare_request(
                    customer_id.strip(), question, reason, channel.strip().lower().replace(" ", "_"),
                )
                graph = build_graph(data)
                config = {"configurable": {"thread_id": str(uuid4())}}
                with st.spinner("Analysing..."):
                    result = graph.invoke({
                        "request": request, "session_date": data["demo_date"],
                    }, config=config)
                st.session_state.analysis = {"graph": graph, "config": config, "state": result}
                st.rerun()
            except (ValueError, RuntimeError) as error:
                st.error(str(error))

    with right:
        analysis = st.session_state.analysis
        if analysis is None:
            st.caption("Enter the request and select Analyse.")
        else:
            state = analysis["state"]
            response = state["response"]
            pending = bool(analysis["graph"].get_state(analysis["config"]).next)
            risk = response["risk"]
            action = response["recommended_action"]

            st.caption("Churn risk")
            if risk:
                show_risk = {"high": st.error, "medium": st.warning, "low": st.success}[risk["level"]]
                show_risk(f"**{risk['level'].capitalize()} · score {risk['score']}**")
            else:
                st.info("Unknown: insufficient information")

            st.caption("Recommended action")
            if action:
                name = action["action"].replace("_", " ").capitalize()
                reasoning = action["reasoning"]
                if action["action"] == "network_escalation":
                    reasoning = "Meets NET-ESC threshold; callback to follow."
                st.success(f"**{name}**  \n{reasoning}")
            else:
                st.info("No action recommended")

            st.caption("Drivers")
            if response["drivers"]:
                rows = []
                for driver in response["drivers"]:
                    citations = driver["citations"]
                    source = citations[0] + (f" +{len(citations) - 1}" if len(citations) > 1 else "")
                    evidence = driver["evidence"]
                    if driver["driver"] == "network_quality" and "from the same cell" in evidence:
                        evidence = f"{len(citations)} drops, same cell"
                    elif driver["driver"] == "usage_decline":
                        evidence = evidence.replace("Data usage down", "Data down").replace(" month on month", "")
                    rows.append({
                        "Driver": driver["driver"].replace("_", " ").capitalize(),
                        "Evidence": evidence,
                        "Source": source.split("@")[0],
                    })
                st.table(rows, hide_index=True, width="stretch")
            else:
                st.caption("No verified dissatisfaction drivers.")

            if risk:
                labels = {
                    "network_complaints_3plus": "network", "billing_dispute_open": "billing",
                    "competitor_or_port_out": "competitor intent", "usage_drop_30pct": "usage",
                    "repeat_contact": "repeat contact",
                }
                score_parts = [f"{labels[name]} +{WEIGHTS[name]}" for name in risk["signals_used"]]
                st.caption("Score: " + ("; ".join(score_parts) if score_parts else "0"))

            for conflict in response["data_conflicts"]:
                st.warning("Conflict: " + ", ".join(conflict["citations"]) + ". " + conflict["resolution"])
            if response["missing_information"]:
                missing = "; ".join(response["missing_information"]).replace("customer's preferred", "preferred")
                st.warning("Missing: " + missing)
            if response["unsupported"]:
                unsupported = [
                    "network repair dates" if "Network repair dates" in item else item
                    for item in response["unsupported"]
                ]
                st.info("Not supported: " + " ".join(unsupported))

            if pending:
                st.warning("Supervisor review: required. " + response["escalation_reason"])
                approve, reject = st.columns(2)
                approved = approve.button("Approve next step", key="approve_review")
                rejected = reject.button("Reject next step", key="reject_review")
                if approved or rejected:
                    analysis["state"] = analysis["graph"].invoke(
                        Command(resume=approved), config=analysis["config"],
                    )
                    st.session_state.analysis = analysis
                    st.rerun()
            elif state.get("review_decision"):
                st.markdown("Supervisor review: " + state["review_decision"])
            else:
                st.markdown(":green[●] Supervisor review: not needed")

