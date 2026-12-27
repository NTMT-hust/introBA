import json

import altair as alt
import pandas as pd
import streamlit as st
from fastapi import HTTPException

from api import TYPES, Feedback, Payment, examples, feedback, monitor, score_payment
from monitoring import read_replay
from scoring import DEPLOY_DIR

st.set_page_config(page_title="Payment review", layout="wide")
cases = st.session_state.setdefault("cases", [])
outcomes = json.loads((DEPLOY_DIR / "outcomes.json").read_text(encoding="utf-8"))
kinds = dict(zip(TYPES, ["Cash-in", "Cash-out", "Debit", "Payment", "Transfer"]))
names = [f'{kinds[x["type"]]}   {x["amount"]:,.2f}' for x in examples]


def submit(record):
    result = score_payment(Payment(**record))
    index = examples.index(record) if record in examples else None
    number = cases[0]["number"] + 1 if cases else 1
    cases.insert(0, dict(record, **result, number=number, example=index, decision=None, label=None))
    del cases[50:]
    st.session_state.selected = number


def entry():
    st.subheader("New payment", anchor=False)
    default_idx = 1 if len(names) > 1 else 0
    index = names.index(st.selectbox("Example", names, index=default_idx))
    x = examples[index]
    with st.form(f"entry_{index}", border=False):
        left, right = st.columns(2)
        kind = left.selectbox("Type", TYPES, TYPES.index(x["type"]), format_func=kinds.get)
        amount = right.number_input("Amount", 0.0, 1e10, float(x["amount"]), format="%.2f")
        step = left.number_input("Simulation hour", 1, 1_000_000, int(x["step"]))
        count = right.number_input("Prior receipts (24 h)", 0, 1_000_000, int(x["received_24h"]))
        with st.expander("Session & velocity details"):
            left, right = st.columns(2)
            channel = left.selectbox("Channel", ["web", "mobile"], int(x["channel"] == "mobile"))
            attempts = right.number_input("Failed attempts", 0, 5, int(x["failed_attempts"]))
            orig_tx = left.number_input("Origin tx (24 h)", 0, 1_000_000, int(x.get("origin_tx_24h", 0)))
            orig_amt = right.number_input("Origin amount (24 h)", 0.0, 1e11, float(x.get("origin_amount_24h", 0.0)), format="%.2f")
            tsl = left.number_input("Time since last tx (h)", -1, 1_000_000, int(x.get("time_since_last_tx_steps", -1)))
            device = left.checkbox("New device", value=bool(x["new_device"]))
            mismatch = right.checkbox("Address mismatch", value=bool(x.get("address_mismatch_flag", 0)))
        if st.form_submit_button("Score payment", type="primary", use_container_width=True):
            submit(
                dict(
                    step=int(step),
                    type=kind,
                    amount=float(amount),
                    received_24h=int(count),
                    origin_tx_24h=int(orig_tx),
                    origin_amount_24h=float(orig_amt),
                    time_since_last_tx_steps=int(tsl),
                    channel=channel,
                    new_device=int(device),
                    failed_attempts=int(attempts),
                    address_mismatch_flag=int(mismatch),
                )
            )


def resolve(case):
    if case["label"] is not None:
        return
    if case["example"] is not None:
        if not st.button("Reveal recorded outcome", key=f'reveal_{case["number"]}'):
            return
        label = outcomes[case["example"]]
    else:
        left, right = st.columns(2)
        if left.button("Simulate legitimate", use_container_width=True):
            label = 0
        elif right.button("Simulate fraud", use_container_width=True):
            label = 1
        else:
            return
    try:
        feedback(case["case_id"], Feedback(label=label))
        case["label"] = label
        st.rerun()
    except HTTPException as error:
        st.warning(error.detail)


def queue():
    if not cases:
        st.subheader("Sample payments", anchor=False)
        rows = [
            {"Type": kinds[x["type"]], "Amount": x["amount"], "Hour": x["step"], "Channel": x["channel"].title()}
            for x in examples
        ]
        st.dataframe(rows, hide_index=True, column_config={"Amount": money})
        if st.button("Score all four examples", use_container_width=True):
            score_batch()
            st.rerun()
        return

    head_left, head_right = st.columns([3, 2])
    head_left.subheader("Review queue", anchor=False)
    if head_right.button("Score all four examples", type="tertiary"):
        score_batch()

    pending = [x for x in cases if x["action"] == "review" and not x["decision"]]
    visible = sorted(pending, key=lambda x: -x["score"]) + [x for x in cases if x not in pending]
    rows = [
        {
            "Case": x["number"],
            "Type": kinds[x["type"]],
            "Amount": x["amount"],
            "Score": x["score"],
            "Status": x["decision"] or ("Pending" if x["action"] == "review" else "Approved"),
            "Outcome": {None: "–", 0: "Legitimate", 1: "Fraud"}[x["label"]],
        }
        for x in visible
    ]
    threshold = cases[0]["threshold"]
    score_col = st.column_config.NumberColumn(format="%.5f", help=f"Review at {threshold:.3f} or higher")
    st.dataframe(
        rows,
        hide_index=True,
        height=min(248, 38 + 35 * len(rows)),
        column_config={"Amount": money, "Score": score_col},
    )
    labels = {x["number"]: f'#{x["number"]}   {kinds[x["type"]]}   {x["amount"]:,.2f}' for x in visible}
    selected = st.selectbox("Inspect case", list(labels), format_func=labels.get, key="selected")
    case = next(x for x in cases if x["number"] == selected)
    with st.expander("Payment details"):
        st.dataframe(
            [
                {
                    "Hour": case["step"],
                    "Receipts (24 h)": case["received_24h"],
                    "Origin tx (24 h)": case["origin_tx_24h"],
                    "Channel": case["channel"].title(),
                    "Device": "New" if case["new_device"] else "Known",
                    "Address mismatch": "Yes" if case["address_mismatch_flag"] else "No",
                    "Failed attempts": case["failed_attempts"],
                }
            ],
            hide_index=True,
        )
    if case in pending:
        left, right = st.columns(2)
        for col, action in [(left, "Hold"), (right, "Release")]:
            if col.button(action, key=f"{action}_{selected}", use_container_width=True):
                case["decision"] = "Held" if action == "Hold" else "Released"
                st.rerun()
    else:
        resolve(case)


def score_batch():
    for record in examples:
        submit(record)
    st.session_state.selected = max(cases[: len(examples)], key=lambda x: x["score"])["number"]


def chart(data, columns, rate):
    df = data.rename(columns=columns).melt("end", list(columns.values()), var_name="Metric")
    domain = list(columns.values())
    palette = ["#317F79", "#793E28", "#46697C"][: len(domain)]
    vertical = alt.Scale(domain=[0, 1]) if rate else alt.Scale(zero=True)
    base = alt.Chart(df).encode(
        x=alt.X("end:Q", title="Window end (simulation hour)", scale=alt.Scale(zero=False)),
        y=alt.Y("value:Q", title=None, scale=vertical, axis=alt.Axis(format=".0%" if rate else ".2f", tickCount=5)),
        color=alt.Color("Metric:N", scale=alt.Scale(domain=domain, range=palette), legend=alt.Legend(orient="top", title=None)),
        tooltip=["end:Q", "Metric:N", alt.Tooltip("value:Q", format=".2%" if rate else ".4f")],
    )
    markers = alt.Shape("Metric:N", scale=alt.Scale(domain=domain, range=["circle", "square", "triangle-up"][: len(domain)]))
    plot = base.mark_line() + base.mark_point(filled=False, size=40).encode(shape=markers)
    if not rate:
        guide = alt.Chart(pd.DataFrame({"cut": [0.20]})).mark_rule(strokeDash=[4, 3], color="#424B4F").encode(y="cut:Q")
        plot += guide
    st.altair_chart(plot.properties(height=240).configure_view(stroke=None), theme=None, use_container_width=True)


def monitoring():
    head_left, head_right = st.columns([4, 1])
    head_left.subheader("Live requests", anchor=False)
    head_right.button("Refresh", type="tertiary")

    m = monitor()
    fields = [("Requests", "n", ","), ("Outcomes", "labeled", ","), ("Precision", "precision", ".1%"), ("Recall", "recall", ".1%")]
    for col, (name, key, fmt) in zip(st.columns(4), fields):
        col.metric(name, "–" if m[key] is None else format(m[key], fmt))

    status = {"ok": "Normal", "wait": "Insufficient data", "check": "Investigate"}
    with st.expander("Live checks (last 500 requests)", expanded="check" in (m["drift"], m["performance"])):
        st.markdown(f'**Drift**  {status[m["drift"]]}   ·   **Performance**  {status[m["performance"]]}')
        if m["n"]:
            st.dataframe(
                [{"Amount PSI": m["amount_psi"], "Type PSI": m["type_psi"], "New device PSI": m["new_device_psi"]}],
                hide_index=True,
            )
        st.markdown(
            """| Alert | Trigger | Minimum sample |
|---|---|---|
| Drift | PSI ≥ 0.20 | 200 requests |
| Precision | Below 5% | 50 labeled alerts, 90% coverage |
| Recall | Below 25% | 50 frauds, 90% coverage |"""
        )

    st.subheader("Historical replay", anchor=False)
    replay = read_replay()
    left, right = st.columns(2)
    with left:
        st.markdown("**Detection rates over 24 hours**")
        chart(replay, {"precision": "Precision", "recall": "Recall"}, True)
    with right:
        st.markdown("**Population stability index (PSI)**")
        chart(replay, {"amount_psi": "Amount", "type_psi": "Type", "new_device_psi": "New device"}, False)
    with st.expander("Window counts and alerts"):
        st.dataframe(replay, hide_index=True)


money = st.column_config.NumberColumn(format="accounting")
top_left, top_right = st.columns([5, 1])
top_left.title("Payment review", anchor=False)
top_right.link_button("API docs", "http://127.0.0.1:7860/docs", type="tertiary")
review, trends = st.tabs(["Simulator", "Monitoring"])
with review:
    inputs, desk = st.columns([4, 6], gap="large")
    with inputs:
        entry()
    with desk:
        queue()
with trends:
    monitoring()
