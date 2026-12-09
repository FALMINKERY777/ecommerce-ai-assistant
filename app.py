import os
import streamlit as st
import pandas as pd
from data import make_data

st.set_page_config(page_title="E-Commerce AI Assistant", page_icon="🤖", layout="wide")
st.title("🤖 E-Commerce Dashboard + AI Assistant")
st.caption("Ask questions about revenue, time periods, categories, and regions.")

df = make_data(750)
regions = ["All regions"] + sorted(df["region"].unique().tolist())
categories = ["All categories"] + sorted(df["category"].unique().tolist())

with st.sidebar:
    st.header("Data filters")
    selected_region = st.selectbox("Region", regions)
    selected_category = st.selectbox("Category", categories)

filtered = df.copy()
if selected_region != "All regions":
    filtered = filtered[filtered["region"] == selected_region]
if selected_category != "All categories":
    filtered = filtered[filtered["category"] == selected_category]

today = pd.Timestamp.today().normalize()
yesterday = today - pd.Timedelta(days=1)
yday = filtered[filtered["order_date"].dt.normalize() == yesterday]
revenue = yday["revenue"].sum()
orders = yday["order_id"].nunique()
aov = revenue / orders if orders else 0

st.subheader("Yesterday's business")
a, b, c = st.columns(3)
a.metric("Total revenue", f"€{revenue:,.2f}")
b.metric("Number of orders", f"{orders:,}")
c.metric("Average order value", f"€{aov:,.2f}")

last30 = filtered[
    (filtered["order_date"] >= today - pd.Timedelta(days=30)) &
    (filtered["order_date"] < today)
]
l, r = st.columns(2)
with l:
    st.subheader("Daily revenue – last 30 days")
    daily = last30.groupby(last30["order_date"].dt.date)["revenue"].sum()
    st.line_chart(daily)
with r:
    st.subheader("Revenue by category")
    st.bar_chart(last30.groupby("category")["revenue"].sum())

st.divider()
st.subheader("Ask the AI assistant")
st.write("Examples: “What was revenue in the previous week?”, “Which category earned the most in the last 30 days?”, “Compare revenue by region.”")

# Store the conversation in Streamlit's session state so it remains visible after reruns.
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question about the sales data...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Prepare factual summaries from the dataset. The AI explains these figures;
    # it is instructed not to invent numbers.
    q = question.lower()
    if "previous week" in q or "last week" in q or "7 days" in q:
        start_date = today - pd.Timedelta(days=7)
        period_name = "previous 7 days"
    elif "yesterday" in q:
        start_date = yesterday
        period_name = "yesterday"
    else:
        start_date = today - pd.Timedelta(days=30)
        period_name = "last 30 days"

    period_df = filtered[
        (filtered["order_date"] >= start_date) &
        (filtered["order_date"] < today)
    ]
    total = float(period_df["revenue"].sum())
    count = int(period_df["order_id"].nunique())
    by_category = period_df.groupby("category")["revenue"].sum().round(2).to_dict()
    by_region = period_df.groupby("region")["revenue"].sum().round(2).to_dict()

    data_context = (
        f"Period: {period_name}. Revenue: €{total:,.2f}. Orders: {count}. "
        f"Revenue by category: {by_category}. Revenue by region: {by_region}. "
        f"Current filters: region={selected_region}; category={selected_category}."
    )

    api_key = None
    try:
        api_key = st.secrets.get("OPENAI_API_KEY")
    except Exception:
        api_key = None
    api_key = api_key or os.getenv("OPENAI_API_KEY")

    with st.chat_message("assistant"):
        if not api_key:
            answer = (
                "The dashboard data is ready, but no OpenAI API key is configured yet. "
                "Add OPENAI_API_KEY in Streamlit Cloud → app → Settings → Secrets "
                "(or in a local .streamlit/secrets.toml file), then restart the app. "
                f"For your selected filters, the {period_name} summary is: "
                f"revenue €{total:,.2f} across {count} orders. "
                f"By category: {by_category}. By region: {by_region}."
            )
            st.markdown(answer)
        else:
            try:
                from openai import OpenAI
                client = OpenAI(api_key=api_key)
                history = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.messages[-8:]
                ]
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are an e-commerce sales data assistant. Answer clearly "
                                "and briefly using only the supplied data context. Never invent "
                                "figures. If the context does not answer a question, say so. "
                                "Explain the period used."
                            ),
                        },
                        {"role": "system", "content": "DATA CONTEXT: " + data_context},
                        *history,
                    ],
                    temperature=0.2,
                )
                answer = response.choices[0].message.content
                st.markdown(answer)
            except Exception as exc:
                answer = (
                    "I couldn't contact the AI service. Check that the API key is valid, "
                    "that billing/access is enabled, and that the openai package is installed. "
                    f"Technical detail: {exc}"
                )
                st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})

with st.expander("View generated data"):
    st.write(f"Dataset size: {len(df)} rows.")
    st.dataframe(filtered, use_container_width=True)

st.info("The data is synthetic dummy data generated by the application.")
