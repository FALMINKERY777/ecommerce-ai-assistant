
import os
import streamlit as st
import pandas as pd
from data import make_data
from google import genai

st.set_page_config(
    page_title="E-Commerce AI Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 E-Commerce Dashboard + AI Assistant")
st.caption("Ask questions about revenue, time periods, categories, and regions.")

# generates dummy data
df = make_data(750)

regions = ["All regions"] + sorted(df["region"].unique().tolist())
categories = ["All categories"] + sorted(df["category"].unique().tolist())

# adding sidebar filters
with st.sidebar:
    st.header("Data filters")
    selected_region = st.selectbox("Region", regions)
    selected_category = st.selectbox("Category", categories)

filtered = df.copy()

if selected_region != "All regions":
    filtered = filtered[filtered["region"] == selected_region]

if selected_category != "All categories":
    filtered = filtered[filtered["category"] == selected_category]

# yesterday's KPIs
today = pd.Timestamp.today().normalize()
yesterday = today - pd.Timedelta(days=1)

yday = filtered[
    filtered["order_date"].dt.normalize() == yesterday
]

revenue = yday["revenue"].sum()
orders = yday["order_id"].nunique()
aov = revenue / orders if orders else 0

st.subheader("Yesterday's business")

a, b, c = st.columns(3)
a.metric("Total revenue", f"€{revenue:,.2f}")
b.metric("Number of orders", f"{orders:,}")
c.metric("Average order value", f"€{aov:,.2f}")

# the revenue over the last 30 days
last30 = filtered[
    (filtered["order_date"] >= today - pd.Timedelta(days=30)) &
    (filtered["order_date"] < today)
]

l, r = st.columns(2)

with l:
    st.subheader("Daily revenue – last 30 days")
    daily = last30.groupby(
        last30["order_date"].dt.date
    )["revenue"].sum()
    st.line_chart(daily)

with r:
    st.subheader("Revenue by category")
    st.bar_chart(last30.groupby("category")["revenue"].sum())

# ai chatbot
st.divider()
st.subheader("Ask the AI assistant")

st.write(
    "Examples: What was revenue in the previous week? "
    "Which category earned the most? Compare revenue by region."
)

# store conversation history
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question about the sales data...")

if question:
    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.markdown(question)

    # determines requested time period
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

    by_category = (
        period_df.groupby("category")["revenue"]
        .sum().round(2).to_dict()
    )

    by_region = (
        period_df.groupby("region")["revenue"]
        .sum().round(2).to_dict()
    )

    # prepares factual data for Gemini
    data_context = (
        f"Period: {period_name}. "
        f"Total revenue: €{total:,.2f}. "
        f"Number of orders: {count}. "
        f"Revenue by category: {by_category}. "
        f"Revenue by region: {by_region}. "
        f"Current filters: region={selected_region}; "
        f"category={selected_category}."
    )

    # reads Gemini API key securely
    api_key = None

    try:
        api_key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        api_key = None

    api_key = api_key or os.getenv("GEMINI_API_KEY")

    with st.chat_message("assistant"):

        if not api_key:
            answer = (
                "Gemini API key is not configured. Please add "
                "GEMINI_API_KEY in Streamlit Cloud → Settings → Secrets. "
                f"Your {period_name} revenue is €{total:,.2f} "
                f"across {count} orders. "
                f"By category: {by_category}. "
                f"By region: {by_region}."
            )

        else:
            try:
                # connects to Google Gemini
                client = genai.Client(api_key=api_key)

                # includes recent conversation history
                history = "\n".join(
                    f"{m['role'].upper()}: {m['content']}"
                    for m in st.session_state.messages[-8:]
                )

                prompt = f"""
You are an e-commerce sales data assistant.

Answer the user's questions clearly and briefly.

Use ONLY the supplied data. Never invent figures.
If the data does not answer a question, say so.
Always explain which time period you used.

DATA CONTEXT:
{data_context}

RECENT CONVERSATION:
{history}

USER QUESTION:
{question}
"""

                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=prompt
                )

                answer = response.text or (
                    "Gemini returned an empty response. Please try again."
                )

            except Exception as exc:
                answer = (
                    "I couldn't contact Gemini. Please check your API key, "
                    "model access and API quota. "
                    f"Technical detail: {exc}"
                )

        st.markdown(answer)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )

# displays generated data
with st.expander("View generated data"):
    st.write(f"Dataset size: {len(df)} rows.")
    st.dataframe(filtered, use_container_width=True)

st.info("The data is synthetic dummy data generated by the application.")
