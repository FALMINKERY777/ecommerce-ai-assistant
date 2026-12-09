# Task 2 – KPI Dashboard with AI Assistant

Run locally:
```bash
pip install -r requirements.txt
streamlit run app.py
```
Set `OPENAI_API_KEY` as a Streamlit secret (never commit it to GitHub).
For Streamlit Cloud, open the deployed app's Settings → Secrets and add:
```toml
OPENAI_API_KEY = "your-real-api-key"
```
The app generates 750 dummy order records and uses the OpenAI API to explain calculated data.
