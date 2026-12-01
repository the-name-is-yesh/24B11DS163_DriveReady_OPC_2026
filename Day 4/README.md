# Day 4 — Tool-calling agent, Pydantic and Google Sheets

## Goal
Create a LangChain agent that can call deterministic tools for product search, store hours,
bill calculation and confirmed order logging. Validate customer/order inputs with Pydantic.
Google Sheets logging is optional.

## Run
```bash
python "Day 4/task_4.py"
```

## Google Sheets
Follow the setup in the root README. Set `GOOGLE_SHEET_ID` and, for local execution,
`GOOGLE_SERVICE_ACCOUNT_FILE`. The target spreadsheet must already exist and be shared
with the service account email as Editor. In Colab, interactive authentication is used
when no service-account file is supplied.

## Safety / scope
The `create_order` tool requires an explicit `confirmed=true` value. It only writes a
simple order summary; it does not reserve inventory or process payment.
