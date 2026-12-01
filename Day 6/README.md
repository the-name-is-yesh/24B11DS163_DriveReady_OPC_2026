# Day 6 — Intent Classification and LangGraph Workflow

## Goal
Extend the Day 5 FreshMart supermarket assistant by routing each customer message through a LangGraph workflow. The classifier selects one of three intents: `order`, `faq`, or `other`.

## What is new?
- **Shared state:** `SuperMarketState` carries the customer's message, detected intent and final reply between graph nodes.
- **Structured intent:** the Pydantic `Intent` model restricts the classifier to `order`, `faq` or `other`.
- **LLM classifier:** Groq classifies the customer's message using structured JSON output.
- **Specialist agents:** the FAQ agent reuses Day 5's product, store-hours and Chroma FAQ tools. The order agent reuses Day 5's product search, bill calculation and confirmed-order tools.
- **Conditional routing:** LangGraph sends the state to the matching specialist node and then to `END`.
- **Diagram and tests:** the program writes `workflow.mmd`, attempts to save `workflow.png`, and supports `/test` for routing examples.

## Intent categories
| Intent | Examples |
|---|---|
| `order` | I want to buy 2 milk packets; calculate my bill; I want to place this order |
| `faq` | What is the price of rice?; Is milk in stock?; What time does the store open?; What is the return policy? |
| `other` | Hello; Good morning; tell me about football |

A message that asks about a product and clearly requests to buy it should be routed to `order`. A question only asking for information should be routed to `faq`.

## Requirements
Complete Day 5 first. Day 6 imports `Day 5/task_5.py` and reuses its FAQ database and tools. Keep the following structure:

```text
project-root/
├── Day 5/
│   └── task_5.py
├── Day 6/
│   ├── README.md
│   ├── task_6.py
│   └── tests.csv
├── data/
│   └── supermarket_faq.json
├── src/
└── .env
```

Use the same project `.venv` used for Days 1–5. From the project root, activate it and install the Day 6 requirements:

```powershell
.venv\Scripts\activate
pip install -r requirements-day6.txt
```

The Day 6 requirements file adds LangGraph if it is not already installed. Do not downgrade your existing LangChain packages to the older versions in the original Gym notebook.

## Run
Run this command from the main project root:

```powershell
python "Day 6/task_6.py"
```

Ask a question, or enter `/test` to run the examples. Enter `exit` to stop.

## Example messages
- What is the monthly price of Basmati Rice?
- Is Milk 1L available?
- I want to buy 2 packets of Milk. My name is Anil.
- Calculate the bill for 1 P001 and 2 P004.
- Hello, good morning!
- What is your return policy?
- I want to buy 2 milk packets. Also, what time do you close?

## Important notes
- Day 6 is a routing demonstration. It does not make the supermarket a production ordering system.
- The order agent must show a bill and obtain explicit customer confirmation before it calls `create_order`.
- The existing Day 4/5 order tool may log an order to Google Sheets only when Sheets is configured. It does not collect payment or reserve stock.
- FAQ answers depend on the sample `data/supermarket_faq.json` file. Replace sample policies with verified store policies before real use.
- The PNG diagram is optional; the Mermaid source is saved as `workflow.mmd` even if PNG rendering is unavailable.
- The routing test score is an LLM-based smoke test, not a guaranteed accuracy metric.
- Never commit `.env`, API keys, Google service-account files or `.venv` to GitHub.
