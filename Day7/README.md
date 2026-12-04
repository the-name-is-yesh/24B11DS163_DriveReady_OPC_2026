# SmartMart AI — Day 7: Owner Approval for a Demo Supermarket Order

## 1. Project overview

This is a standalone LangGraph learning exercise adapted from the supplied GYMNEX approval example for the **SmartMart AI supermarket agent**.

It extracts a customer's order request, validates the customer's details and a product against a local demo catalogue, pauses for an owner decision, and writes the request to `data/order_requests.csv` only after approval.

**Important:** This exercise does not connect to or update the full SmartMart AI SQLite/SQLAlchemy database, inventory, cart, checkout, payment provider, or live order system. Product prices and stock in `tools.py` are sample data. Integrate the workflow with your existing database before using it for real orders.

## 2. Graph architecture

```text
                 __start__
                     |
                     v
                order_intake
        (extract + validate order)
                     |
                     v
                owner_approval
                   interrupt
                 /          \
            approved        declined
                v               v
           operations         decline
        (save demo CSV)      (no write)
                 \             /
                    __end__
```

## 3. Files

- `app.py` — terminal loop and owner approval prompt.
- `graph.py` — Pydantic structured extraction and four-node LangGraph.
- `tools.py` — Groq model setup, demo catalogue, and CSV writer.
- `requirements.txt` — Python dependencies.
- `.env.example` — environment variable template.
- `data/` — CSV output folder, created when an approved request is saved.

## 4. Demo catalogue

| Product | Price | Unit | Demo stock |
|---|---:|---|---:|
| Rice | ₹65 | kg | 100 kg |
| Milk | ₹30 | litre | 50 litres |
| Eggs | ₹7 | piece | 300 pieces |
| Bread | ₹40 | loaf | 35 loaves |
| Chicken | ₹200 | kg | 25 kg |
| Apples | ₹160 | kg | 20 kg |
| Cooking Oil | ₹145 | litre | 30 litres |

Edit `PRODUCTS` in `tools.py` to change the sample data. The prices and stock are not live inventory values.

## 5. How the nodes work

1. **`order_intake`** — extracts customer name, email, phone, product and quantity. It validates the email, checks that the product exists in the demo catalogue, verifies the requested quantity against demo stock, and calculates the total. It does not write to the CSV.
2. **`owner_approval`** — pauses with LangGraph `interrupt()` and asks the owner to approve or decline.
3. **`operations`** — appends the order request to CSV only after an approval response resumes the graph.
4. **`decline`** — returns a rejection message and does not write a row.

Accepted approval responses are `yes`, `y`, and `approve`. Any other response is treated as a decline.

## 6. Setup in VS Code (Windows / Python 3.12)

Open this folder in VS Code and run these commands in the terminal:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and replace `your_groq_api_key_here` with your own Groq API key. You may set `GROQ_MODEL` to another model available to your account.

Run:

```powershell
python app.py
```

Example request (use a valid email and phone number):

```text
My name is Ravi Kumar, email ravi@example.com, phone 9876543210.
I want to order 2 kg of rice.
```

The model should extract the order details. Review the owner approval summary, then enter `yes` or `no`.

## 7. Test cases

| Test | Expected outcome |
|---|---|
| Valid order for an available catalogue item, then `yes` | One row appended to `data/order_requests.csv` |
| Valid order, then `no` | No row written |
| Unsupported product | Validation error; no row written |
| Quantity greater than listed demo stock | Validation error; no row written |
| Missing/invalid customer email | Structured extraction/validation error; no row written |

## 8. Notes and limitations

- `InMemorySaver()` keeps checkpoints in memory; it is not persistent across process restarts.
- A new thread ID is generated for each customer request, and the same thread configuration is reused when resuming its approval interrupt.
- CSV output is only a demo record. It does not reserve stock, create a real order, charge a customer, or update your existing SmartMart database.
- Before production use, replace the sample catalogue lookup with your existing database/service layer and enforce owner/admin authorization on the backend.
