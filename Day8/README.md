# SmartMart AI — Day 8: Multi-Agent Supervisor Team and Owner Approval

## 1. Project overview

This is a standalone LangGraph learning exercise adapted from the supplied GYMNEX Day 8 pattern for the **SmartMart AI supermarket agent**.

It upgrades the Day 7 order-approval workflow with a supervisor and specialist workers:
- **Sales / customer support** answers catalogue and demo-policy questions and extracts complete order requests.
- **Marketing** drafts promotional copy for a demo Owner request.
- **Owner approval** pauses the graph before any order request is saved.
- **Operations** saves only Owner-approved demo order requests to `data/order_requests.csv`.
- **Supervisor** routes requests and prevents a completed worker from being invoked repeatedly.

**Important:** This project does not connect to or update the full SmartMart AI database, live inventory, cart, checkout, payment provider, or real order system. Catalogue prices and stock are sample data. The `Owner:` prefix is only a local CLI demo shortcut and must never be used as production authentication.

## 2. Graph architecture

```text
                  __start__
                      |
                      v
                  supervisor <------------------------------+
                /      |       \                            |
             sales  marketing  owner_approval                |
               |       |          /      \                   |
               |       |       yes        no                 |
               |       |        v          v                 |
               |       |   operations    decline               |
               +-------+--------+----------+------------------+
                      |
                    FINISH
                      v
                    __end__
```

The supervisor routes a complete extracted order to the approval gate. The approval gate branches to operations only after an affirmative decision. Both operations and decline return to the supervisor, which then finishes the request.

## 3. Files

- `app.py` — terminal interface, demo role marker, owner approval prompt, and file/console logging.
- `team.py` — typed state, structured supervisor decision, routing guards, conditional edges, and `InMemorySaver`.
- `agents.py` — sales, marketing, owner-approval, operations and decline workers.
- `tools.py` — Groq configuration, demo catalogue, product/FAQ tools, and CSV writer.
- `requirements.txt` — Python dependencies.
- `.env.example` — environment variable template.
- `data/` — output folder; `order_requests.csv` is created after an approved demo request.

## 4. Demo catalogue

| Product | Price | Unit | Sample stock |
|---|---:|---|---:|
| Rice | Rs 65 | kg | 100 kg |
| Milk | Rs 30 | litre | 50 litres |
| Eggs | Rs 7 | piece | 300 pieces |
| Bread | Rs 40 | loaf | 35 loaves |
| Chicken | Rs 200 | kg | 25 kg |
| Apples | Rs 160 | kg | 20 kg |
| Cooking Oil | Rs 145 | litre | 30 litres |

These values are sample data in `tools.py`, not live SmartMart inventory.

## 5. How the agents work

### Sales
Answers product, price, sample-stock and basic demo-policy questions using tools. For order intake, it extracts customer name, valid email, phone, product and positive quantity. It checks the product against the demo catalogue and verifies the quantity against listed sample stock. It does not save orders.

### Marketing
Creates a short promotional draft for a request marked with `Owner:` in the local CLI. It must not invent prices, discounts, stock, delivery promises or offers. This marker simulates a role only for the exercise; it is not authentication.

### Supervisor
Uses deterministic guards after a worker has run:
- Completed marketing requests finish.
- Sales questions without a complete order finish.
- A complete order routes to the Owner approval interrupt.
- An order that has completed approval or decline finishes.
- Marketing is blocked for non-Owner role labels.

### Owner approval and operations
`owner_approval` pauses with LangGraph `interrupt()`. Only `yes`, `y`, or `approve` approves. The operations worker appends the demo order to CSV only after approval resumes. Any other response declines without writing a row.

## 6. Setup in VS Code (Windows / Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and replace `your_groq_api_key_here` with your Groq API key. You may set `GROQ_MODEL` to another model available to your account.

Run:

```powershell
python app.py
```

## 7. Example tests

### Product question
```text
What is the price of rice?
```
Expected: the sales agent uses the demo catalogue tool and answers with the listed sample price.

### Complete demo order
```text
My name is Ravi Kumar, email ravi@example.com, phone 9876543210. I want 2 kg of rice.
```
Expected: the app displays the order summary and asks the Owner to approve. Enter `yes` to append one row to `data/order_requests.csv`, or `no` to decline without writing.

### Owner marketing request
```text
Owner: write a short promotion for fresh apples
```
Expected: a promotional draft is returned for review; no order or database write occurs.

### Additional checks
- Unsupported product: no order row should be written.
- Requested quantity above listed sample stock: the sales agent asks for a smaller quantity; no order row should be written.
- Missing required customer details: the agent should ask for the missing details.
- Non-owner promotion request: marketing should not be selected by the supervisor.

## 8. Logging, persistence and limitations

- Logs are written to `smartmart.log` and the terminal.
- `InMemorySaver()` keeps checkpoints in memory and is not persistent across process restarts.
- Every new customer message gets a new thread ID; the same config is reused when resuming the approval interrupt.
- Approved requests are demo CSV rows only. This exercise does not reserve inventory, create a real order, process payment, or update your existing SmartMart AI application.
- For production, replace sample catalogue access with your existing database/service layer and enforce Owner/admin authorization using trusted backend authentication claims.
