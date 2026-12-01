# Day 5 — FAQ RAG, Conversation Memory and Agent Evaluation

## Goal
Extend the Day 4 FreshMart agent with a supermarket FAQ knowledge base, retrieval-augmented generation (RAG), thread-based conversation memory, and a small response-evaluation suite. Day 4 product, store-hours, billing and order tools remain available.

## New concepts
- **FAQ knowledge base:** `data/supermarket_faq.json` stores sample supermarket policy answers.
- **RAG:** Chroma stores FAQ embeddings and retrieves relevant entries for policy questions. Groq receives retrieved text rather than being asked to invent store policies.
- **Conversation memory:** LangGraph `InMemorySaver` keeps messages for a thread ID. Use `/new customer_id` to switch customers. The same ID resumes its conversation while a different ID has separate memory.
- **Evaluation:** `tests.csv` contains questions and expected keywords. `/test` runs each question in a fresh thread and prints a keyword smoke-test score.

## Install Day 5 dependencies
Run from the project root with the virtual environment activated:

```powershell
pip install -r requirements-day5.txt
```

The first run downloads the `sentence-transformers/all-MiniLM-L6-v2` embedding model. It can take a while and needs internet access once. Chroma data is persisted under `data/chroma_faq_db/`.

## Run

```powershell
python "Day 5/task_5.py"
```

## Try these questions
- What is the return policy?
- What should I do if I receive a damaged product?
- Do you provide home delivery?
- Find Milk 1L.
- Calculate the bill for 2 Milk 1L packets.
- My name is Anil.
- What is my name?

Then enter `/new customer_b` and ask `Do you remember my name?` to check that a different thread does not inherit the first customer's conversation.

Enter `/test` to run the keyword-based smoke tests, or `exit` to stop.

## Important notes
- FAQ content is explicitly sample guidance for this educational prototype, not a real retailer's approved policy. Replace it with verified store policies before real use.
- `InMemorySaver` memory lasts only while the Python process is running. It is not permanent customer storage. Do not store sensitive customer information in this demo.
- Keyword tests are smoke tests, not a guarantee of semantic correctness; model wording can vary.
- Order logging still uses the Day 4 optional Google Sheets configuration. The prototype does not process payments or reserve inventory.
- Never commit `.env`, API keys, or Google service-account credentials.
