# Day 2 — Stateful conversation with the Groq SDK

## Goal
Use the OpenAI-compatible Groq endpoint directly, maintain short conversation history,
and introduce reusable Python functions and a logging decorator.

## Run
```bash
python "Day 2/task_2.py"
```

The script uses `GROQ_API_KEY` and `GROQ_MODEL` from `.env`. Conversation history is held
in memory for this run only; it is not saved to a database.
