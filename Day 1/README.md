# Day 1 — A constrained Groq-powered assistant

## Goal
Call Groq through LangChain's `ChatGroq`, load the sample product catalogue, and add a
basic prompt guard.

## Run
From the project root:

```bash
python "Day 1/task_1.py"
```

Set `GROQ_API_KEY` in `.env` first. Try asking for product prices, then try an unrelated
question or a prompt that asks the bot to reveal its hidden instructions.

## Concepts
- Environment variables and API keys
- System prompts and user messages
- A simple input guard
- Loading local JSON data

The guard is intentionally a beginner-friendly heuristic, not a complete security system.
