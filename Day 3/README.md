# Day 3 — LangChain prompt chain and evaluation

## Goal
Build a reusable LangChain prompt chain, then evaluate it against a small CSV test set.
The optional agent preview demonstrates the LangChain agent API without making it the
main learning task.

## Run
```bash
python "Day 3/task_3.py"
```

Choose `1` to chat, `2` to run the offline catalogue evaluation, or `3` to inspect the
agent setup. The evaluation checks deterministic catalogue retrieval and does not call
the LLM, so it can be run without a Groq key.
