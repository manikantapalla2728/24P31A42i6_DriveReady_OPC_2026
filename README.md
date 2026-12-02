# Drive Ready – AI Agents | One Person Company (OPC) 2026

Daily practical tasks for the AI Agents training program (Department of Technical Training, Aditya University).
Case study throughout: **Sweet Crumbs Home Bakery**, an AI team built step by step.

## Progress

| Day | Topic | Folder |
|-----|-------|--------|
| 1 | How LLMs work and your first API call | [Day-1](Day-1) |
| 2 | Prompts, memory and the Python agents need | [Day-2](Day-2) |
| 3 | Your first agent, and LangChain | [Day-3](Day-3) |
| 4 | Tools, structured output and Google Sheets | [Day-4](Day-4) |
| 5 | Memory and RAG: an agent that looks things up | [Day-5](Day-5) |
| 6 | Workflows, planning and LangGraph | [Day-6](Day-6) |
| 7 | VS Code, hand-offs and owner approval | [Day-7](Day-7) |
| 8 | An AI workforce with a supervisor | [Day-8](Day-8) |

## Setup

```bash
pip install -r requirements.txt
export GROQ_API_KEY="your-key"     # Windows PowerShell: $env:GROQ_API_KEY="your-key"
cd Day-1 && python task.py
# Day 7 and Day 8 are VS Code projects: see the README inside each folder
```

Get a free key from [console.groq.com](https://console.groq.com). Never commit your key; it is read from the environment (or Colab Secrets).

Days 7 and 8 read the key from a `.env` file (copy `.env.example` to `.env`). `.env` is in `.gitignore`, so it is never uploaded.
