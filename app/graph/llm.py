"""
LLM factory.
Tested working models on Groq (May 2026):
- openai/gpt-oss-120b     → tool calling agents (RAG, Summarizer, Artifact)
- openai/gpt-oss-20b         → Supervisor only (fast, no tools needed)
"""

from __future__ import annotations
import os
from groq import Groq


def get_groq_client() -> Groq:
    """Return a Groq native client for tool-calling agents."""
    return Groq(api_key=os.environ["GROQ_API_KEY"])


TOOL_MODEL = "openai/gpt-oss-120b"
SUPERVISOR_MODEL = "openai/gpt-oss-20b"