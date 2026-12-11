import logging
import re

from langgraph.runtime import Runtime

from ..context import Context
from ..prompts import DECISION_PROMPT
from ..state import AgentState
from .utils import get_latest_query

logger = logging.getLogger(__name__)

# Standalone arithmetic has a deterministic route, even if the LLM is unavailable.
_ARITHMETIC = re.compile(
    r"(?:what is\s+|calculate\s+)?-?\d+(?:\.\d+)?"
    r"(?:\s*[+*/×÷−-]\s*-?\d+(?:\.\d+)?)+\s*[?=.!]?",
    re.IGNORECASE,
)


async def check_research_scope(state: AgentState, runtime: Runtime[Context]) -> dict[str, bool]:
    question = state.get("sanitized_query") or get_latest_query(state["messages"])
    if _ARITHMETIC.fullmatch(question.strip()):
        return {"out_of_scope": True}

    try:
        llm = runtime.context.llm_client.get_langchain_model(model=runtime.context.model_name, temperature=0.0)
        reply = await llm.ainvoke(DECISION_PROMPT.format(question=question))
        decision = reply.text.strip().upper()
    except Exception:
        logger.warning("Scope check unavailable, continuing to paper retrieval", exc_info=True)
        return {"out_of_scope": False}

    # Only an explicit domain rejection should prevent a paper search.
    return {"out_of_scope": decision == "RESPOND"}
