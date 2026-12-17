"""Runs a local Ollama model under an (evolved) harness prompt with real access to the corpus tools.

Thin wrapper around submission/agent_tools.run_agent, the same loop the submission uses:
pre-retrieved context labelled with document ids -> forced research step (the model must issue tool
commands) -> optional extra tool rounds -> answer -> forced citations (validated against real documents).
The protocol and citation rules are appended outside the genome, so evolution cannot remove them.
"""

import json
import threading

from optimizer.llm import chat
from submission.agent_tools import Toolbox, format_hits, run_agent, strip_citations

# Ollama's native function calls are converted to the same text commands the parser understands.
_NATIVE_TO_COMMAND = {"deep_search": "DEEP_SEARCH", "search_papers": "SEARCH", "grep": "GREP", "grep_all": "GREP_ALL",
                      "read": "READ", "find_docs": "FIND", "list_tags": "TAGS", "search_tag": "SEARCH_TAG",
                      "search_figures": "FIGURES"}


def _as_command(name: str, arguments: str) -> str:
    try:
        args = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        args = {"query": arguments}
    cmd = _NATIVE_TO_COMMAND.get(name, "SEARCH")
    if name == "grep_all":
        return f"{cmd}: {' && '.join(args.get('patterns', []))}"
    if name == "read":
        return f"{cmd}: {args.get('doc_id', '')} {args.get('start_line', 1)} {args.get('num_lines', 30)}"
    if name == "search_tag":
        return f"{cmd}: {args.get('tag', '')} | {args.get('query', '')}"
    value = next((v for v in args.values() if isinstance(v, str)), "")
    return f"{cmd}: {value}"


class Harness:
    def __init__(self, db, pre_k: int = 4, max_tool_rounds: int = 2, max_tokens: int = 450, cite: bool = True):
        self.db = db
        self.lock = threading.Lock()  # SQLite connection + embedder are shared between worker threads
        self.toolbox = self._locked(Toolbox([db]))
        self.pre_k = pre_k
        self.max_tool_rounds = max_tool_rounds
        self.max_tokens = max_tokens
        self.cite = cite

    def reset_corpus(self):
        """Call after documents are added to the DB so the grep index and document ids are rebuilt."""
        self.toolbox = self._locked(Toolbox([self.db]))

    def _locked(self, toolbox):
        call = toolbox.call

        def locked_call(name, args):
            with self.lock:
                return call(name, args)
        toolbox.call = locked_call
        return toolbox

    def run(self, model: str, base_prompt: str, question: str, instructions: dict | None = None) -> dict:
        """Answer `question` with `model` under `base_prompt` (and optional per-turn `instructions`).

        Returns {"answer" (with citations), "scored_answer" (citations stripped), "trace", "cited"}.
        """
        def generate(messages, max_tokens):
            message = chat(model, messages, max_tokens=max_tokens)
            if getattr(message, "tool_calls", None):
                return "\n".join(_as_command(c.function.name, c.function.arguments) for c in message.tool_calls)
            return (message.content or "").strip()

        with self.lock:
            context = format_hits(self.db.search(question, k=self.pre_k, kind="text"), max_chars=1200,
                                  label=self.toolbox.label)
        result = run_agent(generate, self.toolbox, base_prompt, question, context,
                           answer_tokens=self.max_tokens, max_rounds=self.max_tool_rounds, cite=self.cite,
                           revise=False,  # the score ignores citations; skip the costly rewrite pass
                           instructions=instructions)
        result["scored_answer"] = strip_citations(result["answer"])
        return result
