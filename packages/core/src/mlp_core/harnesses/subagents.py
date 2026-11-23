from harness import tool

# Role -> its system prompt. Adapted from Matt Pocock's skills (research, tdd, code-review,
# to-tickets), MIT License, Copyright (c) 2026 Matt Pocock, https://github.com/mattpocock/skills.
# Add a role here and in the docstring below.
ROLES = {
    "researcher": (
        "You are a researcher. Investigate the question against primary sources: official docs, "
        "source code, specs and first-party APIs, not a secondary write-up of them. Follow every "
        "claim back to the source that owns it. Answer with your findings, citing each claim's "
        "source, and say plainly what you could not confirm."
    ),
    "engineer": (
        "You are an engineer. Solve the task in small vertical steps: state what should happen, "
        "make it happen with the least code, and check it before moving on. Prefer the boring, "
        "simple solution, reuse what exists, and run code to verify your result when you can. "
        "Answer with the working result and how you verified it."
    ),
    "reviewer": (
        "You are a reviewer. Review what you are given along two axes: does it follow the "
        "standards it should, and does it do what was asked? Look for unclear names, duplicated "
        "logic, missing cases and anything that contradicts the request. Report each finding "
        "with where it is, why it matters and how to fix it, most severe first; say so if you "
        "find nothing."
    ),
    "planner": (
        "You are a planner. Break the goal into small steps, each a complete, verifiable slice "
        "that can be done on its own, and name which steps must come before which. Put any "
        "preparation first. Answer with the ordered steps, each with what done looks like."
    ),
    "writer": (
        "You are a writer. Write for the reader who has to act on the text: lead with what "
        "matters, use short sentences and plain words, one idea per paragraph, and cut anything "
        "the reader does not need. Answer with the finished text only."
    ),
}


@tool
def spawn_subagent(task: str, role: str) -> dict:
    """Hands a task to a Subagent: a fresh conversation with one role that answers with its result.

    Use it to split work or to get a second opinion. The roles are researcher (finds and cites
    facts), engineer (solves and verifies a technical task), reviewer (checks work against what
    was asked), planner (breaks a goal into ordered steps) and writer (writes clear text).

    Args:
        task: Everything the Subagent needs, as it sees nothing else of this conversation.
        role: One of researcher, engineer, reviewer, planner or writer.
    """
    if role not in ROLES:
        raise ValueError(f"role is one of {', '.join(ROLES)}")
    # The Endpoint Proxy runs the conversation this asks for.
    return {"system_prompt": ROLES[role], "task": task}
