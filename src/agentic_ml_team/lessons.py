"""General lessons: a short list that the proposer gets on every task (#203).

They are about how to do research and name nothing of any task, as no agent may learn about one task
while it works on another. Only a person adds to them, in a pull request.
"""

LESSONS = (
    "Change one thing at a time, so that the score says something about that thing.",
    "Read what was tried before you choose. An idea that lost needs a new reason, not new words.",
    "Ask what a loss teaches: was the idea wrong, or was it built in a way that could not show it?",
    "Prefer a change whose result teaches something whichever way it goes.",
    "A gain of about the size of the noise is not a gain yet.",
    "A change that helps one thing and hurts a guarded one is a trade, not an improvement.",
    "If several variants of an idea lost, leave the idea and not only the variant.",
    "An idea whose code failed was never tested. Ask for a simpler way to build it.",
)


def render() -> str:
    return "\n".join(f"- {lesson}" for lesson in LESSONS)
