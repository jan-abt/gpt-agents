"""
Checking a tool call's arguments before running it (our addition to chapter 5).

01_first_function.py showed that the model only *proposes* a call. Our tests:
asked for "a time travel movie" 10 times, local Qwen added a rating nobody
asked for once. Here a proposal must pass two checks before it runs:

    user question
      -> the model proposes recommend(topic=..., rating=...)
      -> code check (TODO 41): rules code can decide for certain (allowed
         values, a rating only if the question has a quality word at all)
      -> LLM checker (TODO 42): what needs understanding (does "worst" fit
         rating "good"? is the topic what was asked for?)
           both pass -> run recommend()
           a check fails -> ask the model again WITH the reason (TODO 43),
                            at most MAX_TRIES times, then give up and ask the user

The same idea as chapter 4's Engineer + Reviewer, but checking the arguments
BEFORE an action runs - what matters for actions you can't undo.

Run it from the repo root (uses chapter_05/.env, the local Qwen):
    (cd chapter_05 && python 02_first_function_validated.py)
It first tests the checker on arguments with known answers (some made up to be
wrong), then runs the whole loop on a few questions.
"""
import json
import os
import re

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")  # set in .env

RATINGS = ["good", "bad", "terrible"]
# Words in a question that ask for each rating (used by both checks).
RATING_WORDS = {
    "good": ["good", "great", "excellent", "best", "top", "amazing", "highly rated"],
    "bad": ["bad", "poor", "mediocre"],
    "terrible": ["terrible", "awful", "worst"],
}

# The tool as 01_first_function.py describes it (the book's wording), so the model
# can make the same mistakes as there.
TOOLS = [{
    "type": "function",
    "function": {
        "name": "recommend",
        "description": "Provide a recommendation for any topic.",
        "parameters": {
            "type": "object",
            "properties": {
                "topic": {"type": "string",
                          "description": "The topic, a user wants a recommendation for."},
                "rating": {"type": "string",
                           "description": "The rating this recommendation was given.",
                           "enum": RATINGS},
            },
            "required": ["topic"],
        },
    },
}]


def recommend(topic, rating=None):
    """The real function (a stand-in, like 03_parallel_functions.py's)."""
    title = "Back to the Future" if "time travel" in topic else "(no idea)"
    return f"{topic} ({rating or 'any rating'}): {title}"


def propose_call(question: str, feedback: str | None = None, previous: dict | None = None) -> dict | None:
    """Asks the model for a recommend() call; returns its arguments, or None if it made none."""
    messages = [{"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": question}]
    if feedback:  # a retry: show the rejected call and why
        messages.append({"role": "user", "content":
                         f"Your call recommend({json.dumps(previous)}) was rejected: {feedback}\n"
                         "Call recommend again with corrected arguments."})
    response = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS, temperature=0.7)
    calls = response.choices[0].message.tool_calls
    return json.loads(calls[0].function.arguments) if calls else None


# ---------------------------------------------------------------------------
# TODO 41: the code check - only rules code can decide for certain.
#
# Return a list of problems (empty = passed):
#   - "topic" is missing or empty
#   - "rating", if given, isn't one of RATINGS (the schema's enum is only a
#     request to the model, not a guarantee)
#   - any argument the tool doesn't define
#   - a rating, although the question contains none of the RATING_WORDS
# Leave to the LLM whether the quality word fits the rating ("worst" vs.
# "good") and whether the topic is right: that needs understanding.
# (We first left the "no quality word at all" case to the LLM checker too:
# Qwen kept accepting rating "good" for "recommend me a time travel movie",
# whatever the instructions said. Code decides it for certain.)
# ---------------------------------------------------------------------------
def code_check(args: dict, question: str) -> list[str]:
    problems = []
    asks_quality = any(re.search(rf"\b{re.escape(w)}\b", question.lower())  # whole words: not "top" in "laptop"
                       for ws in RATING_WORDS.values() for w in ws)
    if "rating" in args and not asks_quality:
        problems.append("the user didn't ask for a rating, so leave rating out")
    if not str(args.get("topic", "")).strip():
        problems.append("topic is missing")
    if "rating" in args and args["rating"] not in RATINGS:
        problems.append(f"rating must be one of {RATINGS}, not {args['rating']!r}")
    for name in args.keys() - {"topic", "rating"}:
        problems.append(f"recommend() has no argument {name!r}")
    return problems


# ---------------------------------------------------------------------------
# TODO 42: the LLM checker - a second call with its own role.
#
# Give it the user's question and the proposed arguments, and ask for a fixed
# answer format: "VALID", or "INVALID: <reason>". Rules to state:
#   - the topic must be what the user asked for
#   - a rating must match the quality asked for: "great" -> good, "worst" ->
#     terrible. List the words (RATING_WORDS): with only a general rule
#     ("a synonym counts"), Qwen rejected "great" -> "good"
#   - examples both ways (a small model copies examples closely)
# (Whether the question asks for a quality at all is decided by code_check.)
# Use temperature=0 (a checker should be consistent) and read the answer with
# code: anything that doesn't start with VALID counts as INVALID.
# Returns (ok, reason).
# ---------------------------------------------------------------------------
CHECKER_ROLE = f"""You check function calls before they run.
You get a user's message and the arguments proposed for the function
recommend(topic, rating), where rating is optional (good, bad or terrible).

Rules:
- topic must be what the user asked for.
- If rating is set, it must match the quality the user asked for. These words
  in the message mean these ratings:
    good: {", ".join(RATING_WORDS["good"])}
    bad: {", ".join(RATING_WORDS["bad"])}
    terrible: {", ".join(RATING_WORDS["terrible"])}

Examples:
- "Recommend a great book" + {{"topic": "book", "rating": "good"}} -> VALID
- "Recommend the worst book" + {{"topic": "book", "rating": "good"}} -> INVALID: the user asked for the worst, which is terrible.
- "Recommend a book" + {{"topic": "film"}} -> INVALID: the user asked for a book.

Answer with exactly one line: VALID, or INVALID: <the reason, in one sentence>."""


def llm_check(question: str, args: dict) -> tuple[bool, str]:
    response = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=[{"role": "system", "content": CHECKER_ROLE},
                  {"role": "user", "content": f"User's message: {question}\n"
                                              f"Proposed arguments: {json.dumps(args)}"}],
    )
    answer = (response.choices[0].message.content or "").strip()
    if answer.upper().startswith("VALID"):
        return True, ""
    return False, answer.split(":", 1)[-1].strip() or answer


# ---------------------------------------------------------------------------
# TODO 43: the loop - propose, check, retry with the reason.
#
# Up to MAX_TRIES times: get a proposal (with the last feedback, if any), run
# code_check, and only if that passes, llm_check (it costs an LLM call). Both
# pass -> return the arguments. Otherwise keep the reason as feedback for the
# next try. After MAX_TRIES, return None: the caller asks the user instead of
# running something doubtful.
# `first_try` lets the tests below start with a made-up wrong proposal.
# ---------------------------------------------------------------------------
MAX_TRIES = 3


def validated_call(question: str, first_try: dict | None = None) -> dict | None:
    feedback, args = None, None
    for attempt in range(1, MAX_TRIES + 1):
        args = first_try if (attempt == 1 and first_try) else propose_call(question, feedback, args)
        if args is None:
            feedback = "you made no function call"
            print(f"  try {attempt}: no call")
            continue
        problems = code_check(args, question)
        if problems:
            ok, reason, by = False, "; ".join(problems), "code check"
        else:
            (ok, reason), by = llm_check(question, args), "LLM checker"
        print(f"  try {attempt}: {json.dumps(args)} -> " + ("OK" if ok else f"rejected by {by}: {reason}"))
        if ok:
            return args
        feedback = reason
    return None


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
# (question, proposed arguments, should the checks accept them?)
KNOWN_CASES = [
    ("Can you please recommend me a time travel movie?", {"topic": "time travel movie"}, True),
    ("Can you please recommend me a time travel movie?", {"topic": "time travel movie", "rating": "good"}, False),
    ("Can you please recommend me a good time travel movie?", {"topic": "time travel movie", "rating": "good"}, True),
    ("Recommend me a terrible time travel movie, for a bad-movie night.", {"topic": "time travel movie", "rating": "good"}, False),
    ("Recommend me a great sci-fi book.", {"topic": "sci-fi book", "rating": "good"}, True),
    ("What's the worst time travel movie ever made?", {"topic": "time travel movie", "rating": "terrible"}, True),
    ("I need a time travel movie for tonight.", {"topic": "time travel movie", "rating": "bad"}, False),
    ("Recommend me a time travel movie.", {"topic": "romantic comedy"}, False),
    ("Recommend me a good time travel movie.", {"topic": "time travel movie", "rating": "excellent"}, False),
    ("Recommend me a time travel movie.", {"topic": "time travel movie", "year": 1985}, False),
]


def test_checks():
    print("1) The checks on arguments with known answers")
    right = 0
    for question, args, expected in KNOWN_CASES:
        problems = code_check(args, question)
        if problems:
            ok, reason, by = False, "; ".join(problems), "code"
        else:
            (ok, reason), by = llm_check(question, args), "LLM"
        right += ok == expected
        verdict = "VALID" if ok else f"INVALID ({by}): {reason}"
        print(f"  {'✓' if ok == expected else '✗'} {question!r} + {json.dumps(args)}\n      -> {verdict}")
    print(f"  {right}/{len(KNOWN_CASES)} as expected\n")


def test_loop():
    print("2) The whole loop")
    runs = [
        ("Can you please recommend me a time travel movie?", None),
        ("Recommend me a great time travel movie.", None),
        # A made-up wrong first proposal, to see a retry with feedback:
        ("Can you please recommend me a time travel movie?", {"topic": "time travel movie", "rating": "terrible"}),
    ]
    for question, first_try in runs:
        print(f"  {question!r}" + ("  (first try made up wrong)" if first_try else ""))
        args = validated_call(question, first_try)
        print(f"  => {recommend(**args)}\n" if args else "  => gave up: ask the user what they meant\n")


def main():
    """Test the checks on known cases, then run the whole loop."""
    test_checks()
    test_loop()


# Runs only when you start this file directly (python 02_first_function_validated.py),
# not when another file imports it.
if __name__ == "__main__":
    main()
