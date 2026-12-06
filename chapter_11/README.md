# Chapter 11: Agent planning and feedback (p. 272–298)

**In one sentence:** an agent becomes more than a chatbot when it turns a
goal into a plan, executes it with tools, and uses errors as feedback to
replan.

## Key ideas

- **Planning is essential (11.1, p. 273):** given a multi-step goal, an LLM
  calling one tool at a time easily loses track.
- **Sequential planning (11.2, p. 277):** some platforms (OpenAI Assistants,
  Claude) plan internally; most models can only call tools.
- **A sequential planner (11.3, p. 278):** one LLM call writes the **whole plan
  up front as JSON**, a list of subtasks using only the available functions,
  including a special **for-each**. Then **code** executes the steps, passing
  outputs along. The LLM doesn't even need tool-calling support.
- **Stepwise planners (11.4, p. 285):** reasoning models (OpenAI's o1
  "Strawberry") plan and check themselves internally.
- **Planning + reasoning + evaluation + feedback (11.5, p. 288):** the book's
  synthesis. Planning ahead skips the feedback loop, so feed errors back in.

## Walkthrough

```bash
python chapter_11/01_planner.py
python chapter_11/01_planner.py "Find what Calculus Made Easy says about the letter d in dx, summarize it, and email the summary to my friend."
```
```
goal  ──▶ PLANNER  (one LLM call → JSON plan)          TODO 34
plan  ──▶ EXECUTOR (code runs the steps)               TODO 35 (references), 36 (execution)
error ──▶ FEEDBACK (the planner replans, 3 attempts)   TODO 37
```
The available functions (TODO 33) reuse earlier work:
`search_calculus_book` (chapter 8 embeddings), `summarize` (a semantic
function), `save_file` (writes only into `chapter_11/output/`), `get_tasks`
(the DIY GPTs task API, if running). Steps refer to earlier outputs as `{s1}`.
No model-written code runs: plans can only call these functions.

## A run, step by step (as in a debugger)

What happens when you run `python chapter_11/01_planner.py` without arguments,
in the order the lines execute, starting at `main()`. When execution reaches
a constant or a function defined elsewhere, it's explained at that point. The
values are from a real run; line numbers refer to `01_planner.py`.

**1. Line 271, the goal.** `goal = " ".join(a for a in sys.argv[1:]) or DEFAULT_GOAL`.
`sys.argv[1:]` is everything after the script name, here nothing, so the
joined text is empty and `or` takes `DEFAULT_GOAL` (lines 50–52): *"Find what
the book Calculus Made Easy says about the meaning of the letter d in dx, and
what it says about integration as summing up. Summarize each in two sentences,
and save both summaries together in a file called calculus_notes.txt."* With
arguments, your words would be the goal instead.

**2. Line 272** prints `Model: qwen2.5-7b-instruct` and the goal. `MODEL`
(line 46) comes from `OPENAI_MODEL` in `chapter_11/.env`.

**3. Line 273:** `feedback = []` will collect the error messages of failed
plans.

**4. Line 274** starts the attempt loop: `for attempt in range(1, 4)`, so
1, 2, 3. Now `attempt = 1`.

**5. Line 275, step into `create_plan(goal, feedback)` (line 178).** Its job:
one LLM call that turns the goal into a plan.

- **Lines 179–180:** `feedback` is empty, so `notes = ""`. On a later attempt
  it would read `[FEEDBACK FROM EARLIER PLANS - fix these problems]` followed by
  the errors.
- **Line 183** builds the system message from **`PLANNER_PROMPT`** (lines
  136–160), a template with two gaps, `{functions}` and `{feedback}`:

  | Lines | Part | What it tells the model |
  |---|---|---|
  | 132–136 | the job and rules | make a JSON plan of subtasks; use **only** listed functions; number steps `s1`, `s2`…; refer to an earlier output as `{s1}`, or several as `["{s2}", "{s3}"]`; keep it short |
  | 138–144 | `[SPECIAL FUNCTIONS]` | `for-each` runs a function once per item of a list (args `list`, `function`, `arg`) |
  | 146–152 | `[EXAMPLE]` | a complete plan for a joke goal, with made-up functions, to show the format |
  | 154–156 | `[AVAILABLE FUNCTIONS]`, then the gaps | filled in now |

  The template writes `{{s1}}` because `.format()` treats single braces as
  gaps; the model sees `{s1}`. To fill `{functions}`, Python first calls
  **`describe_functions()`** (line 117), which turns the **`FUNCTIONS`** table
  (lines 101–114: for each function, the real Python function, a description
  and its arguments) into text such as:
  ```
  search_calculus_book
    description: search the book Calculus Made Easy by meaning; returns the two best-matching passages
    args:
    - query: what to look for, in plain words
  ```
  The model only ever sees these descriptions, never the code.
- **Lines 181–187, LLM request 1.** The system message is the filled
  template; the user message is `[GOAL]` plus the goal; `temperature=0`; and
  `response_format` with **`PLAN_SCHEMA`** (lines 162–175) forces the reply
  into JSON: `subtasks`, each with `id`, `function` and `args`, where every
  argument is a text or a list of texts. Qwen returns:
  ```json
  {"subtasks": [
    {"id": "s1", "function": "search_calculus_book", "args": {"query": "meaning of the letter d in dx"}},
    {"id": "s2", "function": "search_calculus_book", "args": {"query": "integration as summing up"}},
    {"id": "s3", "function": "summarize", "args": {"text": "{s1}"}},
    {"id": "s4", "function": "summarize", "args": {"text": "{s2}"}},
    {"id": "s5", "function": "save_file", "args": {"filename": "calculus_notes.txt", "text": ["{s3}", "{s4}"]}}]}
  ```
- **Line 188** turns the reply into Python data and returns the 5 steps.

  Who provides what in this call:

  | Given (code) | Decided by the model |
  |---|---|
  | the JSON format (**guaranteed** by the schema) | that the goal has two topics, so two searches |
  | the rules and `for-each` (requested) | the search wording |
  | which functions exist (requested; checked later by code) | one `summarize` per result, and the order |
  | an example plan | the wiring `{s1}` → s3, `["{s3}", "{s4}"]` → the file |

**6. Line 276** prints `Plan, attempt 1: 5 steps`.

**7. Lines 277–278, step into `execute_plan(plan)` (line 235)**, inside `try`:
a `ValueError` would continue at line 280. Its job: run the steps in order,
with code only, and keep each output. **No LLM decides anything here.**

- **Line 236:** `outputs = {}` will map step id → result.
- **Line 237:** the loop over the steps. First, s1.
- **Line 238:** each argument goes through **`resolve()`** (line 203), which
  replaces `{sN}` references with earlier outputs. **`REF`** (line 200) is the
  pattern `\{(s\d+)\}`. For `"meaning of the letter d in dx"` there's nothing
  to replace, so it comes back unchanged.
- **Line 239** prints `s1: search_calculus_book({"query": "meaning of the letter d in dx"})`.
- **Line 241:** not a `for-each`, so **line 251:** `call(step["function"], args)`.
- **Step into `call()` (line 225),** the safety check: is the function in
  `FUNCTIONS` (line 226)? Are all arguments allowed (lines 228–231)? Then
  line 232 runs the real function; `**args` turns `{"query": "…"}` into
  `search_calculus_book(query="…")`.
- **Step into `search_calculus_book()` (line 73):** line 74 loads the book's
  text from the cache and splits it into 395 chunks; line 75 loads their
  stored embedding vectors; line 76 embeds the query (**request 2**) and
  returns the 2 most similar chunks (chapter 8's semantic search).
- **Line 256:** `outputs["s1"]` = the passage that says dx "means 'an element
  of' or 'a bit of' whatever follows". **Line 257** prints its start after `->`.
- **s2** takes the same path (**request 3**). Its best matches are the "Euston
  Station" analogy, not the book's "∫ means the sum of", a retrieval miss.
- **s3:** line 238 calls `resolve("{s1}", outputs)`. Line 207 checks that s1
  has run; since the whole argument is a reference, lines 209–211 return s1's
  output itself. Then `call("summarize", …)` → **`summarize()`** (line 79):
  one LLM call (**request 4**), "Summarize the text in at most two sentences.
  Use only what the text says." `outputs["s3"]` = a correct summary of the
  dx passage.
- **s4:** the same with `{s2}` (**request 5**). It correctly summarizes the
  wrong passage.
- **s5:** `resolve(["{s3}", "{s4}"])` resolves each item of the list (lines
  204–205), giving both summaries. Then **`save_file()`** (line 88): line 89
  keeps only the file name (`Path(...).name`), so a plan can never write
  outside `chapter_11/output/` (`OUTPUT_DIR`, line 47); line 91 joins the
  list with **`as_text()`** (lines 65–70) and writes the file; line 92 returns
  `saved 733 characters to chapter_11/output/calculus_notes.txt`.
- **Line 258** returns all 5 outputs.

**8. Line 279:** `break` leaves the attempt loop, so attempts 2 and 3 never
happen. The `except` (lines 280–282) and the loop's `else` (279–281) are
skipped; a `for` loop's `else` runs only if the loop ends without `break`,
meaning all 3 attempts failed.

**9. Line 287** joins all outputs into one text: `[s1] …`, `[s2] …`, …

**10. Lines 288–293, request 6:** "Report to the user, in a few sentences,
what was done for their goal, using only these step results." The report
repeats the Euston Station sentence, because it's in the results.

**11. Line 294** prints `✓ Done.` and the report. `main()` ends.

In total: **6 LLM requests** (1 plan, 2 query embeddings, 2 summaries, 1
report). Everything in between (checking, resolving, calling, saving) is plain
Python.

**When a step fails,** as with the email goal, where the plan calls the
nonexistent `EmailTo`:
1. At step 7, `call()` line 226 finds `"EmailTo"` isn't in `FUNCTIONS`, and line
   227 raises `ValueError("unknown function 'EmailTo'; available: …")`.
2. `execute_plan()` lines 254–255 turn it into `step s3 (EmailTo) failed: …`.
3. `main()` line 280 catches it; 281 prints `✗ …`; 282 adds it to `feedback`.
4. Line 274 starts attempt 2, back at step 5. This time lines 179–180 build the
   feedback section, so the planner sees what went wrong and writes a plan
   without `EmailTo`.

## What we found
1. **Default goal:** a 5-step plan on the first attempt (two searches, two
   summaries, one file), in 3 min 19 s. One weak spot: the integration search
   found the "finding your way back" analogy, not "∫ means the sum of".
2. **Email goal:** the first plan used `EmailTo`, a function that exists only
   in the prompt's **example**; the executor stopped ("unknown function
   'EmailTo'"); with that feedback, the second plan saved the summary to a
   file instead.

Improvements worth trying: validate plans before running them (steps 1–2 ran
twice), use examples with the real functions, and make the final report say
what couldn't be done.

## About the book's other files
The book's planner lives in Nexus (`basic_nexus_planner.py`, not in this
repo). This folder also held the author's OpenAI Assistants API and Gradio
experiments (`assistants_api*.py`, `gradio_*.py`, `streamlit_*assistants*.py`,
`webcam.py`, scratch files); they need OpenAI's paid Assistants API and were
removed. They remain in the git history.

## Setup notes
Packages: `pip install -r chapter_11/requirements.txt` (`openai`,
`python-dotenv`, `numpy`, `pypdf`; the DIY GPTs modules it reuses need the
last two). `chapter_11/.env` (gitignored) holds these four lines; no real key
is needed with LM Studio:
```
OPENAI_API_KEY=lm-studio
OPENAI_BASE_URL=http://localhost:1234/v1
OPENAI_MODEL=qwen2.5-7b-instruct
EMBEDDING_MODEL=text-embedding-nomic-embed-text-v1.5
```
`./start_lmstudio.sh` loads both models.
