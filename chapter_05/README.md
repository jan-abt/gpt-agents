# Chapter 5: Empowering agents with actions (p. 98–128)

**In one sentence:** with function calling, the LLM *chooses* which of your
functions to call and with what arguments; your code runs it and hands the
result back.

## Key ideas

- **The LLM never runs anything (5.2, p. 101).** You send a JSON Schema
  description of each function (`tools=`). The model answers with a request:
  `recommend({"topic": "time travel movie"})`. Your code looks the name up,
  runs the real function, and sends the result back as a message with the role
  **`tool`**. A second call turns it into a normal answer.
- **The LLM sees descriptions, never code.** Name, description and parameters
  are all it knows about a function, so write them carefully.
- **Parallel calls (5.2.2, p. 103):** several tool calls in *one* reply. It's
  a model skill (the right output format), not concurrency.
- **Semantic Kernel (5.3–5.5, p. 107–125):** Microsoft's wrapper for the same
  loop. A *native* function is ordinary code; a *semantic* function is a prompt
  template run by the LLM; a *plugin* groups them; the *kernel* runs the loop
  and fills templates.
- **Semantic service layer (5.5, p. 118):** an LLM with tools in front of an
  existing API, so it can be used in plain language. The book wraps a movie
  database; DIY GPTs stage 3 wraps a task list.

## Walkthrough

```bash
(cd chapter_05 && python 01_first_function.py)
```
1. **`01_first_function.py`**: one tool, two questions. The output is the *request*
   only (`Function(arguments=..., name='recommend')`). The second question
   asks for a *good* movie, so its `"rating": "good"` is right; the optional
   `rating` stays out when nothing asks for it. Mostly: asked for "a time
   travel movie" 10 times, Qwen added a rating once (see step 2).
2. **`02_first_function_validated.py`** (our addition): checking a call's arguments
   *before* it runs, like chapter 4's critic but for actions. TODO 41 a code
   check, 42 an LLM checker with its own role, 43 a loop that asks the model
   again with the checker's reason (at most 3 tries, then ask the user).
   ```bash
   (cd chapter_05 && python 02_first_function_validated.py)
   ```
   It tests the checks on 10 arguments with known answers (some made up
   wrong), then runs the loop. With Qwen as the checker:
   - Only a general rule ("a synonym counts"): it rejected "great" → `good`
     (7/8 right), so a retry loop gave up on a correct call.
   - Synonyms listed: it then accepted `good` for "recommend me a time travel
     movie", even with an example saying not to (9/10).
   - Final split, 10/10: **code** decides what it can for certain (allowed
     values, unknown arguments, a rating only if the question has a quality
     word at all); the **LLM** judges what needs understanding (does "worst"
     fit `good`? is the topic right?).
   Fed back the reason, the model fixed a wrong call on the next try.

3. **`03_parallel_functions.py`**: the full loop: request → run `recommend()` →
   `tool` message → answer. Three items in one question needs three calls in
   one reply. Change the question to one item to see it with a weaker model.
4. **`04_movie_recommender.py`** (from the repo root:
   `python chapter_05/04_movie_recommender.py`): section 5.4 without
   Semantic Kernel. TODO 10 native function (`seen_movies.txt`), TODO 11 the
   "kernel" filling `{{$input}}` and `{{SeenMoviesPlugin.LoadSeenMovies}}`,
   TODO 12 turning the book's `plugins/Recommender/Recommend_Movies` prompt
   folder into a function.
5. **DIY GPTs stage 3** (the chapter 3 custom action, done with this chapter's
   loop). Start the task API, then the app, and pick **Task Organizer**:
   ```bash
   (cd shared && uvicorn daily_tasks_api:app --port 8100)
   ```
   Read `shared/diy_gpts/actions.py` TODOs 7–9; the **Actions** panel shows each call
   and its result. Compare <http://localhost:8100/docs>, the OpenAPI spec
   ChatGPT would read.

## What we found
| Model | Single call | Parallel (3 in one reply) |
|---|---|---|
| llama-3.2-3b-instruct | works, but sent `false` as the string `"false"` and picked wrong filters | only the first: one request (time travel) in 3/3 runs, plus an unasked `"rating": "good"`; an earlier test gave a format error |
| qwen2.5-7b-instruct | 3/3, real booleans, right filters | 2/3 in the first test, 3/3 in a later one |
| qwen2.5-coder-7b (deleted) | 0/3: wrote calls as plain text | 0/3 |

With an empty result (the `"false"` bug), the model **invented tasks** that
looked plausible. Validate tool arguments; don't trust them blindly.

A model that asks for one call at a time needs a loop: call it again, with
`tools`, after each result, until it stops asking (with a limit on rounds).
`03_parallel_functions.py` makes only two calls and the second has no `tools`,
so with Llama its answer would have real data for time travel only, and
nothing shows that recipes and gifts weren't looked up.

## Setup notes
`chapter_05/.env` (gitignored) sets the model; use `qwen2.5-7b-instruct` for
tool calls. Packages: `openai`, `python-dotenv`.

The book's Semantic Kernel scripts (`SK_*.py`, `SK_console_app/`) and its TMDb
movie-service plugin (5.5) were removed: SK's 2024 API doesn't install on
Python 3.14, and the TMDb plugin had an API key written into the code.
`04_movie_recommender.py` rebuilds 5.4 in plain Python (it uses
`plugins/Recommender/Recommend_Movies/`), and DIY GPTs' Task Organizer is
5.5's semantic service layer in front of a different API.
