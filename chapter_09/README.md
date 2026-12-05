# Chapter 9: Mastering agent prompts with prompt flow (p. 212–243)

**In one sentence:** compare prompts systematically: run every variant over
the same batch of inputs, score the answers with a rubric, and let the numbers
decide.

## Key ideas

- **Systematic prompt engineering (9.1, p. 213):** write → evaluate → change →
  evaluate again, on many inputs, not one gut-feeling example.
- **Profiles vs. personas (9.2, p. 216):** the persona is the personality
  part; the profile is the whole agent prompt.
- **Prompt Flow (9.3, p. 217):** Microsoft's tool for prompt pipelines: LLM
  nodes fill **Jinja2 templates** (`{{subject}}`, `{{genre}}`), Python nodes
  process the output, and flows can be served as an API.
- **Rubrics and grounding (9.4–9.5, p. 224–229):** a rubric is a marking
  scheme (criteria + points); grounding checks the answer against what was
  asked, or against facts.
- **LLM as judge (9.6, p. 230):** an LLM scores another LLM's answers with the
  rubric.
- **Comparing profiles (9.7, p. 232):** batch runs over test requests, parse
  the scores, compare averages.

## Walkthrough

1. Look at the book's prompts, copied from its Prompt Flow example into
   `prompts/`: `variant_0.jinja2` and `variant_1.jinja2` (the two profiles),
   `judge_rubric.jinja2` (the rubric), `test_requests.jsonl` (10 test
   requests). The rest of the book's `prompt_flow/` folder (flow definitions,
   its Python nodes, earlier versions of the flow) only runs inside Prompt
   Flow and was removed; the script does the same in plain Python.
2. Run our plain-Python version, which uses those files:
   ```bash
   python chapter_09/01_evaluate_profiles.py   # 4 requests, ~14 min on a CPU
   ```
   TODO 24 renders a Prompt Flow chat template into messages, TODO 25 asks a
   variant, TODO 26 is the judge (JSON with scores 1–5), TODO 27 runs the batch
   and prints the comparison. `--all` runs all 10 requests.
3. **A second judge** (TODO 45, `--persona`): the book's other judge prompt,
   `judge_persona.jinja2`, is a target-audience persona ("a 20 something woman
   interested in action and superhero movies…") rating each item 1–10 by how
   much she'd like it. It never sees the request. Both judges score the same
   answers, so you see how much a score depends on who judges.
   ```bash
   python chapter_09/01_evaluate_profiles.py --persona
   ```

## What we found
```
variant      subject   format    genre   custom  overall  items
variant_0       4.92     3.50     4.75     4.42     4.40     12
variant_1       4.67     3.75     4.75     4.50     4.42     12
```
- **A tie:** 12 items per variant is far too few to separate them.
- The judge caught **format** problems (a TV series offered as a podcast).
- The judge missed **invented titles** ("The Goblin Queen Chronicles: The
  Podcast") and arguably an R-rated book. It checks answers against the
  request, not against reality.
- The same model was player and referee.
- **Two judges, one answer** (`--persona`, one request): the rubric judge's
  best book (The Golem's Daughter, 4.8/5) was the persona's worst (7/10), and
  its worst (The Time Traveler's Wife, 2.0) got 8/10. The persona rated
  9, 8, 7 by **position** in both variants (a known LLM-judge bias), and the
  rubric judge gave books requested as books a format score of 1–2. Test a
  judge on cases with known answers before trusting its numbers.
- The book's rubric asks for scores 1–5 but shows an example with 8 and 10, and
  its parser breaks on small format changes; we ask for JSON with a schema.

## Setup notes
Installing `promptflow` in the shared `.venv` would downgrade about a dozen
packages other chapters use (`fastapi`, `pandas`, `protobuf`, …); a separate
environment would be about 71 MB. Our script needs nothing extra.
`chapter_09/.env` (gitignored) sets the model.
