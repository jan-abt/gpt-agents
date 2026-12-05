# Shared: files several chapters use

The book introduces these in chapter 3, but later chapters use them too, so
they live here instead of inside one chapter.

| File | What it is | Used by |
|---|---|---|
| `diy_gpts/` | the DIY GPTs app (`01_app.py`) and its modules `knowledge.py`, `actions.py`, `memory.py` | built in chapters 3 (chat), 5 (actions) and 8 (knowledge, memory, compression); compared with Nexus in chapter 7; the planner (chapter 11) imports `actions` and `knowledge` |
| `daily_tasks_api.py` | the book's task-list web API (FastAPI, section 3.3) | DIY GPTs stage 3, Task Organizer (chapter 5); <br>the planner (chapter 11) |
| `data/*_v1.txt` | the book's GPT instructions (system messages) | the DIY GPTs app lists every one (chapter 3);<br> `data_scout_v1.txt` also chapter 4 |
| `data/calculus_made_easy.pdf` | the knowledge file for the Calculus Made Easy GPT | DIY GPTs stage 2 (chapters 3, 8);<br> the planner (chapter 11) |
| `data/netflix_titles.csv` | 8,807 Netflix titles | Data Scout (chapter 4) |
| `data/classic_robot_reads/` | 24 classic robot stories from Project Gutenberg | the knowledge of the Classic Robot Reads GPT (DIY GPTs, chapter 3) |

Start the task API (from the repo root) before using the Task Organizer or the
planner:
```bash
(cd shared && uvicorn daily_tasks_api:app --port 8100)
```
Its interactive docs are at <http://localhost:8100/docs>.

Packages for the task API: `pip install -r shared/requirements.txt`; the app has its
own `diy_gpts/requirements.txt`.
