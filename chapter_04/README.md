# Chapter 4: Exploring multi-agent systems (p. 68–97)

**In one sentence:** several agents with different roles (writer, reviewer,
user proxy) working on one task do better than one prompt, and the way they
talk to each other matters.

## Key ideas

- **Roles (4.2.2, p. 79):** the same LLM with different system messages
  (Engineer, Reviewer) acts as a team. One checking the other's work catches
  what a single pass misses.
- **The user proxy:** an agent that stands in for you. It doesn't call the
  LLM; it asks you for input and **runs the code** other agents write, then
  reports the output back. This is the "code interpreter" idea from chapter 3.
- **Nested chat vs. group chat (4.3, p. 82):** a nested chat passes work along
  agent by agent (it can lose information, like the telephone game); a group
  chat shares one conversation, with a manager LLM choosing who speaks next.
- **Cache (4.2.3, p. 81):** stored replies make reruns instant and identical.
- **Agent-written code is fragile:** libraries change after the model's
  training, so the book prefers giving agents tested tools (chapter 5).

## Walkthrough

Every script's task is a snake game. **These agents run model-written code on
your machine:** read it before pressing Enter.
```bash
(cd chapter_04 && python 01_autogen_start.py)
```
1. **`01_autogen_start.py`**: user proxy + assistant. At the prompt, **Enter**
   runs the code in the last message, **text** sends feedback, **`exit`**
   stops. If the model's reply has no ` ```python ` block, Enter sends an empty
   message (we saw Llama answer "your input was incomplete").
2. **`02_autogen_coding_critic.py`**: after the Engineer answers, you're asked
   first. Text goes to the Engineer as feedback; **Enter starts the nested chat
   with the Reviewer** (it doesn't run the code here), and the Reviewer's list of
   issues is sent to the Engineer, which revises. The user proxy tries its reply
   options in order: ask you → nested chat → run code, using the first that
   replies.
3. **`03_autogen_coding_critic_cache.py`**: the same, cached in `.cache/42`; run
   it twice. Change `cache_seed` for a fresh answer. AG2 keys each LLM call on
   the **exact** request (all messages, model, settings): an identical request
   gets the stored answer, anything different goes to the LLM. Good for
   re-running, debugging and demos; rarely a hit in ongoing conversations,
   and it freezes answers, wrong ones included. The notes above
   `Cache.disk(...)` in the script explain it in full.
4. **`04_autogen_coding_group.py`**: a group chat; watch the order in which the
   manager picks speakers. (Set to `human_input_mode="ALWAYS"` here; the book
   uses `"NEVER"`, which runs code unasked for up to 20 rounds.)
5. **`05_data_scout.py`** (our addition: chapter 3's exercise 2, p. 65): the book's
   Data Scout GPT, which needs ChatGPT's code interpreter, rebuilt with this
   chapter's loop. An assistant with the book's Data Scout instructions
   (`shared/data/data_scout_v1.txt`, a Nate Silver persona) analyses
   `shared/data/netflix_titles.csv` (8,807 titles) one step at a time, writing
   pandas code that you run with Enter. TODO 38 adapts the instructions (an
   absolute data path, because the code runs inside `working/`; charts saved
   as PNG files), 39 builds the two agents, 40 asks the question.
   ```bash
   (cd chapter_04 && python 05_data_scout.py)
   ```
   Try follow-ups at the prompt: "Is the share of TV shows growing over the
   years? Test it." Charts land in `chapter_04/working/` (the question asks
   for `titles_added_per_year.png`). Unlike the other scripts, this one keeps
   each code block it runs there as `step_01.py`, `step_02.py`, … while the
   chat is running (AG2's `LocalCommandLineCodeExecutor`) and deletes them
   when the script ends; charts stay. Each block runs as a separate program,
   so nothing carries over between steps (ChatGPT's code interpreter keeps
   variables; this doesn't). Asked to reload the data in every block, Qwen
   still used `df` without loading it, so the script adds `pd`, `plt` and
   `df = pd.read_csv(...)` to the top of each step itself: what must happen
   every time is more reliable done by code. All code blocks of one reply
   run together as one step (AG2 would run them as separate programs, so a
   second block couldn't use the first one's variables). It also runs only blocks marked
   ` ```python `: AG2 normally runs every ` ``` ` block, so when Data Scout
   quoted earlier output in plain blocks, those failed ("unknown language")
   and the real code in the same reply never ran. After a failed step, up to
   3 of Data Scout's fixes run without asking (`AUTO-RETRY 1 of 3`); then
   you're asked again, to give a hint (e.g. which pandas call to use) or stop.
6. **`06_describe_image.py`**: in the book, an AutoGen Studio "skill" (4.1): a
   plain function agents can call as a tool. It sends `animals.png` to a
   vision model; the new idea is a user message whose `content` is a **list
   of parts**, text plus the image as base64 in a `data:` URL. Our local
   models can't see images, so it runs on **Gemini's free tier** (about 20
   requests a day; the script says so, and which model it uses, when it
   starts). Needs `chapter_04/.env` with the Gemini block from
   `chapter_02/.env.example`. The image goes to Google's servers.
   ```bash
   (cd chapter_04 && python 06_describe_image.py)
   ```
   Gemini's answer for `animals.png` matched the picture: three cats, a dog,
   four rats or mice, a living room (it skipped the basket of nuts).

## How the agents are wired (scripts 2 and 3)

`initiate_chat(recipient=engineer, ...)` pairs the user proxy with the
Engineer; every reply goes back to whoever sent the message.
`user_proxy.register_nested_chats([...], trigger=engineer)` gives the **user
proxy** a side conversation with the critic:
```
Engineer  ◀── main chat ──▶  user proxy  ◀── nested chat ──▶  critic ("Reviewer")
```
The Engineer never talks to the critic; it receives the user proxy's reply,
which is the critic's last message (`"summary_method": "last_msg"`).

**When the nested chat runs.** An agent tries its reply options in a fixed
order and uses the first that produces a reply. For the user proxy:
1. ask the human (`human_input_mode="ALWAYS"`): typed text is the reply;
   **Enter gives no reply**, so the next option gets its turn
2. the nested chat (inserted at `position=2` by default), only if `trigger`
   matches the sender
3. … run code (not reached once the nested chat has replied)

**Your options when wiring nested chats:**

| Setting | Effect |
|---|---|
| `trigger=engineer` | messages from that agent (the book's choice) |
| `trigger="Engineer"` / `AssistantAgent` / `[a, b]` | by name / any agent of that class / any in the list |
| `trigger=lambda sender: ...` | your own condition, e.g. only when the message contains code (see below) |
| `position=0` | the nested chat runs **before** asking the human: an automatic review |
| more dicts in the list | chats run one after another; each gets the previous summaries as context, the last one's result is the reply |
| another `register_nested_chats` call | a different side conversation for a different trigger |

A trigger function receives only the sender; it can read the sender's last
message:
```python
has_code = lambda sender: "```" in (sender.last_message(user_proxy) or {}).get("content", "")
user_proxy.register_nested_chats([{"recipient": critic, ...}], trigger=has_code)
```
A second reviewer, run after the first:
```python
user_proxy.register_nested_chats(
    [
        {"recipient": critic,   "message": review_code, "summary_method": "last_msg", "max_turns": 1},
        {"recipient": security, "message": review_code, "summary_method": "last_msg", "max_turns": 1},
    ],
    trigger=engineer,
)
```
The same notes are in `02_autogen_coding_critic.py`, above `register_nested_chats`.

## What works where

| Section | Status here |
|---|---|
| 4.2–4.3 AutoGen | ✅ with **AG2 0.14** (below) |
| 4.1 AutoGen Studio | ❌ doesn't install on Python 3.14; today's version no longer matches the book's UI |
| `06_describe_image.py` | ✅ on Gemini's free tier (step 6); our local models can't see images |

## Setup notes
- `pip install pyautogen` now installs Microsoft's rewritten AutoGen with a
  different API. Use the fork that kept the book's API:
  `pip install "ag2[openai]<1"`. Each script has one changed line:
  `LLMConfig.from_json(path="OAI_CONFIG_LIST").config_list`.
- `OAI_CONFIG_LIST` (gitignored) in this folder picks the model: copy
  `OAI_CONFIG_LIST.lmstudio.sample` and set `"model"` to `qwen2.5-7b-instruct`.
  For Gemini, use its `base_url` and your key; agent runs use many requests.
- The snake game needs `pygame-ce` (`pygame` has no build for Python 3.14):
  `pip install pygame-ce`.
- `05_data_scout.py`'s charts need `pip install matplotlib seaborn` (about 20 MB).
- Run from this folder (IntelliJ: working directory `chapter_04`), because
  `OAI_CONFIG_LIST` is looked up there. Generated code runs inside `working/`:
  AG2 saves each block as a temporary `tmp_code_….py`, runs it, and deletes it
  again, so only files the code itself creates (such as charts) stay there.
  The code itself remains visible in the terminal conversation. (`05_data_scout.py`
  keeps the files until it ends; see step 5.)
