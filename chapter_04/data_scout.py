"""
Data Scout: chapter 3's data-analysis GPT, rebuilt with chapter 4's AutoGen.

Book: chapter 3, exercise 2 "Data Analysis Assistant" (p. 65) and section 3.2
"Building a GPT that can do data science" (p. 44). In ChatGPT, Data Scout uses
the code interpreter. Here that is AutoGen's loop from autogen_start.py:

    Data Scout (an assistant with an LLM) writes pandas code
      -> the user proxy runs it, after you press Enter    (in chapter_04/working/)
      -> the output goes back to Data Scout, which explains it or fixes the code

It uses the book's own Data Scout instructions (chapter_03/data_scout_v1.txt) and
the book's data (chapter_03/netflix_titles.csv, 8,809 Netflix titles).

THIS RUNS CODE THE LLM WRITES, ON YOUR MACHINE: read it before pressing Enter.
At the prompt: Enter runs the code, text is sent as feedback, `exit` stops.

Run it from the repo root (uses chapter_04/OAI_CONFIG_LIST):
    (cd chapter_04 && python data_scout.py)
Charts need matplotlib (pip install matplotlib seaborn, about 20 MB); without it,
ask for tables only.
"""
import os
from pathlib import Path

from autogen import AssistantAgent, LLMConfig, UserProxyAgent

HERE = Path(__file__).resolve().parent
DATA = (HERE.parent / "chapter_03" / "netflix_titles.csv").resolve()
INSTRUCTIONS = HERE.parent / "chapter_03" / "data_scout_v1.txt"

# Charts are saved as image files, never shown in a window: "Agg" is matplotlib's
# no-window mode. The generated code runs as a child process, which inherits this.
os.environ["MPLBACKEND"] = "Agg"

config_list = LLMConfig.from_json(path="OAI_CONFIG_LIST").config_list


# ---------------------------------------------------------------------------
# TODO 38: Data Scout's system message.
#
# Start from the book's instructions (data_scout_v1.txt): the Nate Silver
# persona and the analysis steps. They were written for ChatGPT, where the
# user uploads a file and a code interpreter runs the code, so add what's
# different here:
#   - the data is already at DATA (an absolute path: the code runs inside
#     chapter_04/working/, where a relative path wouldn't be found) - don't
#     ask for an upload
#   - write code in ```python blocks; the user runs them and sends back the
#     output
#   - one step at a time: a small piece of code, then wait for its output
#   - charts: save them as PNG files with plt.savefig(...), never plt.show()
#   - end with TERMINATE when the user's question is answered
# ---------------------------------------------------------------------------
def data_scout_system_message() -> str:
    book_instructions = INSTRUCTIONS.read_text(encoding="utf-8")
    return (
        f"{book_instructions}\n\n"
        "HOW TO WORK HERE (this replaces any instruction about uploading files):\n"
        f"- The data is already available at this absolute path: {DATA}\n"
        "  Read it with pandas from that path. Don't ask the user to upload anything.\n"
        "- Write Python code in ```python blocks. The user runs each block and sends you its output.\n"
        "- Work one step at a time: a short piece of code, then wait for its output before the next step.\n"
        "- Print the results you need (print(...)); only printed output comes back to you.\n"
        "- For charts, save them as PNG files with plt.savefig('name.png') and never call plt.show().\n"
        "- After the output arrives, explain what it means in plain words.\n"
        "- When the user's question is fully answered, end your message with TERMINATE."
    )


# ---------------------------------------------------------------------------
# TODO 39: the two agents - the same pattern as autogen_start.py.
#
#   data_scout: an AssistantAgent with the LLM and the system message above
#   user_proxy: a UserProxyAgent that asks you before every step
#               (human_input_mode="ALWAYS") and runs code in "working" without
#               Docker; the chat ends when a message ends with "TERMINATE"
# ---------------------------------------------------------------------------
data_scout = AssistantAgent(
    name="DataScout",
    llm_config={"config_list": config_list},
    system_message=data_scout_system_message(),
)

user_proxy = UserProxyAgent(
    "user",
    code_execution_config={"work_dir": "working", "use_docker": False},
    human_input_mode="ALWAYS",
    is_termination_msg=lambda x: (x.get("content") or "").rstrip().endswith("TERMINATE"),
)


# ---------------------------------------------------------------------------
# TODO 40: the question, and starting the chat.
#
# Ask something the data can answer with a few lines of pandas, so you can
# follow each step. Later turns can go further (type them at the prompt):
#   "Is the share of TV shows growing over the years? Test it."
#   "Which genres (listed_in) are most common in the US vs. India?"
# ---------------------------------------------------------------------------
QUESTION = (
    "Please analyse the Netflix titles data. First load it and show the first rows and the "
    "columns. Then: how many movies vs. TV shows are there, which 5 countries have the most "
    "titles, and how did the number of titles added per year (from the date_added column) change?"
)

if __name__ == "__main__":
    user_proxy.initiate_chat(data_scout, message=QUESTION)
