"""
Data Scout: chapter 3's data-analysis GPT, rebuilt with chapter 4's AutoGen.

Book: chapter 3, exercise 2 "Data Analysis Assistant" (p. 65) and section 3.2
"Building a GPT that can do data science" (p. 44). In ChatGPT, Data Scout uses
the code interpreter. Here that is AutoGen's loop from 01_autogen_start.py:

    Data Scout (an assistant with an LLM) writes pandas code
      -> the user proxy runs it, after you press Enter    (in chapter_04/working/,
         as step_01.py, step_02.py, ... you can open; deleted when the script ends)
      -> the output goes back to Data Scout, which explains it or fixes the code

It uses the book's own Data Scout instructions (shared/data/data_scout_v1.txt) and
the book's data (shared/data/netflix_titles.csv, 8,807 Netflix titles).

THIS RUNS CODE THE LLM WRITES, ON YOUR MACHINE: read it before pressing Enter.
At the prompt: Enter runs the code, text is sent as feedback, `exit` stops.

Run it from the repo root (uses chapter_04/OAI_CONFIG_LIST):
    (cd chapter_04 && python 05_data_scout.py)
Charts need matplotlib (pip install matplotlib seaborn, about 20 MB); without it,
ask for tables only.
"""
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

from autogen import AssistantAgent, LLMConfig, UserProxyAgent
from autogen.code_utils import CODE_BLOCK_PATTERN, content_str
from autogen.coding import CodeBlock, LocalCommandLineCodeExecutor, MarkdownCodeExtractor

HERE = Path(__file__).resolve().parent
WORK_DIR = HERE / "working"
DATA = (HERE.parent / "shared" / "data" / "netflix_titles.csv").resolve()
INSTRUCTIONS = HERE.parent / "shared" / "data" / "data_scout_v1.txt"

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
#   - every block runs as a new, separate Python program (ChatGPT's code
#     interpreter keeps variables between steps; this doesn't). The executor
#     below starts every block with `df = pd.read_csv(...)`; tell the model
#     that df always exists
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
        "- Write Python code in ```python blocks. The user runs each block and sends you its output. "
        "Only ```python blocks are run, so don't repeat earlier output in ``` blocks.\n"
        "- Work one step at a time: a short piece of code, then wait for its output before the next step.\n"
        "- Each of your replies runs as a new, separate Python program (all its ```python blocks together). "
        "It automatically starts with `import pandas as pd`, `import matplotlib.pyplot as plt` and "
        "`df = pd.read_csv(...)`, so `pd`, `plt` and `df` (the full data) always exist. Nothing else "
        "carries over from earlier replies: repeat other imports and variables you need.\n"
        "- Print the results you need (print(...)); only printed output comes back to you.\n"
        "- For charts, save them as PNG files with plt.savefig('name.png') and never call plt.show().\n"
        "- After the output arrives, explain what it means in plain words.\n"
        "- When the user's question is fully answered, end your message with TERMINATE."
    )


# ---------------------------------------------------------------------------
# TODO 39: the two agents - the same pattern as 01_autogen_start.py.
#
#   data_scout: an AssistantAgent with the LLM and the system message above
#   user_proxy: a UserProxyAgent that asks you before every step
#               (human_input_mode="ALWAYS") and runs code in "working" without
#               Docker; the chat ends when a message ends with "TERMINATE"
#               (here a RetryingUserProxy: after a failed step, up to 3 fixes
#               run without asking - see the class)
#
# Unlike 01_autogen_start.py, the code runs through a LocalCommandLineCodeExecutor:
# AG2's default runner deletes each tmp_code_....py right after running it,
# this one keeps the files, so you can open them in working/ while the chat
# waits for you. (They're removed when the script ends: see the bottom.)
# ---------------------------------------------------------------------------
data_scout = AssistantAgent(
    name="DataScout",
    llm_config={"config_list": config_list},
    system_message=data_scout_system_message(),
)


# Put at the top of every block, so `df` always exists: each block runs as a new
# program, and asking the model to reload the data every time wasn't enough
# (Qwen still wrote blocks that used df without loading it).
IMPORTS = "import pandas as pd\nimport matplotlib.pyplot as plt\n"
LOAD_DATA = f"df = pd.read_csv({str(DATA)!r})\n"


class PythonBlocksOnly(MarkdownCodeExtractor):
    """Takes only blocks marked ```python from a reply.

    AG2's extractor takes every ``` block and guesses the language of unmarked
    ones. When Data Scout quoted the previous output in plain ``` blocks, the
    user proxy tried to run them too: one failed as "unknown language", which
    stopped the whole step, including the real code.
    """

    def extract_code_blocks(self, message) -> list[CodeBlock]:
        found = re.findall(CODE_BLOCK_PATTERN, content_str(message), flags=re.DOTALL)
        return [CodeBlock(code=code, language="python") for lang, code in found
                if (lang or "").lower() in ("python", "python3", "py")]


class StepFileExecutor(LocalCommandLineCodeExecutor):
    """Saves the blocks as step_01.py, step_02.py, ... in the order they run.

    The executor takes the first line as the file name if it's a comment
    ("# filename: x.py", but also any "# ..."), so a block starting with
    "# Count the number of movies" was saved under that name. Putting our own
    "# filename:" line first gives every step a numbered name instead.

    All blocks of one reply become one step (one file, one program): AG2 runs
    each block as its own program, so a second block that used the first
    one's variables failed. Identical blocks are kept once (Qwen sometimes
    sends the same block twice). Every step starts with IMPORTS, and with
    LOAD_DATA unless its code reads the CSV itself.
    """

    step = 0
    failures_in_a_row = 0  # read by RetryingUserProxy below

    @property
    def code_extractor(self):
        return PythonBlocksOnly()

    def execute_code_blocks(self, code_blocks: list[CodeBlock]):
        StepFileExecutor.step += 1
        name = f"step_{StepFileExecutor.step:02d}.py"
        unique = dict.fromkeys(block.code.strip() for block in code_blocks)  # keeps the order
        code = "\n\n".join(unique)
        # The data loading is skipped when the code loads it itself (as the first step usually does).
        added = IMPORTS + (LOAD_DATA if "read_csv" not in code else "") + "# --- Data Scout's code ---\n"
        step = CodeBlock(code=f"# filename: {name}\n{added}{code}", language="python")
        result = super().execute_code_blocks([step])
        self.failures_in_a_row = self.failures_in_a_row + 1 if result.exit_code != 0 else 0
        return result


executor = StepFileExecutor(
    work_dir=WORK_DIR,
    timeout=600,  # seconds per code block (this executor's default is 60)
    # It runs "python" from PATH; putting this script's interpreter folder (the
    # .venv's bin) first makes that the venv's Python, also in IntelliJ.
    virtual_env_context=SimpleNamespace(bin_path=os.path.dirname(sys.executable)),
)

MAX_AUTO_RETRIES = 3


class RetryingUserProxy(UserProxyAgent):
    """Asks you before every step, except right after a failed step.

    When a step fails, the error goes back to Data Scout, which usually sends
    a fix. Up to MAX_AUTO_RETRIES fixes in a row run without asking (as if you
    pressed Enter); after that, you're asked again, to give a hint or stop.
    A typed hint starts a new count of 3.
    get_human_input() is the method AG2 calls for the "Replying as user..."
    prompt; overriding it is AG2's documented way to change how input is got.
    """

    def get_human_input(self, prompt: str, **kwargs) -> str:
        failures = executor.failures_in_a_row
        last = (self.last_message(data_scout) or {}).get("content") or ""
        has_code = bool(executor.code_extractor.extract_code_blocks(last))
        if has_code and 0 < failures <= MAX_AUTO_RETRIES:
            print(f"\n>>>>>>>> AUTO-RETRY {failures} of {MAX_AUTO_RETRIES}: the last step failed, "
                  "running Data Scout's fix without asking.")
            return ""  # the same as pressing Enter
        reply = super().get_human_input(prompt, **kwargs)
        if reply.strip():  # you typed a hint: Data Scout gets 3 new tries with it
            executor.failures_in_a_row = 0
        return reply


user_proxy = RetryingUserProxy(
    "user",
    code_execution_config={"executor": executor},
    human_input_mode="ALWAYS",
    is_termination_msg=lambda x: (x.get("content") or "").rstrip().endswith("TERMINATE"),
)


def remove_code_files() -> None:
    """Delete the generated step_*.py files; charts and other outputs stay."""
    for f in WORK_DIR.glob("step_*.py"):
        f.unlink()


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
    "titles, and how did the number of titles added per year (from the date_added column) change? "
    "Show that last one as a bar chart saved as titles_added_per_year.png."
)

def main():
    """Start the chat with Data Scout; delete the step files afterwards."""
    try:
        user_proxy.initiate_chat(data_scout, message=QUESTION)
    finally:  # also after `exit` or Ctrl+C
        remove_code_files()


# Runs only when you start this file directly (python 05_data_scout.py),
# not when another file imports it.
if __name__ == "__main__":
    main()
