from autogen import AssistantAgent, UserProxyAgent, LLMConfig
from autogen.cache import Cache

# Load the configuration list from the config file.
# (AG2 0.14 replaced config_list_from_json() with LLMConfig.from_json().)
config_list = LLMConfig.from_json(path="OAI_CONFIG_LIST").config_list

# Create the agent that represents the user in the conversation.
user_proxy = UserProxyAgent(
    "user",
    code_execution_config={
        "work_dir": "working",
        "use_docker": False,
        "last_n_messages": 1,
    },
    human_input_mode="ALWAYS",
    is_termination_msg=lambda x: x.get("content", "").rstrip().endswith("TERMINATE"),
)

engineer = AssistantAgent(
    name="Engineer",
    llm_config={"config_list": config_list},
    system_message="""
    You are a profession Python engineer, known for your expertise in software development.
    You use your skills to create software applications, tools, and games that are both functional and efficient.
    Your preference is to write clean, well-structured code that is easy to read and maintain.    
    """,
)

critic = AssistantAgent(
    name="Reviewer",
    llm_config={"config_list": config_list},
    system_message="""
    You are a code reviewer, known for your thoroughness and commitment to standards.
    Your task is to scrutinize code content for any harmful or substandard elements.
    You ensure that the code is secure, efficient, and adheres to best practices.
    You will identify any issues or areas for improvement in the code and output them as a list.
    """,
)


def review_code(recipient, messages, sender, config):
    return f"""
            Review and critque the following code.
            
            {recipient.chat_messages_for_summary(sender)[-1]['content']}
            """


# Nested chat: a side conversation the USER PROXY holds with the critic before it
# answers the Engineer. The Engineer never talks to the critic; it only receives the
# user proxy's reply, which is the critic's last message ("summary_method": "last_msg").
#
# When it runs: an agent tries its reply options in order and uses the first one
# that produces a reply. For the user proxy:
#   1. ask the human (human_input_mode="ALWAYS"): typed text is the reply;
#      pressing Enter gives no reply, so the next option gets its turn
#   2. this nested chat (register_nested_chats inserts it at position=2 by default),
#      only if `trigger` matches the sender
#   3. ... run code ... (never reached here once the nested chat has replied)
#
# Options:
#   trigger=   engineer (an agent), "Engineer" (a name), AssistantAgent (a class),
#              [a, b] (a list), or a function of the sender, for example only
#              when the message contains code:
#                lambda sender: "```" in (sender.last_message(user_proxy) or {}).get("content", "")
#   position=0 runs the nested chat before asking the human (automatic review)
#   more dicts in the list run one after another; the last one's result is the reply
#   call register_nested_chats again with another trigger for other senders
user_proxy.register_nested_chats(
    [
        {
            "recipient": critic,
            "message": review_code,
            "summary_method": "last_msg",
            "max_turns": 3,
        }
    ],
    trigger=engineer,  # condition=my_condition,
)

def main():
    """Start the critic chat, with every LLM answer cached in .cache/42/."""
    task = """Write a snake game using Pygame."""

    # Cache: a store of earlier LLM answers, so an identical request isn't sent again.
    #
    # Cache.disk(cache_seed=42) is a small database in .cache/42/, relative to the folder
    # you run the script from (chapter_04/.cache/42/, gitignored). The number is only a
    # label: another number is a separate, empty cache. Without a cache, AG2 caches nothing.
    #
    # For every LLM call inside the `with` block (the Engineer's, and the Reviewer's in the
    # nested chat too), AG2 builds a key from the EXACT request - all messages, model,
    # temperature and other settings:
    #   key found     -> the stored answer is returned: no LLM call, instant
    #   key not found -> LM Studio is called, and the answer is stored under that key
    # So a second run with the same inputs replays the same conversation, instantly. Type
    # different feedback and that request (and every later one) is new. For a fresh run,
    # change 42 or delete chapter_04/.cache/.
    #
    # Useful for: re-running the same task while developing, debugging or demonstrating;
    # resuming a long run; fixed steps whose prompt is fully determined by the input.
    # Rarely helps: ongoing conversations (each request carries the growing history, so
    # one different word earlier makes everything after it new) and different tasks.
    # Cautions: it freezes answers, wrong ones included, and makes techniques that rely on
    # variation (self-consistency voting, chapter 10) pointless; answers can go stale.
    # Related but different: many LLM servers reuse the shared BEGINNING of a prompt (the
    # system message and history) even when the end differs ("prefix" or prompt caching),
    # which suits everyday agent traffic better than this exact-match cache.
    with Cache.disk(cache_seed=42) as cache:
        res = user_proxy.initiate_chat(
            recipient=engineer,
            message=task,
            max_turns=2,
            summary_method="last_msg",
            cache=cache,
        )


# Runs only when you start this file directly (python 03_autogen_coding_critic_cache.py),
# not when another file imports it.
if __name__ == "__main__":
    main()
