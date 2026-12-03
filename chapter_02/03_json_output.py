import os
from openai import OpenAI
from dotenv import load_dotenv


load_dotenv()  # loading and setting the api key can be done in one step
client = OpenAI()


# Sends the request to the LLM set in .env: OPENAI_MODEL on the server at OPENAI_BASE_URL
# (LM Studio here; the openai package reads OPENAI_BASE_URL by itself).
def ask_llm(messages):
    response = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4-1106-preview"),
        messages=messages,
        temperature=0.7,   
        # The book uses {"type": "json_object"}, which LM Studio rejects.
        # "json_schema" is accepted by OpenAI, LM Studio and Gemini. The schema
        # must name its fields: with a bare {"type": "object"}, Gemini returns {}.
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "paris_fact",
                "schema": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "interesting_fact": {"type": "string"},
                    },
                    "required": ["city", "interesting_fact"],
                },
            },
        },
        )
    
    return response.choices[0].message.content


def main():
    """Ask for a fact as JSON and print it."""
    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant and always output JSON."  
            },
        {
            "role": "user",
            "content": "What is the captial of France?"
            },
        {
            "role": "assistant",
            "content": "The capital of France is Paris."
            },
        {
            "role": "user",
            "content": "What is an interesting fact of Paris."
            }
        ]
    response = ask_llm(messages)
    print(response)


# Runs only when you start this file directly (python 03_json_output.py),
# not when another file imports it.
if __name__ == "__main__":
    main()
