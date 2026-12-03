import os
from openai import OpenAI
from dotenv import load_dotenv
import json

# Load API key from .env file
load_dotenv()
api_key = os.getenv('OPENAI_API_KEY')
# Ensure the API key is available
if not api_key:
    raise ValueError("No API key found. Please check your .env file.")
client = OpenAI(api_key=api_key)


# Sends the request to the LLM set in .env: OPENAI_MODEL on the server at OPENAI_BASE_URL
# (LM Studio here; the openai package reads OPENAI_BASE_URL by itself).
def ask_llm(messages):
    response = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4-1106-preview"),
        messages=messages,
        temperature=1,
        )     
    
    response_model = response.model_dump()
    print(json.dumps(response_model, indent=4))  
    
    return response.choices[0].message.content


def main():
    """Send an earlier exchange plus a new question, and print the answer."""
    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant."  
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


# Runs only when you start this file directly (python 02_message_history.py),
# not when another file imports it.
if __name__ == "__main__":
    main()
