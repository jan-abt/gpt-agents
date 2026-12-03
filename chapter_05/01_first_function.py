import os
from openai import OpenAI
from dotenv import load_dotenv

# Load API key from .env file
load_dotenv()
api_key = os.getenv('OPENAI_API_KEY')
# Ensure the API key is available
if not api_key:
    raise ValueError("No API key found. Please check your .env file.")
client = OpenAI(api_key=api_key)


# Sends the request to the LLM set in .env: OPENAI_MODEL on the server at OPENAI_BASE_URL
# (LM Studio here; the openai package reads OPENAI_BASE_URL by itself).
def ask_llm(user_message):    
    response = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4-1106-preview"),  # the book's default if .env sets no model
        messages=[{"role": "system", "content": "You are a helpful assistant."},
                  {"role": "user", "content": user_message}],
        temperature=0.7,
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "recommend",
                    "description": "Provide a recommendation for any topic.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "topic": {
                                "type": "string",
                                "description": "The topic, a user wants a recommendation for.",
                            },
                            "rating": {
                                "type": "string",
                                "description": "The rating this recommendation was given.",
                                "enum": ["good", "bad", "terrible"]
                                },
                        },
                        "required": ["topic"],
                    },
                },
                }
            ]
        )
    return response.choices[0].message.tool_calls[0].function


def main():
    """Ask two questions and print the function call the model proposes for each."""
    # Example usage
    user = "Can you please recommend me a time travel movie?"
    response = ask_llm(user)
    print(response)

    user = "Can you please recommend me a good time travel movie?"
    response = ask_llm(user)
    print(response)


# Runs only when you start this file directly (python 01_first_function.py),
# not when another file imports it.
if __name__ == "__main__":
    main()
