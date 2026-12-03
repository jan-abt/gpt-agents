import os
from openai import OpenAI
from dotenv import load_dotenv


load_dotenv()  # loading and setting the api key can be done in one step


# Sends the messages to the LLM set in .env (OPENAI_MODEL at OPENAI_BASE_URL).
def prompt_llm(messages, 
               model=os.getenv("OPENAI_MODEL", "gpt-4-1106-preview"), 
               base_url=None, 
               api_key=""):
    if base_url:
        #Azure or local LLM deployment
        client = OpenAI(base_url=base_url, api_key=api_key)
    else:
        #OpenAI deployment, api key set in environment variable
        client = OpenAI()
        
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.7,                
        )       
    
    return response.choices[0].message.content