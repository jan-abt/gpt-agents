from openai import OpenAI
from dotenv import load_dotenv
import os
import chromadb

# Load API key from .env file
load_dotenv()
api_key = os.getenv('OPENAI_API_KEY')
# Ensure the API key is available
if not api_key:
    raise ValueError("No API key found. Please check your .env file.")
# OPENAI_BASE_URL from .env points the client at LM Studio (or Gemini); without it,
# it talks to OpenAI as in the book.
client = OpenAI(api_key=api_key, base_url=os.getenv("OPENAI_BASE_URL"))


# EMBEDDING_MODEL from .env, e.g. LM Studio's text-embedding-nomic-embed-text-v1.5;
# the book uses OpenAI's text-embedding-ada-002.
def get_embedding(text, model=os.getenv("EMBEDDING_MODEL", "text-embedding-ada-002")):
    text = text.replace("\n", " ")
    return client.embeddings.create(input = [text], model=model).data[0].embedding

# Sample documents
documents = [
    "The sky is blue and beautiful.",
    "Love this blue and beautiful sky!",
    "The quick brown fox jumps over the lazy dog.",
    "A king's breakfast has sausages, ham, bacon, eggs, toast, and beans",
    "I love green eggs, ham, sausages and bacon!",
    "The brown fox is quick and the blue dog is lazy!",
    "The sky is very blue and the sky is very beautiful today",
    "The dog is lazy but the brown fox is quick!"
]

def query_chromadb(collection, query, top_n=2):
    """Returns the text of the top 2 results from the ChromaDB collection
    """    
    query_embedding = get_embedding(query)
    results = collection.query(
        query_embeddings=[query_embedding],    
        n_results=top_n
    )
    return [(id, score, text) for id, score, text in 
            zip(results['ids'][0], results['distances'][0], results['documents'][0])]
        

def main():
    """Embed the documents into Chroma, then answer search queries until 'exit'."""
    # Generate embeddings for each document
    embeddings = [get_embedding(doc) for doc in documents]
    ids = [f"id{i}" for i in range(len(documents))]

    #create chroma database client
    chroma_client = chromadb.Client()
    #create a collection
    collection = chroma_client.create_collection(name="documents")

    collection.add(
        embeddings=embeddings,
        documents=documents,    
        ids=ids
    )

    # Input Loop for Search Queries
    while True:
        query = input("Enter a search query (or 'exit' to stop): ")
        if query.lower() == 'exit':
            break
        top_n = int(input("How many top matches do you want to see? "))
        search_results = query_chromadb(collection, query, top_n)
    
        print("Top Matched Documents:")
        for id, score, text in search_results:
            print(f"ID:{id} TEXT: {text} DISTANCE: {round(score, 2)}")

        print("\n")


# Runs only when you start this file directly (python 04_document_query_chromadb.py),
# not when another file imports it.
if __name__ == "__main__":
    main()
