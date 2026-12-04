"""
DIY GPTs - stage 2: knowledge.

In ChatGPT you upload files to a GPT's "knowledge". Behind the scenes ChatGPT
splits them into chunks, finds the chunks that best match each question, and
adds only those to the prompt. A whole book doesn't fit into a small model's
context window (Calculus Made Easy is about 80,000 tokens, Llama's window is
8,192), so we do the same here, in three steps:

    split_into_chunks()  ->  search()  ->  add_knowledge()
         TODO 4               TODO 5          TODO 6

A GPT gets knowledge when a PDF, or a folder of .txt files, with the same name
sits next to its instruction file (in shared/data/):
    calculus_made_easy_v1.txt   ->  calculus_made_easy.pdf
    classic_robot_reads_v1.txt  ->  classic_robot_reads/  (25 Gutenberg books)

Chapter 8 upgrade: search() matches WORDS, so it misses passages that say the
same thing differently. semantic_search() matches MEANING with embeddings
from a local model (TODOs 17-19, at the end of this file). The sidebar in the
app switches between the two.
"""
import os
import re
from pathlib import Path

import numpy as np
from pypdf import PdfReader

CACHE_DIR = Path(__file__).parent / ".cache"     # extracted text, gitignored

# Words too common to say anything about what a question is about.
STOPWORDS = set("""
a about above after again all also am an and any are as at be because been
before being below between both but by can could did do does doing down during
each few for from further had has have having he her here hers him his how i
if in into is it its itself just me more most my no nor not now of off on once
only or other our out over own please same she should so some such tell than
that the their them then there these they this those through to too under
until up very was we were what when where which while who whom why will with
would you your yours
""".split())


def knowledge_file_for(instructions_path: Path) -> Path | None:
    """The knowledge that belongs to a GPT's instruction file: a PDF, or a folder
    of .txt files, with the same name. None if it has neither."""
    name = instructions_path.stem.removesuffix("_v1")
    pdf = instructions_path.with_name(name + ".pdf")
    folder = instructions_path.with_name(name)
    if pdf.exists():
        return pdf
    return folder if folder.is_dir() else None


def load_text(pdf_path: Path) -> str:
    """The PDF's text. Extracting it takes a few seconds, so it's done once and
    cached in .cache/<name>.txt (open that file to see what the model works with)."""
    cache = CACHE_DIR / (pdf_path.stem + ".txt")
    if not cache.exists():
        text = "\n".join(page.extract_text() or "" for page in PdfReader(pdf_path).pages)
        CACHE_DIR.mkdir(exist_ok=True)
        cache.write_text(text, encoding="utf-8")
    return cache.read_text(encoding="utf-8")


def gutenberg_body(text: str) -> str:
    """A Project Gutenberg text without its licence header and footer: only what
    lies between the "*** START OF ..." and "*** END OF ..." lines."""
    start = re.search(r"^\*\*\* ?START OF.*$", text, flags=re.M)
    end = re.search(r"^\*\*\* ?END OF.*$", text, flags=re.M)
    return text[start.end() if start else 0 : end.start() if end else len(text)]


def load_chunks(source: Path) -> list[str]:
    """The knowledge as chunks (see split_into_chunks below).

    A PDF: its text in chunks. A folder: each .txt book in chunks of its own, every
    chunk starting with the book's title and author. That way a chunk never mixes
    two books, and the model can tell which book an excerpt comes from (and say so).
    The author matters: without it, Classic Robot Reads (an Isaac Asimov persona)
    called R.U.R. "by Isaac Asimov"."""
    if source.is_file():
        return split_into_chunks(load_text(source))
    chunks = []
    for book in sorted(source.glob("*.txt")):
        text = book.read_text(encoding="utf-8-sig")
        author = re.search(r"^Author: *(.+?) *$", text, flags=re.M)
        label = f'From "{book.stem}"' + (f" by {author.group(1)}" if author else "")
        chunks += [f"{label}: {chunk}" for chunk in split_into_chunks(gutenberg_body(text))]
    return chunks


def words_of(text: str) -> list[str]:
    """Lowercase words without punctuation: "What's dx?" -> ["what", "s", "dx"]"""
    return re.findall(r"[a-z0-9]+", text.lower())


def chunks_of_named_book(chunks: list[str], question: str) -> list[str]:
    """If the question names one of the books (all of a title's important words
    appear in it), only that book's chunks; otherwise all of them.

    Without this, keyword search for "What does the robot do in A Bad Day for
    Sales?" returned R.U.R., where "robot" appears in nearly every line, instead
    of the story the question names. Which book is meant, code can decide.
    If several titles match ("robot" also matches the story "My robot"), the one
    with the most matching words wins; a tie means no filter."""
    asked = set(words_of(question))
    titles = {m.group(1) for c in chunks if (m := re.match(r'From "([^"]+)"', c))}
    matches = {}
    for title in titles:
        title_words = {w for w in words_of(title) if w not in STOPWORDS}
        if title_words and title_words <= asked:
            matches[title] = len(title_words)
    if not matches:
        return chunks
    best = max(matches.values())
    winners = [t for t, n in matches.items() if n == best]
    if len(winners) > 1:
        return chunks
    return [c for c in chunks if c.startswith(f'From "{winners[0]}"')]


# ---------------------------------------------------------------------------
# TODO 4: split the book into chunks of `size` words.
#
# Each chunk starts `size - overlap` words after the previous one, so
# neighbouring chunks share `overlap` words. That way a sentence cut at the
# end of one chunk is still whole at the start of the next.
#
#   text = "w1 w2 w3 w4 w5 w6 w7",  size=4, overlap=2
#   ->  ["w1 w2 w3 w4", "w3 w4 w5 w6", "w5 w6 w7"]
#
# Hints: text.split() gives the list of words; range() takes a step argument;
# " ".join(...) turns a list of words back into a string.
# ---------------------------------------------------------------------------
def split_into_chunks(text: str, size: int = 200, overlap: int = 50) -> list[str]:
    words = text.split()
    step = size - overlap                      # 150: each chunk starts 150 words after the previous one
    chunks = []
    for start in range(0, len(words), step):   # 0, 150, 300, 450, ...
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):         # this chunk reached the end of the book
            break
    return chunks

# ---------------------------------------------------------------------------
# TODO 5: return the `k` chunks that best match the question.
#
# A simple score that works surprisingly well: for each chunk, count how
# often the question's important words (not in STOPWORDS) appear in it.
# Then sort the chunks by score, highest first, and keep the first k.
#
# Hints: words_of() gives you the words of the question and of each chunk;
# sorted(..., key=..., reverse=True) sorts by any score you compute.
# ---------------------------------------------------------------------------
def search(chunks: list[str], question: str, k: int = 3) -> list[str]:
    # The words that say what the question is about: "what does dx mean" -> ["dx", "mean"]
    terms = [w for w in words_of(question) if w not in STOPWORDS]

    def score(chunk: str) -> int:
        chunk_words = words_of(chunk)
        return sum(chunk_words.count(term) for term in terms)

    return sorted(chunks, key=score, reverse=True)[:k]   # best first, keep k


# ---------------------------------------------------------------------------
# TODO 6: add the chunks to the GPT's instructions.
#
# Return the system prompt, followed by a short note telling the model to
# answer from the excerpts, followed by each chunk wrapped in delimiters:
#
#   <document>
#   ...chunk text...
#   </document>
#
# (The delimiters tactic from chapter 2: the tags show the model where the
# book's text starts and ends, so it doesn't mistake it for instructions.)
# ---------------------------------------------------------------------------
def add_knowledge(system_prompt: str, chunks: list[str]) -> str:
    documents = "\n\n".join(f"<document>\n{chunk}\n</document>" for chunk in chunks)
    note = ("Answer using the following excerpts from your knowledge files. "
            "If they don't cover the question, say so before answering from your own knowledge.")
    return f"{system_prompt}\n\n{note}\n\n{documents}"


# ===========================================================================
# Chapter 8 upgrade: search by meaning with embeddings
# (book: chapter 8, section 8.3 "Delving into semantic search and document
#  indexing", p. 184-192, and 8.5 "Applying RAG to building agent knowledge")
#
# An embedding model turns a text into a list of numbers (a vector; 768 for
# nomic-embed-text) so that texts with similar MEANING get similar vectors.
# Search then becomes: embed every chunk once, embed the question, and pick
# the chunks whose vectors point in the most similar direction.
#
# The model is LM Studio's text-embedding-nomic-embed-text-v1.5 (load it in
# LM Studio first), set as EMBEDDING_MODEL in diy_gpts/.env. Nomic's models
# work best with a short prefix telling them what the text is for:
# "search_document: " for the chunks, "search_query: " for the question.
# ===========================================================================
def embedding_model() -> str:
    return os.getenv("EMBEDDING_MODEL", "text-embedding-nomic-embed-text-v1.5")


# ---------------------------------------------------------------------------
# TODO 17: turn a list of texts into a matrix of embedding vectors.
#
# Call client.embeddings.create(model=embedding_model(), input=[...]) - the
# same OpenAI client as for chatting; LM Studio answers this endpoint too.
# Each item of response.data has an .embedding (a list of floats).
#   - send the texts in batches of `batch` (395 chunks in one request would
#     be a very large request)
#   - put `prefix` in front of every text
#   - return one numpy array with one row per text:  shape (len(texts), 768)
# ---------------------------------------------------------------------------
def embed(client, texts: list[str], prefix: str = "", batch: int = 32) -> np.ndarray:
    vectors = []
    for start in range(0, len(texts), batch):
        response = client.embeddings.create(
            model=embedding_model(),
            input=[prefix + text for text in texts[start:start + batch]],
        )
        vectors += [item.embedding for item in response.data]
    return np.array(vectors, dtype=np.float32)


# ---------------------------------------------------------------------------
# TODO 18: embed all chunks once, and keep the result on disk.
#
# Embedding 395 chunks takes a minute or so on a CPU; doing it for every
# question would be far too slow. So: if .cache/<book>.<model>.npy exists and
# has one row per chunk, load it (np.load); otherwise embed the chunks with
# the "search_document: " prefix and save them (np.save).
#
# The model's name is part of the file name: vectors from different models
# can't be compared, so switching models must not reuse old vectors. If you
# change split_into_chunks(), delete the file so it's rebuilt.
# ---------------------------------------------------------------------------
def load_vectors(client, pdf_path: Path, chunks: list[str]) -> np.ndarray:
    cache = CACHE_DIR / f"{pdf_path.stem}.{embedding_model()}.npy"
    if cache.exists():
        vectors = np.load(cache)
        if len(vectors) == len(chunks):
            return vectors
    vectors = embed(client, chunks, prefix="search_document: ")
    CACHE_DIR.mkdir(exist_ok=True)
    np.save(cache, vectors)
    return vectors


# ---------------------------------------------------------------------------
# TODO 19: find the k chunks whose meaning is closest to the question.
#
# Embed the question (with the "search_query: " prefix), then compute the
# COSINE SIMILARITY between it and every chunk vector:
#       cos = (a · b) / (|a| * |b|)       1 = same direction, 0 = unrelated
# With numpy you can do all 395 at once: divide every vector by its length
# (np.linalg.norm(..., axis=1, keepdims=True)), then one matrix product
# (vectors @ question) gives all the scores. np.argsort sorts them.
#
# This is the same measure as cosine_similarity() in chapter 8's
# 02_document_vector_database.py - only the vectors come from an embedding model
# instead of TF-IDF word counts.
# ---------------------------------------------------------------------------
def semantic_search(client, chunks: list[str], vectors: np.ndarray, question: str, k: int = 3) -> list[str]:
    q = embed(client, [question], prefix="search_query: ")[0]
    q = q / np.linalg.norm(q)
    normalised = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    scores = normalised @ q                      # one cosine similarity per chunk
    best = np.argsort(scores)[::-1][:k]          # indices of the k highest scores
    return [chunks[i] for i in best]


# ===========================================================================
# Chapter 8 extra: compressing the excerpts
# (book: section 8.4-8.5, the LangChain "contextual compression" retriever)
#
# A search returns whole chunks of 200 words, and usually only a sentence or
# two of each answers the question. The rest costs context space and can
# distract a small model. Compression asks the LLM, once per chunk, to keep only
# the sentences that help answer the question - and drops a chunk entirely if
# none do.
#
# Not to be confused with section 8.7's memory compression (clustering stored
# facts and summarising each cluster).
# ===========================================================================

# ---------------------------------------------------------------------------
# TODO 44: keep only the sentences of each chunk that help answer the question.
#
# For each chunk:
#   - ask the LLM (COMPRESS_ROLE as the system message, temperature 0) with
#     the question and the chunk; it replies with the helpful sentences copied
#     word for word, or NONE
#   - CHECK the reply in code: split it into sentences and keep only those that
#     really occur in the chunk (compare with whitespace normalised). An LLM
#     asked to copy may still paraphrase or invent - and an invented sentence
#     in the knowledge would be worse than no compression at all.
#   - if nothing survives, drop the chunk; otherwise keep its label (the
#     'From "Title" by Author: ' prefix of a book chunk) in front of the
#     kept sentences. Send the label to the LLM too: without it, Qwen
#     couldn't tell that an excerpt about "Robie" answers a question about
#     "the robot in A Bad Day for Sales", and dropped every chunk.
# Return the compressed chunks (possibly fewer than given, possibly none).
#
# Hints: re.split(r"(?<=[.!?])\s+", text) splits text into sentences;
# " ".join(text.split()) normalises whitespace.
# ---------------------------------------------------------------------------
COMPRESS_ROLE = (
    "You extract sentences. You get an excerpt from a document and a question. "
    "Copy every sentence from the excerpt that is related to the question, word for word, "
    "without changing them and without adding anything. Include a sentence if in doubt. "
    "Only if the excerpt is about something else entirely, reply with exactly: NONE"
)
# (A first version said "copy the sentences that help answer the question ... if no
# sentence helps, reply NONE", with the question before the excerpt. Qwen then
# answered NONE even for the excerpt that defines dx: NONE was too easy a way out,
# and the question was 200 words back. Chapter 2: small models weigh the end of the
# message most - so the question now comes last, and NONE is the exception.)


def compress(client, model: str, question: str, chunks: list[str]) -> list[str]:
    compressed = []
    for chunk in chunks:
        label, body = "", chunk
        if (m := re.match(r'(From "[^"]+"(?: by [^:]+)?: )', chunk)):   # a book chunk's label
            label, body = m.group(1), chunk[m.end():]
        reply = client.chat.completions.create(
            model=model,
            temperature=0,
            max_tokens=300,
            messages=[{"role": "system", "content": COMPRESS_ROLE},
                      {"role": "user", "content": f"Excerpt:\n{chunk}\n\nQuestion: {question}"}],
        ).choices[0].message.content or ""
        if reply.strip().upper().startswith("NONE"):
            continue
        source = " ".join(body.split())
        kept = [s for s in re.split(r"(?<=[.!?])\s+", reply.strip())
                if len(" ".join(s.split())) > 10 and " ".join(s.split()) in source]
        if kept:
            compressed.append(label + " ".join(kept))
    return compressed
