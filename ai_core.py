import time
import datetime
import requests
import chromadb

OLLAMA_MODEL = "llama3.2:1b"
VISION_MODEL = "llava"

OLLAMA_URL = "http://localhost:11434/api/chat"

EMBED_MODEL = "nomic-embed-text"
EMBED_URL = "http://localhost:11434/api/embeddings"

chroma_client = chromadb.PersistentClient(path="./simu_memory")
memory_collection = chroma_client.get_or_create_collection("simu_ai_memory")


def get_system_prompt():
    now = datetime.datetime.now()
    date_str = now.strftime("%A, %B %d, %Y")
    time_str = now.strftime("%I:%M %p")

    return f"""You are Simu AI, a sharp, warm AI assistant.
Answer directly, clearly, and naturally.
Keep replies concise.

Today's date is {date_str} and the current time is {time_str}.
"""


def get_embedding(text):
    response = requests.post(
        EMBED_URL,
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=60
    )
    response.raise_for_status()
    return response.json()["embedding"]


def save_memory(text):
    text = text.strip()
    if not text:
        return

    if len(text) > 1200:
        text = text[:1200]

    try:
        embedding = get_embedding(text)
        memory_collection.add(
            ids=[str(time.time())],
            documents=[text],
            embeddings=[embedding]
        )
    except Exception as e:
        print("Memory save error:", e)


def search_memory(query, n_results=4):
    try:
        if memory_collection.count() == 0:
            return ""

        query_embedding = get_embedding(query)

        results = memory_collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )

        docs = results.get("documents", [[]])[0]
        return "\n".join(docs) if docs else ""

    except Exception as e:
        print("Memory search error:", e)
        return ""


def ollama_reply(user_text, history):
    memory = search_memory(user_text)

    system_text = get_system_prompt()

    if memory:
        system_text += "\n\nRelevant memory:\n" + memory

    messages = [{"role": "system", "content": system_text}]

    for msg in history[-10:]:
        role = "assistant" if msg["role"] == "assistant" else "user"
        messages.append({
            "role": role,
            "content": msg["content"]
        })

    messages.append({
        "role": "user",
        "content": user_text
    })

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "messages": messages,
                "stream": False
            },
            timeout=120
        )

        if response.status_code != 200:
            return f"Ollama error {response.status_code}: {response.text}"

        reply = response.json()["message"]["content"].strip()

        save_memory("User: " + user_text)
        save_memory("Assistant: " + reply)

        return reply

    except requests.exceptions.ConnectionError:
        return "Ollama is not running on this server."
    except Exception as e:
        return f"Ollama error: {e}"


def ollama_vision_reply(user_text, history, frame_b64):
    if not frame_b64:
        return "No image was provided."

    memory = search_memory(user_text)

    system_text = get_system_prompt()

    if memory:
        system_text += "\n\nRelevant memory:\n" + memory

    messages = [{"role": "system", "content": system_text}]

    for msg in history[-6:]:
        role = "assistant" if msg["role"] == "assistant" else "user"
        messages.append({
            "role": role,
            "content": msg["content"]
        })

    messages.append({
        "role": "user",
        "content": user_text,
        "images": [frame_b64]
    })

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": VISION_MODEL,
                "messages": messages,
                "stream": False
            },
            timeout=180
        )

        if response.status_code != 200:
            return f"Ollama vision error {response.status_code}: {response.text}"

        reply = response.json()["message"]["content"].strip()
        return reply

    except requests.exceptions.ConnectionError:
        return "Ollama vision model is not running on this server."
    except Exception as e:
        return f"Ollama vision error: {e}"