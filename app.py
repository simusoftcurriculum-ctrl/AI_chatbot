from flask import Flask, request, jsonify
from main import ollama_reply, ollama_vision_reply

app = Flask(__name__)

chat_history = []


@app.route("/")
def home():
    return "Simu AI Flask server is running!"


@app.route("/chat", methods=["POST"])
def chat():
    global chat_history

    data = request.get_json()

    if not data or "message" not in data:
        return jsonify({"error": "Please send a message"}), 400

    user_message = data["message"]

    chat_history.append({
        "role": "user",
        "content": user_message
    })

    reply = ollama_reply(user_message, chat_history)

    chat_history.append({
        "role": "assistant",
        "content": reply
    })

    return jsonify({
        "reply": reply
    })


@app.route("/vision", methods=["POST"])
def vision():
    global chat_history

    data = request.get_json()

    if not data or "message" not in data or "image_base64" not in data:
        return jsonify({
            "error": "Please send message and image_base64"
        }), 400

    user_message = data["message"]
    image_base64 = data["image_base64"]

    chat_history.append({
        "role": "user",
        "content": user_message
    })

    reply = ollama_vision_reply(user_message, chat_history, image_base64)

    chat_history.append({
        "role": "assistant",
        "content": reply
    })

    return jsonify({
        "reply": reply
    })


@app.route("/clear", methods=["POST"])
def clear():
    global chat_history
    chat_history = []
    return jsonify({"message": "Chat history cleared"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)