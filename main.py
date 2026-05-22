import tkinter as tk
from tkinter import font as tkfont
import threading
import queue
import time
import re
import base64
import requests
import chromadb
from tkinter import font
from PIL import Image, ImageTk
import datetime

# ---------------- OLLAMA ----------------
OLLAMA_MODEL = "llama3.2:1b"
VISION_MODEL = "llava"
OLLAMA_URL = "http://localhost:11434/api/chat"

EMBED_MODEL = "nomic-embed-text"
EMBED_URL = "http://localhost:11434/api/embeddings"
# ----------------------------------------

try:
    import cv2
    CAMERA_AVAILABLE = True
except Exception:
    CAMERA_AVAILABLE = False

try:
    from PIL import Image, ImageTk
    PIL_AVAILABLE = True
except Exception:
    PIL_AVAILABLE = False

try:
    import speech_recognition as sr
    rec = sr.Recognizer()
    rec.energy_threshold = 300
    rec.dynamic_energy_threshold = True
    rec.pause_threshold = 0.8
    SPEECH_AVAILABLE = True
except Exception:
    SPEECH_AVAILABLE = False

try:
    import pyttsx3
    TTS_AVAILABLE = True
except Exception:
    TTS_AVAILABLE = False


# ── Palette ───────────────────────────────────────────────────────────────────
BG_DARK      = "#000a26"
BG_MID       = "#091a49"
BG_CARD      = "#6E97F8"
BORDER_DIM   = "#476bbf"
BORDER_GLOW  = "#76a2db"

CYAN         = "#53c6dd"
CYAN_DIM     = "#EBF3F6"
CYAN_GLOW    = "#00eeff22"

AMBER        = "#ffb347"
AMBER_DIM    = "#a06020"

GREEN_OK     = "#0fbc31"
RED_ERR      = "#ff4d6d"
YELLOW_WARN  = "#ffd166"

TEXT_PRI     = "#e8eaf6"
TEXT_SEC     = "#eaf0fc"
TEXT_DIM     = "#e9ecf3"

MIC_COLOR    = "#000000"   # black mic button

AI_NAME_CLR  = CYAN
YOU_NAME_CLR = AMBER
SYS_CLR      = TEXT_DIM


# ── Real-time system prompt ───────────────────────────────────────────────────
def get_system_prompt():
    now = datetime.datetime.now()
    date_str = now.strftime("%A, %B %d, %Y")
    time_str = now.strftime("%I:%M %p")
    return f"""You are Simu AI, a sharp, warm AI assistant in a voice conversation.
Answer directly, clearly, and naturally.
No markdown unless the user asks for code.
Keep normal replies concise.
Use relevant memory only when it helps.
If a camera image is provided, describe only what is visible right now.
When asked what you can see, use the live camera frame instead of guessing.

Today's date is {date_str} and the current time is {time_str}.
Always use this date and time when the user asks about the current date or time.
"""


# ── Direct date/time interception (bypasses model entirely) ──────────────────
def get_datetime_answer(text):
    t = text.lower().strip()
    now = datetime.datetime.now()

    date_triggers = [
        "what is today", "what's today", "whats today",
        "today's date", "todays date", "what date is it",
        "what is the date", "what's the date", "current date",
        "tell me the date", "what day is it", "what day is today",
        "which day is today", "what is today's date",
    ]
    time_triggers = [
        "what time is it", "what's the time", "whats the time",
        "current time", "tell me the time", "what is the time",
        "what time is", "time right now",
    ]
    both_triggers = [
        "date and time", "time and date", "what is today and time",
    ]

    if any(tr in t for tr in both_triggers):
        return f"Right now it's {now.strftime('%I:%M %p')} on {now.strftime('%A, %B %d, %Y')}."
    if any(tr in t for tr in time_triggers):
        return f"The current time is {now.strftime('%I:%M %p')}."
    if any(tr in t for tr in date_triggers):
        return f"Today is {now.strftime('%A, %B %d, %Y')}."
    return None


# ── Vector Memory ─────────────────────────────────────────────────────────────
chroma_client = chromadb.PersistentClient(path="./simu_memory")
memory_collection = chroma_client.get_or_create_collection("simu_ai_memory")


def get_embedding(text):
    response = requests.post(
        EMBED_URL,
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=60
    )
    if response.status_code != 200:
        raise RuntimeError(f"Embedding error {response.status_code}: {response.text}")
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


# ── Helpers ───────────────────────────────────────────────────────────────────
def clean_speech(text):
    text = re.sub(r"```[\s\S]*?```", "code block omitted", text)
    text = re.sub(r"[*#_`]+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def is_vision_question(text):
    text = text.lower()
    triggers = [
        "what can you see", "what do you see", "can you see me",
        "look at me", "describe me", "describe camera",
        "what am i doing", "how do i look", "what is happening",
        "what's happening", "what is going on", "what's going on",
        "camera", "see through camera"
    ]
    return any(t in text for t in triggers)


def ollama_vision_reply(user_text, history, frame_b64):
    if not frame_b64:
        return "I cannot see anything yet because no camera frame is available."

    memory = search_memory(user_text)
    system_text = get_system_prompt()
    if memory:
        system_text += "\n\nRelevant memory:\n" + memory

    messages = [{"role": "system", "content": system_text}]
    for msg in history[-6:]:
        role = "assistant" if msg["role"] == "assistant" else "user"
        messages.append({"role": role, "content": msg["content"]})
    messages.append({
        "role": "user",
        "content": (
            user_text
            + "\n\nUse the attached live camera frame. "
            + "Describe only what is visible right now: the person, posture, expression, objects, background, and action."
        ),
        "images": [frame_b64]
    })

    try:
        response = requests.post(
            OLLAMA_URL,
            json={"model": VISION_MODEL, "messages": messages, "stream": False},
            timeout=180
        )
        if response.status_code != 200:
            return (
                f"Ollama vision error {response.status_code}: {response.text}\n"
                f"Install the vision model with: ollama pull {VISION_MODEL}"
            )
        reply = response.json()["message"]["content"].strip()
        save_memory("User asked camera: " + user_text)
        save_memory("Assistant saw: " + reply)
        return reply
    except requests.exceptions.ConnectionError:
        return f"Ollama is not running. Open terminal and run: ollama run {VISION_MODEL}"
    except Exception as e:
        return f"Ollama vision error: {e}"


def ollama_reply(user_text, history):
    memory = search_memory(user_text)
    system_text = get_system_prompt()
    if memory:
        system_text += "\n\nRelevant memory:\n" + memory

    messages = [{"role": "system", "content": system_text}]
    for msg in history[-10:]:
        role = "assistant" if msg["role"] == "assistant" else "user"
        messages.append({"role": role, "content": msg["content"]})
    messages.append({"role": "user", "content": user_text})

    try:
        response = requests.post(
            OLLAMA_URL,
            json={"model": OLLAMA_MODEL, "messages": messages, "stream": False},
            timeout=120
        )
        if response.status_code != 200:
            return f"Ollama error {response.status_code}: {response.text}"
        reply = response.json()["message"]["content"].strip()
        save_memory("User: " + user_text)
        save_memory("Assistant: " + reply)
        return reply
    except requests.exceptions.ConnectionError:
        return "Ollama is not running. Open terminal and run: ollama run llama3.2:1b"
    except Exception as e:
        return f"Ollama error: {e}"


# ── Speaker ───────────────────────────────────────────────────────────────────
class Speaker:
    def __init__(self):
        self.lock = threading.Lock()

    def speak(self, text, done=None):
        if not TTS_AVAILABLE:
            if done:
                done()
            return
        text = clean_speech(text)

        def run():
            with self.lock:
                try:
                    engine = pyttsx3.init()
                    engine.setProperty("rate", 165)
                    engine.setProperty("volume", 1.0)
                    engine.say(text)
                    engine.runAndWait()
                    engine.stop()
                except Exception:
                    pass
                finally:
                    if done:
                        done()

        threading.Thread(target=run, daemon=True).start()


spk = Speaker()


# ── Animated dot indicator ────────────────────────────────────────────────────
class PulseDot(tk.Canvas):
    def __init__(self, parent, color=GREEN_OK, size=10, **kw):
        super().__init__(parent, width=size, height=size,
                         bg=BG_MID, highlightthickness=0, **kw)
        self._color = color
        self._size = size
        self._alpha = 1.0
        self._dir = -1
        self._animating = False
        self._dot = self.create_oval(1, 1, size-1, size-1, fill=color, outline="")

    def set_color(self, color):
        self._color = color
        self.itemconfig(self._dot, fill=color)

    def start_pulse(self):
        self._animating = True
        self._pulse()

    def stop_pulse(self):
        self._animating = False
        self.itemconfig(self._dot, fill=self._color)

    def _pulse(self):
        if not self._animating:
            return
        self._alpha += self._dir * 0.08
        if self._alpha <= 0.3:
            self._dir = 1
        elif self._alpha >= 1.0:
            self._dir = -1
            self._alpha = 1.0

        r1, g1, b1 = self.winfo_rgb(self._color)
        r2, g2, b2 = self.winfo_rgb(BG_MID)
        a = self._alpha
        r = int(r1 * a + r2 * (1 - a)) >> 8
        g = int(g1 * a + g2 * (1 - a)) >> 8
        b = int(b1 * a + b2 * (1 - a)) >> 8
        blended = f"#{r:02x}{g:02x}{b:02x}"
        self.itemconfig(self._dot, fill=blended)
        self.after(40, self._pulse)


# ── Main App ──────────────────────────────────────────────────────────────────
class SimuAI(tk.Tk):
    def __init__(self):
        super().__init__()

        self.title("Simu AI")
        self.geometry("1180x740")
        self.minsize(960, 620)
        self.configure(bg=BG_DARK)

        self.history = []
        self.q = queue.Queue()

        self.cap = None
        self.cam_active = False
        self.frame_b64 = None
        self.photo = None

        self.listening = False
        self.speaking = False
        self.busy = False
        self.last_request_time = 0

        self._load_fonts()
        self._build()
        self._poll()

        self.after(500, self._welcome)
        if CAMERA_AVAILABLE:
            self.after(800, self._init_cam)

    # ── Fonts ─────────────────────────────────────────────────────────────────
    def _load_fonts(self):
        self.f_title  = tkfont.Font(family="Times New Roman", size=24, weight="bold")
        self.f_sub    = tkfont.Font(family="Times New Roman", size=10)
        self.f_label  = tkfont.Font(family="Times New Roman", size=12, weight="bold")
        self.f_msg    = tkfont.Font(family="Times New Roman", size=12)
        self.f_name   = tkfont.Font(family="Times New Roman", size=12, weight="bold")
        self.f_btn    = tkfont.Font(family="Times New Roman", size=12, weight="bold")
        self.f_small  = tkfont.Font(family="Times New Roman", size=12)
        self.f_input  = tkfont.Font(family="Times New Roman", size=14)

    def _load_logo(self, path, width=180):
        try:
            img = Image.open(path)
            ratio = width / img.width
            height = int(img.height * ratio)
            img = img.resize((width, height), Image.LANCZOS)
            return ImageTk.PhotoImage(img)
        except Exception as e:
            print("Logo load error:", e)
            return None

    def _build(self):
        # ── Sidebar ──────────────────────────────────────────────────────────
        side = tk.Frame(self, bg=BG_MID, width=300)
        side.pack(side=tk.LEFT, fill=tk.Y)
        side.pack_propagate(False)

        tk.Frame(self, bg=BORDER_GLOW, width=1).pack(side=tk.LEFT, fill=tk.Y)

        logo_frame = tk.Frame(side, bg=BG_MID)
        logo_frame.pack(fill=tk.X, padx=20, pady=(24, 0))

        # Logo image — place logo.png in same folder as this script
        self._logo_img = self._load_logo("logo.png", width=160)
        if self._logo_img:
            tk.Label(logo_frame, image=self._logo_img, bg=BG_MID).pack(anchor="w", pady=(0, 8))
        else:
            tk.Label(
                logo_frame, text="◈ SIMU AI",
                font=self.f_title, bg=BG_MID, fg=CYAN
            ).pack(anchor="w")

        tk.Label(
            logo_frame,
            text="LOCAL  ·  VOICE  ·  VISION  ·  MEMORY",
            font=self.f_sub, bg=BG_MID, fg=TEXT_DIM
        ).pack(anchor="w", pady=(2, 0))

        self._hsep(side)

        cam_label_row = tk.Frame(side, bg=BG_MID)
        cam_label_row.pack(fill=tk.X, padx=20, pady=(14, 6))

        self._dot_cam = PulseDot(cam_label_row, color=TEXT_DIM)
        self._dot_cam.pack(side=tk.LEFT, padx=(0, 6))

        tk.Label(
            cam_label_row, text="CAMERA",
            font=self.f_label, bg=BG_MID, fg=TEXT_SEC
        ).pack(side=tk.LEFT)

        self.cam_status_lbl = tk.Label(
            cam_label_row, text="INIT",
            font=self.f_small, bg=BG_MID, fg=TEXT_DIM
        )
        self.cam_status_lbl.pack(side=tk.RIGHT)

        cam_border = tk.Frame(side, bg=BORDER_GLOW, padx=1, pady=1)
        cam_border.pack(padx=16, fill=tk.X)

        self.cam_canvas = tk.Label(
            cam_border, bg="#060d1a",
            text="no signal",
            fg=TEXT_DIM,
            font=self.f_small,
            height=250
        )
        self.cam_canvas.pack(fill=tk.X)

        btn_row = tk.Frame(side, bg=BG_MID)
        btn_row.pack(fill=tk.X, padx=16, pady=(8, 0))

        self.cam_btn = self._mk_btn(btn_row, "⏸  Pause", self._toggle_cam, style="ghost")
        self.cam_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))

        self._mk_btn(btn_row, "👁  Describe", self._describe_camera, style="ghost").pack(
            side=tk.LEFT, fill=tk.X, expand=True
        )

        self._hsep(side)

        status_frame = tk.Frame(side, bg=BG_MID)
        status_frame.pack(fill=tk.X, padx=20, pady=(10, 4))

        tk.Label(
            status_frame, text="STATUS",
            font=self.f_label, bg=BG_MID, fg=TEXT_SEC
        ).pack(anchor="w", pady=(0, 8))

        stat_row = tk.Frame(status_frame, bg=BG_MID)
        stat_row.pack(fill=tk.X, pady=(0, 4))

        self._status_dot = PulseDot(stat_row, color=GREEN_OK, size=10)
        self._status_dot.pack(side=tk.LEFT, padx=(0, 8))

        self.status_txt = tk.Label(
            stat_row, text="Ready",
            font=self.f_small, bg=BG_MID, fg=GREEN_OK
        )
        self.status_txt.pack(side=tk.LEFT)

        self.thinking_lbl = tk.Label(
            status_frame, text="",
            font=self.f_small, bg=BG_MID, fg=CYAN
        )
        self.thinking_lbl.pack(anchor="w")

        info_frame = tk.Frame(side, bg=BG_CARD, padx=14, pady=10)
        info_frame.pack(fill=tk.X, padx=16, pady=(12, 0))

        for label, val in [
            ("Chat  ", OLLAMA_MODEL),
            ("Vision", VISION_MODEL),
            ("Embed ", EMBED_MODEL),
        ]:
            row = tk.Frame(info_frame, bg=BG_CARD)
            row.pack(fill=tk.X, pady=2)
            tk.Label(row, text=label, font=self.f_small, bg=BG_CARD, fg=TEXT_DIM).pack(side=tk.LEFT)
            tk.Label(row, text=val, font=self.f_small, bg=BG_CARD, fg=CYAN_DIM).pack(side=tk.LEFT, padx=(4, 0))

        self._hsep(side)

        btns_frame = tk.Frame(side, bg=BG_MID)
        btns_frame.pack(fill=tk.X, padx=16, pady=(4, 20))

        self._mk_btn(btns_frame, "⌫  Clear conversation", self._clear, style="ghost").pack(
            fill=tk.X, pady=(0, 6)
        )
        self._mk_btn(btns_frame, "⌫  Clear vector memory", self._clear_memory, style="ghost").pack(
            fill=tk.X
        )

        # ── Main chat area ────────────────────────────────────────────────────
        right = tk.Frame(self, bg=BG_DARK)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        topbar = tk.Frame(right, bg=BG_DARK, pady=18)
        topbar.pack(fill=tk.X, padx=28)

        tk.Label(
            topbar, text="Conversation",
            font=self.f_title, bg=BG_DARK, fg=TEXT_PRI
        ).pack(side=tk.LEFT)

        self.mic_indicator = tk.Label(
            topbar, text="",
            font=self.f_small, bg=BG_DARK, fg=RED_ERR
        )
        self.mic_indicator.pack(side=tk.RIGHT, padx=4)

        tk.Frame(right, bg=BORDER_GLOW, height=1).pack(fill=tk.X, padx=28)

        chat_outer = tk.Frame(right, bg=BG_DARK)
        chat_outer.pack(fill=tk.BOTH, expand=True, padx=0, pady=0)

        scrollbar = tk.Scrollbar(
            chat_outer, bg=BG_MID,
            troughcolor=BG_DARK,
            activebackground=BORDER_GLOW,
            relief=tk.FLAT, width=5
        )
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.chat = tk.Text(
            chat_outer,
            bg=BG_DARK, fg=TEXT_PRI,
            font=self.f_msg,
            relief=tk.FLAT,
            wrap=tk.WORD,
            padx=28, pady=20,
            insertbackground=CYAN,
            selectbackground=BORDER_GLOW,
            yscrollcommand=scrollbar.set,
            cursor="arrow",
            state=tk.DISABLED,
            spacing1=0,
            spacing3=0,
        )
        self.chat.pack(fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.chat.yview)

        self.chat.tag_config("ai_name",   foreground=CYAN,      font=self.f_name)
        self.chat.tag_config("ai_body",   foreground=TEXT_PRI,  font=self.f_msg,
                             lmargin1=12, lmargin2=12, spacing1=3, spacing3=16)
        self.chat.tag_config("you_name",  foreground=AMBER,     font=self.f_name)
        self.chat.tag_config("you_body",  foreground="#d4c9a8", font=self.f_msg,
                             lmargin1=12, lmargin2=12, spacing1=3, spacing3=16)
        self.chat.tag_config("ts",        foreground=TEXT_DIM,  font=self.f_small)
        self.chat.tag_config("sys",       foreground=TEXT_DIM,  font=self.f_small,
                             lmargin1=12, spacing1=2, spacing3=6)
        self.chat.tag_config("divider",   foreground=BORDER_GLOW, font=self.f_small)

        # ── Input bar ─────────────────────────────────────────────────────────
        input_wrap = tk.Frame(right, bg=BG_DARK, pady=0)
        input_wrap.pack(fill=tk.X, padx=28, pady=(0, 24))

        tk.Frame(input_wrap, bg=BORDER_GLOW, height=1).pack(fill=tk.X, pady=(0, 12))

        bar_border = tk.Frame(input_wrap, bg=BORDER_GLOW, padx=1, pady=1)
        bar_border.pack(fill=tk.X)
        bar_inner = tk.Frame(bar_border, bg=BG_CARD)
        bar_inner.pack(fill=tk.X)

        self.mic_btn = tk.Button(
            bar_inner,
            text="🎤",
            font=tkfont.Font(size=16),
            bg=BG_CARD,
            fg=MIC_COLOR,                  # ← black mic icon
            activebackground=BG_MID,
            activeforeground=MIC_COLOR,
            relief=tk.FLAT,
            padx=14, pady=10,
            cursor="hand2",
            bd=0,
            command=self._toggle_listen
        )
        self.mic_btn.pack(side=tk.LEFT)

        tk.Frame(bar_inner, bg=BORDER_GLOW, width=1).pack(side=tk.LEFT, fill=tk.Y, pady=6)

        self.entry_var = tk.StringVar()
        self.entry = tk.Entry(
            bar_inner,
            textvariable=self.entry_var,
            font=self.f_input,
            bg=BG_CARD,
            fg=TEXT_PRI,
            insertbackground=CYAN,
            relief=tk.FLAT,
            highlightthickness=0,
            bd=0
        )
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=10, padx=12)
        self.entry.bind("<Return>", lambda e: self._send())
        self.entry.focus()

        tk.Frame(bar_inner, bg=BORDER_GLOW, width=1).pack(side=tk.LEFT, fill=tk.Y, pady=6)

        self.send_btn = tk.Button(
            bar_inner,
            text="Send  ↵",
            font=self.f_btn,
            bg=CYAN,
            fg=BG_DARK,
            activebackground=CYAN_DIM,
            activeforeground=TEXT_PRI,
            relief=tk.FLAT,
            padx=20, pady=10,
            cursor="hand2",
            bd=0,
            command=self._send
        )
        self.send_btn.pack(side=tk.LEFT)

        tk.Label(
            input_wrap,
            text="Press Enter to send  ·  Click 🎤 to speak",
            font=self.f_small,
            bg=BG_DARK, fg=TEXT_DIM
        ).pack(anchor="e", pady=(6, 0))

    # ── Widget helpers ────────────────────────────────────────────────────────
    def _hsep(self, parent):
        tk.Frame(parent, bg=BORDER_DIM, height=1).pack(fill=tk.X, padx=16, pady=12)

    def _mk_btn(self, parent, text, cmd, style="ghost"):
        if style == "ghost":
            return tk.Button(
                parent, text=text,
                font=self.f_small,
                bg=BG_CARD, fg=TEXT_SEC,
                activebackground=BORDER_DIM,
                activeforeground=TEXT_PRI,
                relief=tk.FLAT,
                padx=10, pady=7,
                cursor="hand2", bd=0,
                command=cmd
            )
        return tk.Button(
            parent, text=text,
            font=self.f_btn,
            bg=CYAN, fg=BG_DARK,
            activebackground=CYAN_DIM,
            relief=tk.FLAT,
            padx=14, pady=8,
            cursor="hand2", bd=0,
            command=cmd
        )

    # ── Camera ────────────────────────────────────────────────────────────────
    def _init_cam(self):
        try:
            self.cap = cv2.VideoCapture(0)
            if self.cap.isOpened():
                self.cam_active = True
                self.cam_status_lbl.config(text="LIVE", fg=GREEN_OK)
                self._dot_cam.set_color(GREEN_OK)
                self._dot_cam.start_pulse()
                self._feed()
            else:
                self.cam_status_lbl.config(text="NONE", fg=RED_ERR)
                self._dot_cam.set_color(RED_ERR)
        except Exception:
            self.cam_status_lbl.config(text="ERR", fg=RED_ERR)
            self._dot_cam.set_color(RED_ERR)

    def _feed(self):
        if not self.cam_active or not self.cap:
            return
        try:
            ret, frame = self.cap.read()
            if ret and frame is not None and PIL_AVAILABLE:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb)
                img.thumbnail((268, 200))
                self.photo = ImageTk.PhotoImage(image=img)
                self.cam_canvas.configure(image=self.photo, text="")

                _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
                self.frame_b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
        except Exception:
            pass
        self.after(100, self._feed)

    def _toggle_cam(self):
        if self.cam_active:
            self.cam_active = False
            self.cam_btn.config(text="▶  Resume")
            self.cam_status_lbl.config(text="PAUSED", fg=YELLOW_WARN)
            self._dot_cam.set_color(YELLOW_WARN)
            self._dot_cam.stop_pulse()
        else:
            self.cam_active = True
            self.cam_btn.config(text="⏸  Pause")
            self.cam_status_lbl.config(text="LIVE", fg=GREEN_OK)
            self._dot_cam.set_color(GREEN_OK)
            self._dot_cam.start_pulse()
            self._feed()

    def _describe_camera(self):
        if not self.frame_b64:
            self._add_sys("No camera frame available yet.")
            return
        self._process("What can you see right now through the camera?", use_camera=True)

    # ── Status helpers ────────────────────────────────────────────────────────
    def _set_status(self, text, color=GREEN_OK, pulse=False):
        self._status_dot.set_color(color)
        self.status_txt.config(text=text, fg=color)
        if pulse:
            self._status_dot.start_pulse()
        else:
            self._status_dot.stop_pulse()

    def _set_thinking(self, on=True):
        dots = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
        if on:
            self._think_idx = getattr(self, "_think_idx", 0)
            self.thinking_lbl.config(
                text=f"{dots[self._think_idx % len(dots)]}  generating response…"
            )
            self._think_idx += 1
            self._think_job = self.after(80, lambda: self._set_thinking(True))
        else:
            if hasattr(self, "_think_job"):
                self.after_cancel(self._think_job)
            self.thinking_lbl.config(text="")

    # ── Chat display ──────────────────────────────────────────────────────────
    def _add_msg(self, name, text, kind):
        self.chat.config(state=tk.NORMAL)
        ts = time.strftime("%H:%M")
        if kind == "ai":
            self.chat.insert(tk.END, f"\n◈ {name}  ", "ai_name")
            self.chat.insert(tk.END, f"{ts}\n", "ts")
            self.chat.insert(tk.END, f"{text}\n", "ai_body")
        else:
            self.chat.insert(tk.END, f"\n▸ You  ", "you_name")
            self.chat.insert(tk.END, f"{ts}\n", "ts")
            self.chat.insert(tk.END, f"{text}\n", "you_body")
        self.chat.config(state=tk.DISABLED)
        self.chat.see(tk.END)

    def _add_sys(self, text):
        self.chat.config(state=tk.NORMAL)
        self.chat.insert(tk.END, f"\n  ⚑ {text}\n", "sys")
        self.chat.config(state=tk.DISABLED)
        self.chat.see(tk.END)

    # ── Mic ───────────────────────────────────────────────────────────────────
    def _toggle_listen(self):
        if not SPEECH_AVAILABLE:
            self._add_sys("Mic unavailable — run: pip install SpeechRecognition pyaudio")
            return
        if self.listening or self.busy:
            return
        self.listening = True
        self.mic_btn.config(text="⏹", fg=RED_ERR)
        self.mic_indicator.config(text="● REC")
        self._set_status("Listening…", RED_ERR, pulse=True)
        threading.Thread(target=self._listen_thread, daemon=True).start()

    def _listen_thread(self):
        try:
            with sr.Microphone() as src:
                rec.adjust_for_ambient_noise(src, duration=0.3)
                audio = rec.listen(src, timeout=8, phrase_time_limit=15)
            text = rec.recognize_google(audio)
            self.q.put(("said", text))
        except sr.WaitTimeoutError:
            self.q.put(("err", "Didn't catch that. Try again."))
        except sr.UnknownValueError:
            self.q.put(("err", "Couldn't understand. Please speak clearly."))
        except Exception as e:
            self.q.put(("err", f"Mic error: {e}"))
        finally:
            self.listening = False

    # ── Send / Process ────────────────────────────────────────────────────────
    def _send(self):
        text = self.entry_var.get().strip()
        if not text:
            return
        self.entry_var.set("")
        self._process(text, use_camera=is_vision_question(text))

    def _process(self, text, use_camera=False):
        now = time.time()
        if self.busy:
            self._add_sys("Please wait for the current response to finish.")
            return
        if now - self.last_request_time < 2:
            self._add_sys("Wait a moment before sending again.")
            return

        self.last_request_time = now
        self.busy = True

        self._add_msg("You", text, "you")
        self.history.append({"role": "user", "content": text})

        self._set_status("Thinking…", CYAN, pulse=True)
        self._set_thinking(True)
        self.mic_btn.config(state=tk.DISABLED, fg=TEXT_DIM)
        self.send_btn.config(state=tk.DISABLED, bg=BORDER_GLOW, fg=TEXT_DIM)

        frame = self.frame_b64 if use_camera else None
        dt_answer = get_datetime_answer(text)

        def worker():
            if dt_answer:
                reply = dt_answer
            elif frame:
                reply = ollama_vision_reply(text, self.history, frame)
            else:
                reply = ollama_reply(text, self.history)
            self.q.put(("reply", reply))          # ← always called, for every branch

        threading.Thread(target=worker, daemon=True).start()

    # ── Poll queue ────────────────────────────────────────────────────────────
    def _poll(self):
        try:
            while True:
                item = self.q.get_nowait()
                kind = item[0]

                if kind == "said":
                    self.mic_btn.config(text="🎤", fg=MIC_COLOR, state=tk.NORMAL)
                    self.mic_indicator.config(text="")
                    self._process(item[1], use_camera=is_vision_question(item[1]))

                elif kind == "reply":
                    reply = item[1]
                    self._add_msg("Simu AI", reply, "ai")
                    self.history.append({"role": "assistant", "content": reply})
                    self._set_thinking(False)
                    self._set_status("Speaking…", AMBER, pulse=True)
                    self.speaking = True
                    spk.speak(reply, done=lambda: self.q.put(("done", None)))

                elif kind == "done":
                    self.speaking = False
                    self.busy = False
                    self._set_status("Ready", GREEN_OK)
                    self.mic_btn.config(state=tk.NORMAL, text="🎤", fg=MIC_COLOR)
                    self.send_btn.config(state=tk.NORMAL, bg=CYAN, fg=BG_DARK)

                elif kind == "err":
                    self.busy = False
                    self.listening = False
                    self._add_sys(item[1])
                    self._set_thinking(False)
                    self._set_status("Ready", GREEN_OK)
                    self.mic_btn.config(text="🎤", fg=MIC_COLOR, state=tk.NORMAL)
                    self.mic_indicator.config(text="")
                    self.send_btn.config(state=tk.NORMAL, bg=CYAN, fg=BG_DARK)

        except queue.Empty:
            pass

        self.after(80, self._poll)

    # ── Misc ──────────────────────────────────────────────────────────────────
    def _welcome(self):
        msg = "Hey! I'm Simu AI — chat, listen, speak, and remember. How can I help?"
        self._add_msg("Simu AI", msg, "ai")
        spk.speak(msg)

    def _clear(self):
        self.history.clear()
        self.chat.config(state=tk.NORMAL)
        self.chat.delete("1.0", tk.END)
        self.chat.config(state=tk.DISABLED)
        self._add_sys("Conversation cleared.")

    def _clear_memory(self):
        global memory_collection
        try:
            chroma_client.delete_collection("simu_ai_memory")
            memory_collection = chroma_client.get_or_create_collection("simu_ai_memory")
            self._add_sys("Vector memory cleared.")
        except Exception as e:
            self._add_sys(f"Memory clear error: {e}")

    def on_close(self):
        try:
            if self.cap:
                self.cap.release()
        except Exception:
            pass
        self.destroy()


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 56)
    print("  Simu AI — Voice · Vision · Vector Memory")
    print("=" * 56)
    print(f"  Chat model   : {OLLAMA_MODEL}")
    print(f"  Vision model : {VISION_MODEL}")
    print(f"  Embed model  : {EMBED_MODEL}")
    print(f"  Camera       : {'OK' if CAMERA_AVAILABLE else 'pip install opencv-python'}")
    print(f"  PIL          : {'OK' if PIL_AVAILABLE else 'pip install Pillow'}")
    print(f"  Microphone   : {'OK' if SPEECH_AVAILABLE else 'pip install SpeechRecognition pyaudio'}")
    print(f"  TTS          : {'OK' if TTS_AVAILABLE else 'pip install pyttsx3'}")
    print("=" * 56)

    app = SimuAI()
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()