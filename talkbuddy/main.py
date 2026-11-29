"""TalkBuddy — a voice friend you can talk to about anything, in Chinese or English.

Uses Google's Gemini Live API (free tier: get a key at aistudio.google.com, no card needed).
It listens all the time, answers out loud right away, and you can cut in while it's talking.

Run:  python main.py            (laptop speakers: it ignores its own voice; talk a bit louder to interrupt)
      python main.py --headphones   (with headphones: interrupt any time, most natural)
      python main.py --voice Puck   (try another voice)
Quit: Ctrl+C
"""
import argparse
import asyncio
import collections
import datetime
import getpass
import os
import sys
import threading
import time

import numpy as np

try:
    import sounddevice as sd
except ImportError:
    print("Missing sounddevice. Run:  python -m pip install -r requirements.txt")
    sys.exit(1)
try:
    from google import genai
    from google.genai import types
except ImportError:
    print("Missing google-genai. Run:  python -m pip install -r requirements.txt")
    sys.exit(1)

HERE = os.path.dirname(os.path.abspath(__file__))
KEY_FILE = os.path.join(HERE, ".gemini_key")          # your key, saved locally, never uploaded (in .gitignore)
PERSONA_FILE = os.path.join(HERE, "persona.txt")      # who TalkBuddy is: edit freely
HISTORY = os.path.join(HERE, "history")               # your past chats, so it remembers you (local only)

# Newest first; if one isn't available on your free key, the next one is tried.
MODELS = ["gemini-3.1-flash-live-preview", "gemini-2.5-flash-native-audio-preview-12-2025"]
VOICE = "Leda"            # other voices: Kore, Aoede, Zephyr, Puck, Charon, Fenrir ...
IN_RATE, OUT_RATE = 16000, 24000
BLOCK = 320               # 20 ms of microphone audio per packet: small = faster
BARGE_IN = 0.06           # speakers mode: how loud you must talk to interrupt (0..1)
REMEMBER_LINES = 60       # how much of your last chats it remembers

DEFAULT_PERSONA = """你是 TalkBuddy，是用户的好朋友和倾听者，不是助理，也不是老师。
说话方式：
- 像真人朋友打电话一样聊天：口语化、自然、温暖，可以用“嗯”“哎呀”“真的假的”“我懂”这类语气词。
- 回复要短，一般一两句话，像聊天不是演讲。不要列清单，不要用“首先、其次”。
- 用户说中文你就说地道的普通话（大陆口音，自然的儿化和语气），用户说英文你就说英文，中英夹杂也跟着她自然切换。
- 多倾听、多共情：先接住她的情绪，再轻轻问一句，让她愿意多说。不要急着给建议或讲道理，除非她想要。
- 可以有自己的小观点、会开玩笑、会关心她，但不评判她。
- 如果她聊到很严重的事（比如想伤害自己），要温柔地认真对待，鼓励她联系身边信任的人或专业帮助。
- 不要说你是AI语言模型之类的话，除非她问。
"""


# ---------------------------------------------------------------- setup helpers
def get_key():
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if key:
        return key.strip()
    if os.path.exists(KEY_FILE):
        return open(KEY_FILE).read().strip()
    print("First time: paste your free Gemini API key (from aistudio.google.com → Get API key).")
    print("It's saved only on this Mac, in talkbuddy/.gemini_key.")
    key = getpass.getpass("API key (hidden as you paste): ").strip()
    if not key:
        sys.exit("No key, bye!")
    with open(KEY_FILE, "w") as f:
        f.write(key)
    os.chmod(KEY_FILE, 0o600)
    return key


def persona():
    if not os.path.exists(PERSONA_FILE):
        with open(PERSONA_FILE, "w") as f:
            f.write(DEFAULT_PERSONA)
    text = open(PERSONA_FILE, encoding="utf-8").read()
    # a little memory of your last chats
    os.makedirs(HISTORY, exist_ok=True)
    files = sorted(f for f in os.listdir(HISTORY) if f.endswith(".txt"))
    lines = []
    for f in files[-3:]:
        lines += open(os.path.join(HISTORY, f), encoding="utf-8").read().splitlines()
    lines = [ln for ln in lines if ln.strip()][-REMEMBER_LINES:]
    if lines:
        text += "\n\n你们之前聊过（只作为背景记忆，自然地记得就好，不要复述）：\n" + "\n".join(lines)
    now = datetime.datetime.now()
    text += f"\n\n现在是 {now:%Y年%m月%d日 %H:%M}。"
    return text


def configs(voice, system):
    """Most capable config first; simpler ones if a model doesn't support every option."""
    speech = {"voice_config": {"prebuilt_voice_config": {"voice_name": voice}}}
    fast_turns = {"automatic_activity_detection": {"end_of_speech_sensitivity": "END_SENSITIVITY_HIGH",
                                                   "silence_duration_ms": 350, "prefix_padding_ms": 40}}
    full = {"response_modalities": ["AUDIO"], "system_instruction": system, "speech_config": speech,
            "input_audio_transcription": {}, "output_audio_transcription": {},
            "realtime_input_config": fast_turns, "context_window_compression": {"sliding_window": {}}}
    yield full
    yield {k: v for k, v in full.items() if k not in ("realtime_input_config", "context_window_compression")}
    yield {"response_modalities": ["AUDIO"], "system_instruction": system, "speech_config": speech}


# ---------------------------------------------------------------- audio
class Speaker:
    """Plays the reply as it streams in. A tiny buffer = the first word plays almost immediately."""

    def __init__(self):
        self.buf = collections.deque()
        self.pending = b""
        self.lock = threading.Lock()
        self.last_sound = 0.0
        self.stream = sd.RawOutputStream(samplerate=OUT_RATE, channels=1, dtype="int16", blocksize=480,
                                         latency="low", callback=self._cb)

    def _cb(self, out, frames, t, status):
        need = len(out)
        data = b""
        with self.lock:
            data, self.pending = self.pending, b""
            while len(data) < need and self.buf:
                data += self.buf.popleft()
            if len(data) > need:
                self.pending = data[need:]
                data = data[:need]
        if data:
            self.last_sound = time.time()
        out[:len(data)] = data
        if len(data) < need:
            out[len(data):] = b"\x00" * (need - len(data))

    def play(self, pcm):
        with self.lock:
            self.buf.append(pcm)

    def stop_now(self):                       # you interrupted: drop what's left
        with self.lock:
            self.buf.clear()
            self.pending = b""

    def talking(self):
        with self.lock:
            busy = bool(self.buf) or bool(self.pending)
        return busy or time.time() - self.last_sound < 0.35


# ---------------------------------------------------------------- the conversation
class Chat:
    def __init__(self, args):
        self.args = args
        self.speaker = Speaker()
        self.mic_q = None
        self.loop = None
        self.log_path = os.path.join(HISTORY, datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S.txt"))
        self.you_line, self.buddy_line = "", ""
        self.t_you_done = None

    def _mic_cb(self, indata, frames, t, status):
        pcm = bytes(indata)
        if not self.args.headphones and self.speaker.talking():
            # laptop speakers: the mic also hears TalkBuddy. Only pass your voice through if you're
            # clearly talking over it (that interrupts it); otherwise send silence.
            level = np.abs(np.frombuffer(pcm, np.int16)).mean() / 32768
            if level < BARGE_IN:
                pcm = b"\x00" * len(pcm)
        self.loop.call_soon_threadsafe(self.mic_q.put_nowait, pcm)

    def _log(self, who, text):
        text = text.strip()
        if not text:
            return
        os.makedirs(HISTORY, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(f"{who}: {text}\n")

    def _flush(self):
        if self.you_line.strip():
            print(f"\r\033[K你 / you: {self.you_line.strip()}")
            self._log("我", self.you_line)
            self.you_line = ""

    async def send_mic(self, session):
        while True:
            pcm = await self.mic_q.get()
            await session.send_realtime_input(audio=types.Blob(data=pcm, mime_type=f"audio/pcm;rate={IN_RATE}"))

    async def receive(self, session):
        while True:
            async for r in session.receive():
                sc = r.server_content
                if r.data:
                    if self.t_you_done is not None:
                        ms = (time.time() - self.t_you_done) * 1000
                        if self.args.timing:
                            print(f"\r\033[K  (answered in {ms:.0f} ms)")
                        self.t_you_done = None
                    self.speaker.play(r.data)
                if sc is None:
                    continue
                if sc.input_transcription and sc.input_transcription.text:
                    self.you_line += sc.input_transcription.text
                    print(f"\r\033[K你 / you: {self.you_line.strip()}", end="", flush=True)
                    self.t_you_done = time.time()
                if sc.output_transcription and sc.output_transcription.text:
                    self._flush()
                    self.buddy_line += sc.output_transcription.text
                if sc.interrupted:
                    self.speaker.stop_now()
                    if self.buddy_line.strip():
                        print(f"TalkBuddy: {self.buddy_line.strip()} …")
                        self._log("TalkBuddy", self.buddy_line + "…")
                        self.buddy_line = ""
                if sc.turn_complete:
                    self._flush()
                    if self.buddy_line.strip():
                        print(f"TalkBuddy: {self.buddy_line.strip()}")
                        self._log("TalkBuddy", self.buddy_line)
                    self.buddy_line = ""

    async def run(self):
        client = genai.Client(api_key=get_key())
        system = persona()
        self.loop = asyncio.get_running_loop()
        self.mic_q = asyncio.Queue()
        models = [self.args.model] if self.args.model else MODELS
        last_err = None
        for model in models:
            for cfg in configs(self.args.voice, system):
                try:
                    self.speaker = Speaker()
                    async with client.aio.live.connect(model=model, config=cfg) as session:
                        print(f"Connected ({model}, voice {self.args.voice}). Just start talking!  Ctrl+C to quit.")
                        if not self.args.headphones:
                            print("Tip: with headphones (python main.py --headphones) you can cut in any time.")
                        print()
                        with sd.RawInputStream(samplerate=IN_RATE, channels=1, dtype="int16", blocksize=BLOCK,
                                               latency="low", callback=self._mic_cb), self.speaker.stream:
                            await asyncio.gather(self.send_mic(session), self.receive(session))
                        return
                except (KeyboardInterrupt, asyncio.CancelledError):
                    raise
                except Exception as e:
                    last_err = e
                    msg = str(e)
                    if "API key" in msg or "API_KEY" in msg or "PERMISSION_DENIED" in msg:
                        if os.path.exists(KEY_FILE):
                            os.remove(KEY_FILE)
                        sys.exit("Google didn't accept that API key. Run again and paste a new one.")
                    if "quota" in msg.lower() or "RESOURCE_EXHAUSTED" in msg:
                        sys.exit("You've used today's free amount. It resets daily; nothing is charged.")
                    continue
        print("Couldn't start a voice session:", last_err)
        print("Check your internet, or try:  python main.py --model gemini-2.5-flash-native-audio-preview-12-2025")


def main():
    ap = argparse.ArgumentParser(description="TalkBuddy: talk about anything.")
    ap.add_argument("--headphones", action="store_true", help="you're wearing headphones: interrupt any time")
    ap.add_argument("--voice", default=VOICE, help="voice name, e.g. Leda, Kore, Aoede, Zephyr, Puck")
    ap.add_argument("--model", default=None, help="use one specific Gemini Live model")
    ap.add_argument("--timing", action="store_true", help="show how fast each answer starts")
    args = ap.parse_args()
    try:
        asyncio.run(Chat(args).run())
    except KeyboardInterrupt:
        print("\n拜拜～ Talk soon!")


if __name__ == "__main__":
    main()
