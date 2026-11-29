# TalkBuddy

A voice friend you can talk to about anything, like a phone call with Doubao. Talk in Chinese or English (or mix them). It answers out loud right away, and you can cut in while it's talking. It's meant to keep you company and listen, not to lecture.

**Free:** it uses Google's Gemini Live API free tier. Get a key at [aistudio.google.com](https://aistudio.google.com) → **Get API key**. Don't add a payment method, so you can never be charged. The free tier has a daily limit; if you hit it, it just stops until the next day.

## Run it

```bash
cd talkbuddy
conda activate xmas
python -m pip install -r requirements.txt
python main.py
```

The first time, it asks for your API key (paste it; it's hidden) and saves it only on your Mac in `talkbuddy/.gemini_key`. The Mac will also ask to let Terminal use the microphone: click **Allow**.

Then just start talking. What you both say shows up in the terminal as subtitles. **Ctrl+C** to quit.

| Command | What it does |
|---|---|
| `python main.py` | Laptop speakers. It ignores its own voice from the speakers; talk a bit louder to interrupt it. |
| `python main.py --headphones` | With headphones: the most natural. Interrupt any time. |
| `python main.py --voice Kore` | Try another voice: Leda (default), Kore, Aoede, Zephyr, Puck, Charon, Fenrir … |
| `python main.py --timing` | Shows how many milliseconds each answer takes to start. |

## Make it yours

- **`persona.txt`** (created on first run) is who TalkBuddy is: its personality, how it talks, what it cares about. Edit it in any text editor; changes apply next time you start it.
- **`history/`** keeps your chats as text files, only on your Mac. TalkBuddy reads the last few so it remembers what you talked about. Delete the folder to make it forget.

## Why it's fast

- It's a speech-to-speech model: your voice goes straight in and its voice comes straight out. There's no separate speech-to-text → chat → text-to-speech chain, and no "thinking" step.
- The microphone streams in 20 ms pieces and the reply starts playing as the first audio arrives.
- It decides you've finished talking after about a third of a second of silence.

## Privacy

On the free tier, Google may use your conversations to improve its products. Keep that in mind for very personal topics.
