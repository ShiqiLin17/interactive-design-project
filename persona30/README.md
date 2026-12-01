# Persona 30

A see-through checklist that lives on your Mac desktop for a 30-day change, in three 10-day phases.

- **Day 7 / 30** and your current phase at the top; the 3-part bar shows how far through the 30 days you are.
- **Each phase has its own checklist.** Tick things off every day; each new day starts fresh. When a new phase starts, it begins with the last phase's list so you can level it up.
- **The 10 dots** are the days of this phase. They fill up as you finish each day's list (half-full = half done). Click a past dot to fix a day you forgot to tick.
- **🔥 streak** counts days in a row where you finished everything.

## Using it

| Do this | What happens |
|---|---|
| Type in the box + **Enter** | Add a habit to this phase |
| Click a habit | Tick / untick it for today |
| **Right-click a habit** | Rename, delete, move up/down |
| **Double-click the phase name** | Rename the phase |
| Drag it | Move it anywhere (it remembers) |
| **Right-click the widget** | Always on top, more/less see-through, restart the 30 days, quit |

## Install (one time)

Open a new Terminal window:

```bash
cd ~/interactive-design-project
git pull
cd persona30
conda activate xmas
python -m pip install -r requirements.txt
python install.py
```

That's it: it appears on your desktop and starts by itself every time you log in. You can close Terminal. No Dock icon; it just sits there like a widget.

- Try it without installing: `python widget.py`
- Remove it: `python install.py --uninstall` (your checklist is kept)
- Your data lives in `~/Library/Application Support/Persona30/data.json`.
