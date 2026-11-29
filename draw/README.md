# Draw

Draw something in the air with your finger and it comes alive as a puffy 3D thing:

- **Draw a fish** and it swims around the screen, wagging its tail.
- **Draw a flower** (a shape with petals) and a stem grows up from the bottom and it blooms.
- **Draw any other closed shape** and it becomes a squishy 3D blob that falls, bounces and rolls.
- **Draw an open line** and it becomes a bouncy noodle.

Your camera is the background, with your beauty filter on.

## Gestures

| Do this | What happens |
|---|---|
| ☝️ **Point your index finger** (other fingers curled) | Draw a glowing line |
| Lower your finger (or open your hand) | Finish the drawing: it pops to life |
| 🤏 **Pinch** (thumb + index) on something | Grab it and move it |
| Swing and let go of the pinch | Throw it |
| Pinch the **same thing with both hands** and pull apart | Stretch it (twist your hands to turn it) |
| Pinch a flower | Pluck it (then it falls and bounces) |

Close your shape (end near where you started) for a fish, flower or blob. Long, stretched shapes or shapes with a crossed tail become fish; shapes with 4+ bumps become flowers.

## Keys

**C** clear · **Z** undo · **P** screenshot (saved in `screenshots/`) · **E** beauty filter on/off · **V** switch camera · **H** help · **F** fullscreen · **Q** quit

## Run it

```bash
cd draw
conda activate xmas
pip install -r requirements.txt
python main.py
```

## How it works

- MediaPipe tracks your hands (and face, for the filter) in a background thread, with the same light correction as the fog window, so it works in dim, bright or neon light.
- `shapes.py` guesses what you drew from the line's shape: is it closed, how stretched is it, does it cross itself (a fish tail), how many bumps go around it (petals).
- The 3D look: the filled drawing is "inflated" like a balloon (a height map from the distance to its edge), then lit with a soft light, shiny highlights and a rim glow. Your drawn line stays on top as an outline.
- Fish tails swish by bending the picture with a wave that grows toward the tail. Blobs and noodles have gravity, bounces with squash-and-stretch, rolling, and bump into each other.
- Uses the beauty filter and fonts from `../christmas-fog-window/`.
