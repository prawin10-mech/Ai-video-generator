# How to write an episode

Copy the newest file in `episodes/`, save it as `day_NNN.py`, change it, then check it with `--stills` before the full render.

## Shape
- 30 to 38 seconds in total, 6 or 7 scenes, each 4 to 7 seconds. A 1.7 second "DAY N+1 TOMORROW" card is added by itself.
- **First scene is the hook.** Something must already be wrong in the first 2 seconds. The "DAY N" title covers the first 3 seconds, so start captions at 3.1 or later there.
- Middle: one clear goal, one setback, one real survival tip.
- **Last scene is a cliffhanger** that `story.md` picks up the next day.
- Do not use the same opening beat, or the same order of beats, two days in a row.

## Captions
- `caps=[(start, end, "text")]`, in seconds inside the scene. Put `*stars*` around the words to show in amber.
- At most 8 words each, plain English, first person, on screen for 1.6 seconds or more. No overlaps.
- **Tips must be true and safe.** Use well-known advice: boil water at a rolling boil for 1 minute (3 minutes above 2,000 m), insulate yourself from the ground, stay dry, stay near a wreck to be found, three of anything is a distress signal, make yourself big and never run from wolves. Check anything else on the web before using it. No foraging or mushroom advice, no medical dosing, nothing that would hurt someone who copied it.
- No gore, no dead bodies, no self-harm, no real people or real crashes.

## Scene options
Every scene: `beat`, `len`, `caps`, `light` ("day", "dusk", "night", "storm", or a blend like `("dusk", "night", 0.2, 0.6)`), `weather` ("snow", "blizzard", "rain"), `clock`, `temp`, `sfx=[(second, name, volume)]`, `mood` ("lonely", "tense", "hope"), `torch=1.0` (head torch), `look=dict(aurora=.8, exposure=1.5, wet=.8)`.

| Beat | Options |
|---|---|
| `wake` | `z`, `yaw=(from, to)`, `pitch=(from, to)`. Eyes open, head lifts |
| `walk` | `z=(from, to)`, `mode` walk / run / creep, `item` radio / wood / spear / torch, `yaw`, `pitch`, `side`. About 0.9 m/s walking, 2.8 running, 0.5 creeping |
| `strike` | `hits=(1.2, 2.6, 4.2)`, `catches=True`. Sparks, then fire. Needs prop "pit" |
| `campfire` | `size`, `lift=(0, 25)` to look up, `warm=False` for no hands. Needs "pit" |
| `watch` | `who` eyes / wolf, `n`, `near=(from, to)` in meters, `item`, `fire=False` with `pos=(side, z)` for a place away from camp |
| `sky` | `z`, `pitch=(6, 38)`, `fire=True` to look up from camp |
| `shelter` | `close=True` to fall asleep. Needs "leanto" |
| `stream` | `drink=True`. The world needs `stream=<z>`, with nothing else placed within 6 m of it |

Sounds: howl, growl, twig, heart, breath, static, owl, boom, riser, splash, strike, ignite. Steps, fire, wind, rain and heartbeat are added by themselves.

World: `seed` (a new number is a new forest), `trees` pine / autumn / bare / mixed, `snow` 0 to 1 (0.75 is deep), `stream`. The trail runs along z from 0 to 90 and the camp is at z=40. Trees can stand close to the camera, so look at the stills and move `z` or change `seed` if one blocks the view.
Props: `"pit"`, `"leanto"`, `("plane", side, z)`.

## New things
At most one small new prop or beat a day, and only if the story needs it. Add it to `geo.py` or `beats.py` in the same style, keep every old option working, and check it with `--stills`. Do not change `render.c` unless something is broken.
