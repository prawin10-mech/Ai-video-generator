# How to write an episode

Copy the newest file in `episodes/`, save it as `day_NNN.py`, change it, then check it with `--stills` before the full render.

## Shape
- **70 to 85 seconds**, 8 to 10 scenes. An end card with the next day and the days left is added by itself.
- **First second:** a voice line, a sound or a striking picture must land before 1.0 s. Never open on black or an empty view. If the opening beat is `wake`, start `vo` at 0.3 or earlier and use `late_title=True` so the title does not cover the hook.
- **First 10 seconds:** something is already wrong, and yesterday's question gets its answer.
- Write at least one moment a viewer would send to a friend: a line or an image that works even without the rest of the episode.
- **Middle:** one goal, one setback, one true survival tip shown by doing it, one quiet moment about Junie with the day's count.
- **Last scene:** a new question people will want answered. End on an image, not an explanation.
- Do not use the same opening beat, or the same order of beats, two days in a row.
- Keep `story.md` consistent. Give away at most one secret a day.

## The voice
- `vo=[(start, "What she says")]`, seconds inside the scene. A third part sets how it is said: `"tender"` (slow, close, for Junie), `"scared"` (quicker), `"whisper"` (someone is near), or `"radio"` for the voice on the radio, as in `(3.4, "Mara… put… the fire… out.", "radio")`. Vary them. Breaths and a faint shiver are added by themselves. New people need a line in `CAST` in `make_episode.py`; use a different voice from the list below.
- Captions are made from the voice and follow it word by word, so do not write `caps` as well. Put `*stars*` around one important word now and then.
- Scenes get longer by themselves if the line needs it. Leave 1 to 2 seconds of silence in most scenes: quiet is where people feel something.
- Write how a tired, frightened, loving person talks. Short sentences. Contractions. Concrete details (a pocket, pancakes, a Tuesday), never "I felt sad". No speeches.
- One line of 8 to 25 words sounds more natural than several tiny ones. Use … for a pause and a full stop for a breath. Write numbers as words.
- If the program says it does not know a word, add its sounds to `voice/names.json`, in the same style as the ones there, or put it in the line as `{word|sounds}`.
- Voices: Mara `af_heart`, radio `am_michael`. Free to use: `am_fenrir`, `am_puck`, `bm_george`, `bf_emma`, `af_bella`, `af_nicole` (whisper).
- **Tips must be true and safe.** Use well-known advice: boil water at a rolling boil for 1 minute (3 minutes above 2,000 m), insulate yourself from the ground, stay dry, stay near a wreck to be found, three of anything is a distress signal, make yourself big and never run from wolves. Check anything else on the web before using it. No foraging or mushroom advice, no medical dosing, nothing that would hurt someone who copied it.
- No gore, no dead bodies, no self-harm, no real people or real crashes. A child is only ever heard about, never in danger.

## Scene options
Every scene: `beat`, `len`, `vo`, `light` ("day", "dusk", "night", "storm", or a blend like `("dusk", "night", 0.2, 0.6)`), `weather` ("snow", "blizzard", "rain"), `clock`, `temp`, `sfx=[(second, name, volume)]`, `mood` ("lonely", "tense", "hope"), `torch=1.0` (head torch), `look=dict(aurora=.8, exposure=1.5, wet=.8)`.

| Beat | Options |
|---|---|
| `wake` | `z`, `yaw=(from, to)`, `pitch=(from, to)`. Eyes open, head lifts |
| `walk` | `z=(from, to)`, `mode` walk / run / creep, `item` radio / wood / spear / torch / drawing / recorder, `yaw`, `pitch`, `side`. About 0.9 m/s walking, 2.8 running, 0.5 creeping |
| `stand` | `pos=(side, z)`, `yaw=(from, to)`, `pitch=(from, to)`, `height`, `when=(.3, .7)` for when the head turns, `item`, `item_in` seconds before the item comes up |
| `strike` | `hits=(1.2, 2.6, 4.2)`, `catches=True`. Sparks, then fire. Needs prop "pit" |
| `campfire` | `size`, `lift=(0, 25)` to look up, `warm=False` for no hands, `item` to hold something instead. Needs "pit" |
| `watch` | `who` eyes / wolf / figure (a person in a hooded coat, use `n=1`, `side`), `n`, `near=(from, to)` in meters, `item`, `fire=False` with `pos=(side, z)` for a place away from camp |
| `sky` | `z`, `pitch=(6, 38)`, `fire=True` to look up from camp |
| `shelter` | `close=True` to fall asleep. Needs "leanto" |
| `stream` | `drink=True`. The world needs `stream=<z>`, with nothing else placed within 6 m of it |
| `hide` | `pos`, `yaw`, `fov`, `men=((x, z), (x, z))` measured from the camp in x, `turn` second when the first man looks her way. Behind cut branches |
| `boil` | `pos=(side, z)`, `pitch`, `item`. A small fire away from camp with a cup of water at a rolling boil. Put `G.firepit()` there with `extra` |
| `dig` | `pos`, `depth=(from, to)`. Kneel at a snowdrift and dig into it with the blue cup |
| `den` | `pos`, `eye=(up, forward)`, `pitch`, `item`, `poke` second when a stick breaks the air hole through the roof, `shut=True` hole snowed over, `star=True`, `wake=True`. Inside a room in the snow. Set the light with `look` as on Day 4. Never a fire inside, and the hole stays open |

Also: `item="paper"` stuffs crumpled pages into her coat, `item="case"` holds the case and turns it round to the tag at 3.4 to 4.9 s, `found=(side, z, yaw)` in any scene puts the case half buried in the snow. `hide` can take `cover=False` (no branches) and `at=(x, z)` (what the men look at). `G.mail(W, spots)` in `extra` is cut mail sacks and letters.

Also: `item="chocolate"`, `item="mug"`, `glim=(side, z, up, off)` in `stand` is a far lamp that goes out, `scarf=((x, z, up), (x, z, up))` in any scene ties Eli's scarf between two points, `water=.5` adds the sound of the stream. A third voice style in `CAST`, "away", is a stranger some way off (`man`, `man2`).

Also: `item="tag"` is the case with the tag already facing her, `item="arms"` is both arms raised to look big. `watch` can take `back=True` (look the other way down the trail), `there=True` (they stand there from the start), `item_in`, `leave` (the second wolves bolt or the figure walks off) and `lamp_on` (the second the figure's lantern lights). Sound: shot (one far rifle shot with echo).

Also: `log` is a beat: sit astride a log over the stream and scoot, pushing the case ahead (`bridge`, `span=(from, to)` along the log from 0 to 1, `pitch`, `item=None` for no case). In any scene: `bridge=((side, z), (side, z))` lays the log over the stream, with `drop=` the second it is pushed in, and `man=dict(path=((side, z), (side, z)), off=, face=)` is Tomas with his lantern, standing or walking (`off`: the second the lamp goes out, `face`: degrees, left out he looks at her). `watch` with `who="figure"` can take `tomas=True` (his face shows) and `puff=(seconds)` for his breath. Voice `"tomas"` is a man close by.

Snow blowing over the ground, mist, snow falling off branches, powder from steps, breath, ash, smoke and swaying trees are added by themselves. `look=dict(wind=2.0)` makes the trees move more.

Sounds: motor (close, then switched off), leaves (motor driving away), bubbles, engine, howl, growl, twig, heart, breath, static, owl, boom, riser, splash, strike, ignite. Steps, fire, wind, rain and heartbeat are added by themselves.

World: `seed` (a new number is a new forest), `trees` pine / autumn / bare / mixed, `snow` 0 to 1 (0.75 is deep), `stream`. The trail runs along z from 0 to 90 and the camp is at z=40. The maker stops if the camera would touch a tree. If a tree blocks the view in the stills, move `z` or change `seed`.
Boot prints: `extra=lambda W, G: [G.tracks(W, z_from, z_to, side, drift)]`.
Props: `"pit"`, `"leanto"`, `("plane", side, z)`.

## New things
At most one small new prop or beat a day, and only if the story needs it. Add it to `geo.py` or `beats.py` in the same style, keep every old option working, and check it with `--stills`. Do not change `render.c` unless something is broken.

## Every episode, in this order
1. Read `story.md` and the last two episode files.
2. Write `episodes/day_NNN.py`.
3. `python3 make_episode.py N --stills --at .15`, then `--at .85`. Look at both pictures. Fix anything blocked, too dark, empty or hard to read.
4. `python3 make_episode.py N` in the background with a log file. It takes about 90 to 120 minutes on 2 cores. Finished scenes are kept, so if it stops, run it again. No need to clear `work/` or `out/`: old files are ignored.
5. Take a few frames from the finished file and look at them.
6. Update `story.md`: move the day into "So far" in two sentences, and keep at least five ideas in "Next ideas".
7. Commit the episode file and `story.md`. Videos are never committed.
