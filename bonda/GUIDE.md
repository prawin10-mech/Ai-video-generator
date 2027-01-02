# How to write an episode

Copy the newest file in `episodes/`, save it as `ep_NNN.py`, change it, check it with `--stills`, then render.

## What makes it funny
- **One small home problem that every Telugu family knows.** Missing food, marks, guests, remote, current gone, diet, phone, bargaining. The viewer should think "మా ఇంట్లో కూడా ఇంతే" and send it to somebody.
- **Second 0:** somebody is already shouting, shocked or caught. The first line starts within 0.3 s and names the problem. No greeting, no empty picture.
- **Shape:** problem (0-5 s), bad excuse (5-12), Bonda makes it worse (12-22), it grows (22-32), Amma's one line turns everything around (32-40), last surprise that hits the person who thought he was safe (40-50). Then Bonda says goodbye (added by itself).
- A laugh every 5 to 7 seconds. Most lines 3 to 8 words. The funny word comes **last** in the line.
- Leave a short silence before or after a punch line (`tail=.5`, `music="none"`). A frozen face is often funnier than a line.
- Bonda looks into the camera for his best line. That is his thing.
- Plan one twist the viewer does not see coming. Bring back something from the start at the end.
- 40 to 55 seconds, 13 to 18 shots. Few shots longer than 4 s.
- Change the pattern: not the same opening person, room, problem or last joke as in the last three episodes.

## Telugu
- Everyday spoken Telugu, as in a home in Andhra or Telangana. Never bookish, never translated from English. Say each line aloud in your head: would an amma really say this?
- **Telugu letters only**, also for English words: ఫోన్, టీవీ, రిమోట్, వైఫై, హోమ్ వర్క్. Numbers as words. The program stops on any other letter. Allowed signs: `. , ! ?` and `...` for a pause.
- Check spelling twice. The captions show exactly what you write.
- `*stars*` colour the one or two key words of a line.
- Say "నాన్నా", "అమ్మా", "బుజ్జీ" when calling somebody.

## Never
Real people, politicians, film stars, film dialogues, film songs or known characters. Caste, religion, region, body-shaming of women, skin colour, drunkenness, or a wife or child being hit. No dangerous thing a child could copy (medicine, fire, electricity, climbing). A thrown chappal may miss. Everything must be fine to watch with grandmother and children.

## The file
`EPISODE = dict(number, title, shots=[...])`, title in Telugu with at most 16 letters. `bye="..."` changes Bonda's goodbye line, best with a small link to today's story.

People, their positions and things stay from shot to shot until you change them. A person set to `None` leaves. `clear=True` empties the room.

| In a shot | Meaning |
|---|---|
| `room` | `"kitchen"` or `"hall"` (sofa, plant, bathroom door at right) |
| `light` | `"morning"`, `"evening"`, `"night"` |
| `cam` | `"wide"`, `"close nanna"`, `"big bujji"` (face only), `"low amma"` (from below, powerful), `"body nanna"`, `"follow bonda"`, `"two nanna bonda"`, `("at", (x, y, z), distance)` for a thing, `("free", camera, look_at, fov)` |
| `say` | `[("who", "line", dict(wait=.3, speed=1.1, loud=1.1))]`. `"off:bonda"` = heard from behind a door, `"tel:uncle"` = heard from a phone |
| `people` | `dict(nanna=dict(pos=(x, y, z), yaw=0, mood=..., arms=..., look=..., hold="phone", hold2=..., hop=[times], shake=1))` |
| `things` | `dict(anyname=("pot", (x, y, z), yaw))`, `None` removes it |
| `sfx` | `[(time, "name", volume)]` |
| `emote` | `[(time, "!?", (x, y))]` big comic word, place from 0 to 1. Keep it off the faces |
| `punch` | `[time]` quick zoom on a shock |
| `music` | `"fun"`, `"sneaky"`, `"sweet"`, `"tense"`, `"none"`; stays until changed |
| `lead`, `tail`, `len` | silence before the first line, after the last line, shortest length |
| `cap` | height of the captions, `.735` if left out. Use `.17` when something happens at the bottom |

**Times** are seconds in the shot, or `"L0"` (line 0 starts), `"E0"` (line 0 ends), `"L1+.4"`, `"E0-.2"`.
**Anything about a person can change during a shot:** `mood=[(0, "happy"), ("E0", "shock")]`, `pos=[(0, (-1.6, 0, 1)), (.7, (-.2, 0, 1))]` (they walk by themselves), `arms=[...]`, `hold=[...]`.

- Moods: neutral, happy, angry, shock, sad, smug, scared, lazy, pain, sly.
- Arms: down, hips, shrug, point, pointl, up, belly, head, fold, chin, pot, wave, namaste, run, scold, ear (phone at the ear).
- `look`: a person's name, `"cam"`, or `(x, y)` from -1 to 1. If left out, they look at whoever is talking.
- `rice=True` puts food crumbs at the corner of a person's mouth. Set it back to `False` afterwards.
- Things: phone, tiffin, chappal, paper, remote, remote_flat (lying down, buttons up), spoon, ladoo, ladoo_box, broom, gift, cup, pot, pot_lid, idli, biryani, empty, bag, fishbone, note (money), router (the Wi-Fi box, unplugged), clock (at twelve) and clock_before (five to twelve; in the kitchen they hang at `(-.02, 2.32, 2.06)`).
- Sounds: boing, whoosh, pop, ding, scratch, sting (dun dun dun), badum (joke drum), burp, gurgle, thud, slam, knock, run, crickets, wah (sad trumpet), meow, slap, phone, tada, flush, blip.

**Places.** x is left to right, z is away from the camera, y is up. The kitchen table is at x -.75 to .75, z -.15 to .63, its top at y .65 (`T`). People stand behind it at z .84 to 1.3 with at least .5 m between them. Bonda sits on the table at `(-.40, T, .14)`. In the wide view, x runs from about -.75 to .95 at z 1. In the hall, keep people at z .6 to 1.3; the bathroom door is at x .62, z 2.0.

## New things
Up to one new prop, sound, pose or room a day if the story is better for it. Add it to `house.py` (`thing`), `sound.py` (`SFX`) or `chars.py` (`ARMS`, `MOODS`) in the same style, keep every old option working, add it to the lists above. Do not change `render.c` or the voices.

## Every episode, in this order
1. Read `family.md` and the last three episode files.
2. Write three different ideas in two lines each. Choose the one a viewer would most likely send to family. Write the lines, then cut every line that is neither a joke nor needed for one.
3. Write `episodes/ep_NNN.py`.
4. `python3 make_episode.py N --stills --at .15`, then `--at .5` and `--at .85`. Look at all three. Fix covered faces, people on top of each other, words over faces, empty pictures, wrong Telugu.
5. `python3 make_episode.py N` in the background with a log file. It takes about 45 minutes on 2 cores. Finished shots are kept, so if it stops, run it again.
6. Take ten frames from the finished file and look at them. Check that it has sound and that the length is 35 to 65 s.
7. Update `family.md`: one or two sentences in "So far", remove the used idea, keep at least ten in "Next ideas".
8. Commit the episode file, `family.md` and any new code. Videos and the voice model are never committed.
