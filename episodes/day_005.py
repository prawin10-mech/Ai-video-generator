# Wreck: the nose lies at side 1, z 13.5 and the wing reaches over the trail at z 11 to 12.
MEN = ((2.2, 18.6), (.7, 19.6))
CASE = (-.45, 11.75, 196)
EPISODE = dict(
    day=5,
    title="The Case",
    next="5 days left",
    summary="Mara goes back to the wreck in fresh boot prints, stepping only where the men stepped. She remembers that Eli loaded the last bag himself and sent her for coffee. Every mail sack is cut open. She stuffs crumpled catalog pages into her coat to stay warm and counts five, halfway. The men come back and she hides under the wing. They have not found it, so now they think the pilot has it. Under the wing, where nobody looked, is a small locked case. The tag says it was packed by Mara.",
    world=dict(seed=1, trees="pine", snow=.75, stream=72.),
    props=["pit", "leanto", ("plane", 1.0, 13.5)],
    extra=lambda W, G: [G.tracks(W, 38, 15.6, -.45, .3, .60), G.tracks(W, 38.3, 15.2, .42, -.1, .64, 8),
                        G.mail(W, ((-.95, 14.5, 1.), (.35, 15.0, .85), (-1.7, 13.2, 1.1)), 110)],
    scenes=[
        dict(beat="walk", len=6, z=(35, 30.4), yaw=(180, 180), pitch=(-30, -20), light="day", clock="13:20", temp="-15°C", mood="tense", late_title=True,
             vo=[(.1, "These footprints are *new*. The storm wiped out all the old ones. So I step where *they* stepped.", "whisper")], sfx=[(.0, "boom", .7)]),
        dict(beat="walk", len=9.5, z=(27.5, 20.5), yaw=(180, 180), pitch=(-12, -3), light="day", clock="13:41", temp="-15°C", mood="tense",
             vo=[(.2, "What was on my plane? Eleven bags of mail, Junie. I loaded ten. Then *Eli* said, go get a coffee. I'll do the last one.")]),
        dict(beat="stand", len=7.5, pos=(-.5, 17.6), yaw=(186, 176), pitch=(-14, -8), light="day", clock="13:48", temp="-15°C",
             vo=[(.4, "Oh, no. They cut every bag open. Look at it, baby. Somebody's birthday cards, all over the *snow*.")]),
        dict(beat="stand", len=10, pos=(-.6, 16.2), yaw=(178, 182), pitch=(-24, -22), item="paper", light="day", clock="13:55", temp="-15°C", mood="hope",
             vo=[(.3, "Old trick. Dry paper, crumpled up, inside your coat. It holds the warm air in. Not the letters. Just the *catalogs*."), (7.4, "I'm wearing forty pages of garden furniture.")]),
        dict(beat="stand", len=9, pos=(-.6, 16.2), yaw=(182, 178), pitch=(-13, -16), item="drawing", light=("day", "dusk", .3, .4), clock="14:02", temp="-15°C", mood="hope",
             vo=[(.5, "Your picture goes in first, though. Closest to me. One. Two. Three. Four. This is… *five*. We're halfway, baby.", "tender")]),
        dict(beat="stand", len=5, pos=(-.55, 15.8), yaw=(150, 4), pitch=(-8, -2), when=(.12, .5), light=("day", "dusk", .5, .6), clock="14:06", temp="-16°C", mood="tense",
             vo=[(.9, "That's their motor. They're coming *back*. Hide. Hide!", "scared")], sfx=[(.0, "engine", 1.2), (.7, "heart"), (1.6, "heart")]),
        dict(beat="hide", len=9.5, cover=False, pos=(-.1, 10.5), men=MEN, at=(3.2, 15.5), yaw=(-2, -7), height=(.75, .62), pitch=(4, 3), fov=(62, 48), turn=6.2, light=("day", "dusk", .7, .8), clock="14:09", temp="-16°C", mood="tense",
             vo=[(.6, "It's not in the bags.", "man"), (2.8, "Then the *pilot* has it. Find her.", "man2"), (6.4, "So now… they *are* looking for me.", "whisper")], sfx=[(.0, "motor", .5), (5.6, "heart"), (6.5, "heart"), (7.4, "heart", 1.2)]),
        dict(beat="stand", len=7.5, pos=(-.35, 13.3), height=(.75, .62), yaw=(60, 174), pitch=(3, -20), fov=(70, 52), when=(.25, .62), found=CASE, light="dusk", clock="14:31", temp="-17°C", mood="tense",
             vo=[(.5, "Gone. Wait. They looked inside *everything*. Nobody looked under the wing.", "whisper")], sfx=[(.0, "leaves", .8)]),
        dict(beat="stand", len=10, pos=(-.4, 14.2), yaw=(178, 181), pitch=(-12, -13), fov=(78, 58), when=(.2, .72), item="case", light="dusk", look=dict(exposure=1.35), clock="14:34", temp="-17°C", mood="tense",
             vo=[(.5, "It's locked. I've never seen it before. And there's a tag. It says, packed by…"), (7.0, "That's *my* name.", "whisper")], sfx=[(6.2, "riser", .7), (8.6, "boom", 1.)]),
    ],
)
