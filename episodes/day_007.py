# The old camp is at z 40, the stream at z 72. The log lies a few steps to the right of where the scarf was.
LOG = ((4.3, 69.5), (2.6, 77.8))
MEN = ((5.6, 68.3), (7.1, 67.9))
NIGHT = dict(exposure=2.1, aurora=.35)
EPISODE = dict(
    day=7,
    title="Tomas",
    next="3 days left",
    summary="The radio talks and the man with the lantern breathes out at the same moment. He is the voice. His name is Tomas, and he told her not to light a fire. The two men heard his shot and are coming, so she follows a stranger into the woods. The safe way over the stream is an icy log. He kicks it to be sure it is not rotten, and she does not walk it, she sits astride and scoots, pushing the case ahead. Halfway the lamp goes out. In the dark she counts seven, the birthday she will not miss. Tomas pushes the log into the water, so the men cannot follow and she cannot go back. Eli is alive, but he only asks one thing: did she open it?",
    world=dict(seed=1, trees="pine", snow=.75, stream=72.),
    props=["pit", "leanto", ("plane", 1.0, 13.5)],
    extra=lambda W, G: [G.tracks(W, 47.5, 64, -.35, .2, .60), G.tracks(W, 47.8, 64, .30, .2, .66, 8)],
    scenes=[
        dict(beat="watch", len=8, who="figure", n=1, side=.1, there=True, near=(5.6, 4.2), lamp_on=-1, tomas=True, puff=(.5, 3.3, 5.6), pos=(0, 46.), height=1.55, fire=False, light="night", look=NIGHT, clock="17:45", temp="-21°C", mood="tense", late_title=True,
             vo=[(.1, "When the radio talks… *his* breath moves.", "whisper"), (3.1, "Put it… down… Mara.", "radio"), (5.4, "I'm right *here*.", "tomas")], sfx=[(.0, "boom", .9), (2.9, "static", .9)]),
        dict(beat="watch", len=9.5, who="figure", n=1, side=.1, there=True, near=(2.9, 2.5), lamp_on=-1, tomas=True, puff=(.4, 2.6, 7.0), pos=(0, 46.), height=1.55, fire=False, light="night", look=NIGHT, clock="17:46", temp="-21°C", mood="tense",
             vo=[(.4, "My name is Tomas. I said, no fire. You lit *three*.", "tomas"), (4.4, "I was *cold*, Tomas."), (6.6, "They heard my shot. Come. Now.", "tomas")], sfx=[(5.6, "engine", 1.2)]),
        dict(beat="walk", len=7.5, z=(50, 57), pitch=(-5, -3), man=dict(path=((.15, 52.9), (.1, 60.2))), light="night", look=NIGHT, clock="17:52", temp="-21°C", mood="tense",
             vo=[(.3, "Junie, you never, ever follow a stranger into the woods. So I need you to close your *eyes* for this part.")]),
        dict(beat="stand", len=8.5, pos=(1.7, 67.5), yaw=(36, 30), pitch=(-9, -13), bridge=LOG, man=dict(path=((5.5, 70.4), (5.5, 70.4)), face=-110), water=.7, light="night", look=NIGHT, clock="18:20", temp="-22°C", mood="tense",
             vo=[(.3, "That's the way over? It's a log, baby. With ice on it. He kicks it first. Hard. It isn't *rotten*. That's the good news.")]),
        dict(beat="log", len=9.5, bridge=LOG, span=(.16, .46), man=dict(path=((2.4, 79.2), (2.4, 79.2))), water=.9, light="night", look=NIGHT, clock="18:24", temp="-22°C", mood="hope",
             vo=[(.3, "If it's slick, you don't walk it. You sit. One leg each side, and you *scoot*. Like you on the stairs, when you were two.")]),
        dict(beat="log", len=11, bridge=LOG, span=(.46, .84), pitch=(-20, -14), man=dict(path=((2.4, 79.2), (2.4, 79.2)), off=1.9), water=.9, light="night", look=dict(exposure=2.4, aurora=.9), clock="18:26", temp="-22°C", mood="hope",
             vo=[(.4, "Lamp out. They're close.", "tomas"), (2.6, "One. Two. Three. Four. Five. Six. *Seven*. That's your next one, baby. I'm not missing seven.", "tender")], sfx=[(.0, "motor", 1.)]),
        dict(beat="stand", len=8.5, pos=(-.65, 80.6), yaw=(136, 160), when=(.1, .45), pitch=(-9, -9), bridge=LOG, drop=2.6, man=dict(path=((3.4, 78.4), (3.4, 78.4)), face=-110), water=.9, light="night", look=NIGHT, clock="18:31", temp="-22°C", mood="tense",
             vo=[(.3, "He puts his shoulder to the log."), (3.9, "And there goes our bridge. Now they can't follow. And I can't go *back*.", "whisper")], sfx=[(2.6, "splash", 1.5), (2.6, "boom", .5)]),
        dict(beat="hide", len=7, cover=False, pos=(1.5, 79.6), yaw=(160, 157), height=(1.1, .9), pitch=(0, 0), fov=(58, 46), men=MEN, at=(6.4, 70.), turn=4.6, water=.7, light="night", look=NIGHT, clock="18:40", temp="-22°C", mood="tense",
             vo=[(.5, "Her tracks stop at the water.", "man"), (3.2, "Two sets. So now she has *help*.", "man2")], sfx=[(4.8, "heart"), (5.6, "heart"), (6.3, "heart", 1.2)]),
        dict(beat="stand", len=11.5, pos=(0, 83.), yaw=(0, 0), pitch=(-3, -15), fov=(70, 68), when=(.72, .92), torch=.018, item="tag", item_in=7.4, glim=(-3.6, 112, 6.5, 99), man=dict(path=((.25, 85.9), (.25, 85.9))), light="night", look=NIGHT, clock="19:15", temp="-23°C", mood="tense",
             vo=[(.4, "Your friend is *alive*.", "tomas"), (2.4, "Eli? Is he okay? Did he ask for me?"), (5.8, "He asks one thing. All night.", "tomas"), (8.6, "Did she *open* it?", "tomas")], sfx=[(7.6, "riser", .7), (10.3, "boom", 1.)]),
    ],
)
