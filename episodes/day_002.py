from beats import firelight
from geo import CAMP

PIT = tuple(float(v) for v in CAMP)
SMOKE = dict(pos=(PIT[0], .6, PIT[2]), n=340, thick=1.3, rise=2.6, dark=.35, spread=.9, drift=2.2)      # the camp fire, seen from outside
EPISODE = dict(
    day=2,
    title="The Choice",
    next="8 days left",
    summary="The hooded figure turns and walks away without a word. Mara keeps the fire burning against the voice's warning. She makes a thick bed of spruce boughs, counts two, sleeps, and wakes to a dead fire. She brings it back from one coal. In the morning a second set of boot prints runs beside Eli's. An engine is coming towards her smoke, and the radio tells her to hide.",
    world=dict(seed=1, trees="pine", snow=.75),
    props=["pit", "leanto", ("plane", 1.0, 13.5)],
    extra=lambda W, G: [G.tracks(W, 11.6, 34, .0, -1.3), G.tracks(W, 45, 74, -.50, .1, .56), G.tracks(W, 45.3, 74, .42, .1, .62, 8),
                        G.boughs(260, 2.0, 1.5, .12, 5).moved(t=CAMP + [0, .04, 2.45])],
    scenes=[
        dict(beat="watch", len=8, who="figure", n=1, near=(9.4, 9.2), leave=2.6, light="night", look=dict(exposure=1.9), clock="19:44", temp="-19°C", late_title=True,
             vo=[(.15, "Hey! I can *see* you!", "scared"), (4.4, "He just… turned around. And walked away.", "whisper")], sfx=[(.05, "boom", .6)]),
        dict(beat="campfire", len=9, light="night", item="radio", clock="19:51", temp="-19°C", mood="tense",
             vo=[(.4, "The voice said, put the fire out. But it's minus nineteen, Junie. Without a fire, I don't see morning. So no. The fire *stays*.")], sfx=[(.1, "static", .6)]),
        dict(beat="walk", len=7, z=(27.5, 33.5), item="boughs", torch=.06, light="night", look=dict(firelight(0, .8), exposure=1.8), clock="20:20", temp="-20°C",
             vo=[(.4, "First, a bed. The frozen ground steals your heat all night. So you put *branches* under you. Thick as a mattress.")], sfx=[(5.6, "twig", .6)]),
        dict(beat="shelter", len=10, light="night", close=True, look=dict(exposure=1.7), clock="21:05", temp="-21°C", mood="hope",
             vo=[(.7, "It smells like Christmas in here. You'd love it. Okay, baby. Close your eyes. This is… *two*.", "tender")], sfx=[(1.2, "owl", .6)]),
        dict(beat="stand", len=6, pos=(.42, 38.5), height=(1.35, 1.0), pitch=(-12, -34), when=(.1, .6), torch=.07, light="night", look=dict(exposure=1.9, melt=1., fire=PIT), clock="04:10", temp="-24°C", mood="tense",
             vo=[(.3, "No. No, no, no.", "scared"), (2.7, "The fire's *out*. Well… he got his wish.")], sfx=[(.1, "heart"), (1.1, "heart")]),
        dict(beat="campfire", len=10, size=(.05, .9), light="night", look=dict(exposure=1.7), clock="04:26", temp="-24°C", mood="hope",
             vo=[(.4, "One red coal, under the ash. You know how you blow out birthday candles? I did that… *backwards*.", "tender"), (8.6, "Hello, you.")], sfx=[(6.2, "ignite", .8)]),
        dict(beat="stand", len=7, pos=(0, 33.5), pitch=(0, 14), yaw=(4, 0), light="dusk", look=dict(melt=1., fire=PIT, firesize=.4), smoke=SMOKE, clock="08:05", temp="-17°C", mood="hope",
             vo=[(.6, "Morning. I'm still here. And my smoke is taller than the *trees*.")]),
        dict(beat="walk", len=9, z=(45.5, 53), pitch=(-17, -31), light="day", clock="08:40", temp="-15°C", mood="tense",
             vo=[(.4, "Here's Eli. These are his boots. And right beside him… another pair. Eli didn't walk away alone. He was *with* somebody.")]),
        dict(beat="stand", len=11, pos=(0, 53), yaw=(20, 180), pitch=(0, 3), when=(.12, .36), item="radio", item_in=6.0, light="day", look=dict(melt=1., fire=PIT, firesize=.4), smoke=SMOKE, clock="08:43", temp="-15°C", mood="tense",
             vo=[(1.7, "Wait. That's an engine. Junie, they saw our *smoke*! They're coming!"), (7.6, "Mara… *hide*.", "radio")], sfx=[(.1, "engine", 1.2), (6.3, "static", 1.1), (9.0, "boom", .9), (9.1, "static", .6)]),
    ],
)
