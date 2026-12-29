from geo import CAMP, path_x

# Eli's scarf is pulled tight from one thin tree to the next, and its line runs straight to the light on the hill. Places are (x, z, up).
X = float(path_x(68.)) + 2.2
KNOT, FAR, LIGHT = (X, 68., 1.38), (X + .20, 68.93, 1.50), (X + 4.68 - float(path_x(90.)), 90., 4.6)
SCARF = (KNOT, FAR)
FIRE = (-3., 63.)
side = lambda q: q[0] - float(path_x(q[1]))
MEN = ((2.9, 39.6), (2.15, 38.6))
SMOKE = dict(pos=(float(CAMP[0]), .6, float(CAMP[2])), n=200, thick=1.0, rise=2.0, dark=.5, spread=.7, drift=1.6)
EPISODE = dict(
    day=3,
    title="Eli's Scarf",
    next="7 days left",
    summary="Mara hides while two men with head lamps go through her camp. They find the fire warm, and one of them does not sound happy that somebody is alive. They never call her name, so she stays down. She follows the two sets of prints for hours, until they walk into a stream and stop. She boils water in Eli's cup over a tiny fire and counts three. Eli's yellow scarf is tied between two thin trees, pulled tight like an arrow. It points at a light on the hill, and somebody turns the light off.",
    world=dict(seed=1, trees="pine", snow=.75, stream=72.),
    props=["pit", "leanto", ("plane", 1.0, 13.5)],
    extra=lambda W, G: [G.tracks(W, 45, 69.7, -.50, .1, .56), G.tracks(W, 45.3, 69.9, .42, .1, .62, 8), G.firepit().moved(t=W.at(*FIRE)),
                        G.sapling(6).moved(t=W.at(side(KNOT), KNOT[1])), G.sapling(9, 2.3, 2).moved(t=W.at(side(FAR), FAR[1]))],
    scenes=[
        dict(beat="hide", len=6.75, men=MEN, smoke=SMOKE, yaw=(178, 176), light="day", weather="snow", clock="08:44", temp="-15°C", mood="tense", late_title=True,
             vo=[(.12, "Down. Get down, get *down*.", "scared"), (3.6, "Two men, Junie. Right in our camp.", "whisper")], sfx=[(.0, "motor", .7), (.05, "boom", .5)]),
        dict(beat="hide", len=8.5, men=MEN, smoke=SMOKE, light="day", weather="snow", yaw=(176, 172), fov=(46, 36), turn=4.7, clock="08:47", temp="-15°C", mood="tense",
             vo=[(.5, "Fire's still warm.", "man"), (2.6, "So somebody's *alive*.", "man2"), (5.6, "He didn't sound *happy* about it.", "whisper")], sfx=[(4.6, "heart"), (5.5, "heart"), (6.3, "heart", 1.2)]),
        dict(beat="walk", len=8, z=(54.5, 61.5), pitch=(-14, -8), light="day", clock="09:30", temp="-14°C", mood="tense",
             vo=[(.3, "People who come to save you shout your name. Those two never called out once. So I'm not going back. I'm going to find *Eli*.")], sfx=[(.0, "leaves", .8)]),
        dict(beat="walk", len=8, z=(62.5, 68.8), pitch=(-20, -13), scarf=SCARF, light="day", water=.7, clock="14:20", temp="-13°C",
             vo=[(.3, "Five hours. Two pairs of boots, side by side. And then… they walk into the *water*. And they don't come out.")]),
        dict(beat="stream", len=9, item="mug", light="day", clock="14:26", temp="-13°C",
             vo=[(.4, "I can't follow them. Wet feet in this cold, and I'm done. But I'm so thirsty. And water this clear can still make you *sick*.")]),
        dict(beat="boil", len=9.75, pos=FIRE, light=("day", "dusk", .5, .6), water=.4, clock="15:05", temp="-14°C", mood="hope",
             vo=[(.4, "So. One tiny fire. Dry sticks, hardly any smoke. Big bubbles for one whole *minute*. Three, if you're high in the mountains.")], sfx=[(.0, "bubbles", 1.2)]),
        dict(beat="boil", len=8.75, pos=FIRE, item="drawing", pitch=-22, light=("day", "dusk", .65, .75), water=.35, clock="15:06", temp="-14°C", mood="hope",
             vo=[(.4, "A minute's long when you're thirsty. So I looked at your picture, and we counted. One. Two. This is… *three*.", "tender")], sfx=[(.0, "bubbles", .6)]),
        dict(beat="stand", len=5.5, pos=(-1.6, 63.6), yaw=(-10, 38), pitch=(-6, -3), when=(.12, .5), scarf=SCARF, light="dusk", water=.5, clock="15:31", temp="-15°C",
             vo=[(.3, "Tastes like smoke. Tastes *amazing*. Wait."), (3.6, "That's Eli's scarf.", "whisper")]),
        dict(beat="stand", len=8, pos=(1.2, 67.0), yaw=(38, 30), pitch=(-7, -4), fov=(66, 58), scarf=SCARF, light="dusk", water=.5, clock="15:33", temp="-15°C", mood="hope",
             vo=[(.4, "He wears it in July. He'd never lose it. And it isn't caught, baby. It's *tied*. Pulled tight, like an arrow.")]),
        dict(beat="stand", len=9, pos=(1.75, 66.75), yaw=(16, 11), pitch=(-3, 5), fov=(64, 44), scarf=SCARF, glim=(*LIGHT, 6.0), light=("dusk", "night", .5, .68), look=dict(exposure=1.7), weather="snow", water=.5, clock="16:10", temp="-17°C", mood="tense",
             vo=[(.4, "And it's pointing at… a *light*. Junie, there's a light up there!"), (6.6, "Somebody just turned it *off*.", "whisper")], sfx=[(5.9, "twig", .8), (6.0, "boom", .7)]),
    ],
)
