from geo import path_x

# The same two thin trees and scarf as on Day 3. Places are (x, z, up).
X = float(path_x(68.)) + 2.2
KNOT, FAR = (X, 68., 1.38), (X + .20, 68.93, 1.50)
SCARF = (KNOT, FAR)
DEN = (0., 58.)
side = lambda q: q[0] - float(path_x(q[1]))
INSIDE = dict(ambup=[.085, .12, .19], ambdn=[.05, .07, .12], fogdens=.004, exposure=1.35, tcol=[1., .74, .46])              # storm light through a snow wall
DARK = dict(ambup=[.014, .024, .050], ambdn=[.007, .012, .026], fogdens=.006, exposure=1.7, tcol=[1., .74, .46])
MOON = dict(DARK, sun=[.0, .866, .50], suncol=[.35, .48, .80], glow=[.004, .007, .012], fograys=.12, zenith=[.003, .007, .020], horizon=[.004, .009, .024], clouds=0., stars=0.)
EPISODE = dict(
    day=4,
    title="White",
    next="6 days left",
    summary="The light on the hill does not come back, and a blizzard arrives before Mara can cross the stream. Her own prints fill in behind her, so she stops and digs a room in a snowdrift with Eli's coffee cup. No fire inside, and a hole in the roof to breathe. She shares the last chocolate with Junie and counts four. In the night the air hole snows shut; she pushes a stick through and finds a star. In the white morning the radio says the men are looking for the plane, not for her.",
    world=dict(seed=1, trees="pine", snow=.75, stream=72.),
    props=["pit", "leanto", ("plane", 1.0, 13.5)],
    extra=lambda W, G: [G.sapling(6).moved(t=W.at(side(KNOT), KNOT[1])), G.sapling(9, 2.3, 2).moved(t=W.at(side(FAR), FAR[1]))],
    scenes=[
        dict(beat="stand", len=8, pos=(1.75, 66.75), yaw=(11, 14), pitch=(4, -1), fov=(50, 62), scarf=SCARF, light=("dusk", "storm", .45, 1.), look=dict(wind=2.6), weather="blizzard", water=.4, clock="16:12", temp="-18°C", mood="tense", late_title=True,
             vo=[(.1, "Come on. Turn it back *on*.", "scared"), (2.6, "Nothing. Somebody up there's hiding, Junie. Same as me. And now the *hill's* gone too.")], sfx=[(.0, "boom", .7)]),
        dict(beat="walk", len=8, z=(62.5, 58.5), mode="creep", yaw=(180, 180), pitch=(-10, -24), light="storm", weather="blizzard", clock="16:25", temp="-20°C", mood="tense",
             vo=[(.3, "I turned around, and my own footprints were already *gone*. When you can't see, you don't walk. You stop. And you dig.")]),
        dict(beat="dig", len=8, pos=DEN, light="storm", weather="blizzard", clock="16:40", temp="-21°C", mood="hope",
             vo=[(.4, "The shovel's in the plane. So… Eli's coffee cup. Baby, I am digging us a *house*. With a coffee cup.")]),
        dict(beat="den", len=9, pos=DEN, poke=6.6, pitch=(22, 34), torch=.05, light="storm", look=INSIDE, clock="17:05", temp="-6°C", mood="hope",
             vo=[(.4, "Snow's a blanket. But no fire in here. And one hole in the roof, big as my fist. You still have to *breathe*.")]),
        dict(beat="den", len=9, pos=DEN, item="chocolate", pitch=(4, 0), torch=.045, light=("storm", "night", .86, .92), look=INSIDE, clock="18:20", temp="-5°C", mood="hope",
             vo=[(.4, "Dinner. The last of the chocolate. Half for you, half for me."), (6.0, "Okay… I ate yours. I *owe* you one.", "tender")]),
        dict(beat="den", len=8, pos=DEN, item="drawing", pitch=(2, -2), torch=.022, light="night", look=DARK, clock="21:00", temp="-5°C", mood="hope",
             vo=[(.5, "It's so loud out there. So we'll count over it. One. Two. Three. This is… *four*.", "tender")]),
        dict(beat="den", len=7, pos=DEN, shut=True, wake=True, pitch=(6, 32), when=(.25, .7), torch=.008, light="night", look=DARK, clock="03:20", temp="-4°C", mood="tense",
             vo=[(.9, "Why is it so *quiet*?", "whisper"), (3.2, "The hole. It's snowed *shut*.", "scared")], sfx=[(2.6, "heart"), (3.4, "heart"), (4.2, "heart"), (5.0, "heart", 1.2)]),
        dict(beat="den", len=9, pos=DEN, poke=2.2, dust=.35, star=True, eye=(.42, -.02), pitch=(42, 47), fov=(74, 46), when=(.3, .95), torch=.004, light="night", look=MOON, clock="03:21", temp="-4°C", mood="hope",
             vo=[(.2, "Come on, come *on*…", "scared"), (3.6, "Oh. Air. Cold, beautiful air. And one star, Junie. Right in the *middle*.", "tender")], sfx=[(.2, "heart", 1.2), (1.0, "heart", 1.2), (1.8, "heart", 1.2)]),
        dict(beat="stand", len=14, pos=(.6, 63.), yaw=(24, 182), pitch=(-2, -1), when=(.62, .88), item="radio", item_in=3.6, scarf=SCARF, light=("dusk", "day", .3, .6), water=.4, clock="08:10", temp="-16°C", mood="tense",
             vo=[(.3, "Morning. Everything's erased. Just white… and Eli's scarf."), (4.4, "Mara… they are looking… for the plane. Not… for you.", "radio"), (9.4, "My plane? I carry *mail*.", "whisper"), (11.8, "Not… this time.", "radio")], sfx=[(3.7, "static", 1.1), (11.4, "static", .6), (13.2, "boom", .9)]),
    ],
)
