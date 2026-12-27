"""Episode 1: the biryani is gone. The boy ate it, the cat ate it, and then we learn how old it was."""
T = .650                                       # height of the table top
NANNA, BUJJI, CAT, AMMA = (-.22, 0, .98), (.30, 0, .86), (-.40, T, .14), (.70, 0, 1.28)

EPISODE = dict(number=1, title="బిర్యానీ మాయం!", shots=[
    dict(cam=("free", (-.12, 1.28, -.95), (-.20, 1.30, .98), 47), people=dict(nanna=dict(pos=NANNA, mood="shock", arms=[(0, "up"), ("L0+1.", "shrug")], look="cam"), bujji=dict(pos=BUJJI, rice=True, mood="scared", arms="down"), bonda=dict(pos=(-.68, T, .14), yaw=-14, mood="lazy", arms="belly")),
         things=dict(pot=("pot", (.02, T, .02))), say=[("nanna", "నా *బిర్యానీ!* నా బిర్యానీ ఎక్కడ?", dict(loud=1.15))], sfx=[(0, "sting", .8)], lead=.05),
    dict(cam="wide", people=dict(bonda=dict(pos=CAT), nanna=dict(mood="angry", arms=[(0, "hips"), ("L0", "point")], look="bujji"), bujji=dict(mood="scared", arms="shrug", look="nanna")), say=[("bujji", "నేను కాదు నాన్నా!"), ("nanna", "మరి నీ మూతి మీద ఆ *మెతుకు* ఏంటి?")], sfx=[("L0", "pop")]),
    dict(cam="big bujji", people=dict(bujji=dict(mood=[(0, "scared"), ("L0+.6", "sly")], arms="down", look=[(0, (.8, .4)), (.7, (-.8, .4)), ("L0+.8", "cam")])), say=[("bujji", "అది... నిన్నటి *ఇడ్లీ!*")], music="sneaky", lead=.55, sfx=[(.05, "boing")], emote=[(.1, "!?")]),
    dict(cam="close bonda", people=dict(bonda=dict(mood="lazy", look=[(0, "bujji"), ("L0+.5", "cam")])), say=[("bonda", "అబద్ధం చెప్పినా, కొంచెం *అర్థం* ఉండాలి.")], sfx=[("E0", "badum", .8)], tail=.55),
    dict(cam="close nanna", people=dict(nanna=dict(mood="angry", arms="scold", look="bonda")), say=[("nanna", "బోండా! నువ్వేమైనా *చూశావా?*")]),
    dict(cam="close bonda", people=dict(bonda=dict(mood=[(0, "scared"), ("L0", "smug")], arms=[(0, "belly"), ("L0", "shrug")], look="cam")), say=[("bonda", "నేను *డైటింగ్* లో ఉన్నాను. వాసన కూడా చూడను.")], music="none", lead=.35, tail=1.15, punch=["E0+.15"],
         sfx=[("E0+.2", "burp")], emote=[("E0+.25", "బ్రేవ్!", (.40, .13))]),
    dict(cam="two nanna bonda", people=dict(nanna=dict(mood=[(0, "shock"), (.5, "angry")], arms="hips", look="bonda"), bonda=dict(mood=[(0, "scared"), ("L1", "sly")], arms="belly", look=[(0, "cam"), ("L1", "nanna")])),
         say=[("nanna", "ఆ *సౌండ్* ఏంటి?"), ("bonda", "కడుపులో ఆత్మారాముడు... *థాంక్స్* చెప్తున్నాడు.", dict(wait=.15))], music="sneaky", sfx=[("E1", "badum", .8)], tail=.5),
    dict(cam="close amma", people=dict(amma=dict(pos=AMMA, mood="angry", arms="scold", hold="spoon", look="cam")), say=[("amma", "ఏంటి ఈ గొడవ? ఆ బిర్యానీ *మూడు రోజుల* క్రితంది!", dict(loud=1.1))], music="none", sfx=[(0, "scratch")], lead=.30, tail=.05),
    dict(cam="wide", people=dict(amma=dict(mood="neutral", arms="hips"), nanna=dict(mood="neutral", look="amma"), bujji=dict(mood=[(0, "neutral"), ("E0-.3", "shock")], arms="down", look="amma"), bonda=dict(mood=[(0, "lazy"), ("E0-.3", "shock")], look="amma")), say=[("amma", "*పారేద్దామని* పెట్టాను!")], sfx=[("E0-.2", "sting")], tail=.85),
    dict(cam="close bujji", people=dict(bujji=dict(mood="pain", arms="belly", look="cam", shake=1)), say=[("bujji", "అమ్మా... నా *కడుపు!*")], music="tense", sfx=[(0, "gurgle"), ("E0", "gurgle", .7)], tail=.35),
    dict(cam="wide", cap=.17, people=dict(bonda=dict(mood="scared", arms="run", pos=[(0, (-.30, 0, -.55)), ("L0+.2", (-.30, 0, -.55)), ("E0+.15", (1.5, 0, -.15))], look="cam"), bujji=dict(mood="pain", arms="belly", look="bonda", shake=0)), say=[("bonda", "జరగండి జరగండి! *బాత్రూమ్* నాది!", dict(speed=1.2, loud=1.15))], sfx=[(.05, "run", 1.), (1.15, "run", 1.), ("E0+.3", "slam")], tail=.75, music="fun"),
    dict(cam="close nanna", people=dict(bonda=None, bujji=None, amma=dict(pos=(.55, 0, 1.45)), nanna=dict(mood="happy", arms="namaste", look="cam")), say=[("nanna", "హమ్మయ్య! నేను *తినలేదు.*")], music="sweet", sfx=[(0, "ding")], tail=.35),
    dict(cam="close amma", people=dict(amma=dict(mood=[(0, "sly"), ("E0-.2", "smug")], arms="hips", hold=None, look="cam")), say=[("amma", "మరి ఉదయం మీ *టిఫిన్ బాక్స్* లో ఏం పెట్టాననుకున్నారు?")], music="none", tail=.45),
    dict(cam="big nanna", people=dict(nanna=dict(mood=[(0, "happy"), (.45, "shock"), (1.35, "pain")], arms="belly", look="cam", shake=[(0, 0), (.5, 1)])), len=1.9, sfx=[(.45, "sting", .8), (1.2, "gurgle")], punch=[.5]),
    dict(clear=True, room="hall", cam="wide", things=dict(pot=None), people=dict(bujji=dict(pos=(.46, 0, 1.25), mood="pain", arms="belly", hop=[.15, .75, 1.35, 1.95], look="cam"), nanna=dict(pos=[(0, (-1.6, 0, 1.0)), (.7, (-.20, 0, 1.0))], mood="pain", arms="belly", hop=[1.0, 1.6, 2.2], look="cam")),
         say=[("off:bonda", "*లైన్* లో రండి!", dict(wait=.75, loud=1.2))], music="fun", sfx=[(0, "run", .8), (.55, "knock"), ("E0+.1", "flush")], tail=1.),
])
