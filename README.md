# Still Here: a daily survival series made with code

A first-person survivor, one episode per day, 1080x1920 for Shorts and Reels.
No AI video, no downloaded models, no sound files: everything is drawn and synthesized here.

    python make_episode.py 1 --stills     one picture per scene, about 10 seconds
    python make_episode.py 1 --draft      small version to check the timing
    python make_episode.py 1              the finished episode in out/

Needs Python 3.10+, `pip install numpy pillow scikit-image`, plus gcc and ffmpeg.

| File | What it does |
|---|---|
| `episodes/day_NNN.py` | one episode: scenes, captions, extra sounds |
| `story.md` | what has happened so far and what comes next |
| `GUIDE.md` | how to write an episode |
| `beats.py` | the action library: wake, walk, strike, campfire, watch, sky, shelter, stream |
| `geo.py` | the world: trees, snow, hands, wolves, plane, tools |
| `engine.py`, `render.c` | the picture engine |
| `sound.py`, `text.py` | sound and captions |
| `make_episode.py` | puts it all together |
