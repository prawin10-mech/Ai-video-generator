# Still Here: a daily survival series made with code

*A second series lives in [`bonda/`](bonda/README.md): మా బోండా, a daily Telugu comedy.*

A first-person survivor, one episode per day, 1080x1920 for Shorts and Reels.
The pictures, sounds and music are all made by this code. The speech uses Kokoro, an open voice model (Apache 2.0),
downloaded once from its official GitHub release. The word list in `voice/` comes from misaki (Apache 2.0).

    python make_episode.py 1 --stills     one picture per scene, about 10 seconds
    python make_episode.py 1 --draft      small version to check the timing
    python make_episode.py 1              the finished episode in out/

Needs Python 3.10+, `pip install numpy pillow scikit-image onnxruntime`, plus gcc and ffmpeg.

| File | What it does |
|---|---|
| `episodes/day_NNN.py` | one episode: scenes, captions, extra sounds |
| `story.md` | what has happened so far and what comes next |
| `GUIDE.md` | how to write an episode |
| `beats.py` | the action library: wake, walk, strike, campfire, watch, sky, shelter, stream |
| `geo.py` | the world: trees, snow, hands, wolves, plane, tools |
| `engine.py`, `render.c` | the picture engine |
| `sound.py`, `voice.py`, `text.py` | sound, speech and captions |
| `make_episode.py` | puts it all together |
