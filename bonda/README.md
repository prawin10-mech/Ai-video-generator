# మా బోండా (Maa Bonda): a daily Telugu comedy made with code

A small Telugu family and their fat talking cat. One 40 to 60 second episode a day, 1080x1920, for Shorts and Reels.
Pictures, music and effects are made by this code. The speech uses AI4Bharat Indic-TTS (IIT Madras, MIT licence),
downloaded once from its official GitHub release (1.5 GB) and run with plain numpy.
Captions use Baloo Tammudu 2 (SIL Open Font Licence, in `fonts/`).

    python make_episode.py 1 --stills     one picture per shot, about a minute
    python make_episode.py 1 --draft      small version to check the timing
    python make_episode.py 1              the finished episode in out/

Needs Python 3.10+, `pip install numpy scipy pillow scikit-image`, plus gcc and ffmpeg.

| File | What it does |
|---|---|
| `episodes/ep_NNN.py` | one episode: shots, lines, acting, sounds |
| `GUIDE.md` | how to write an episode |
| `family.md` | who everyone is, what has happened, ideas |
| `chars.py`, `house.py` | the people, the rooms and the things in them |
| `acting.py` | poses, looks, walking and cameras |
| `voice.py`, `sound.py`, `text.py` | speech and lip movement, music and effects, captions |
| `engine.py`, `render.c`, `shapes.py` | the picture engine |
