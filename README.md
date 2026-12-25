# caribou-herd-migration-video

An 18-second computer-generated shot of a caribou herd crossing a snowy valley. It starts at drone height and ends on the lead caribou's breath.

- `videos/caribou_migration.mp4`: the original
- `videos/caribou_christmas_card.mp4`: the same video with a Christmas greeting

Everything on screen is made by the code in `src/`: the animals, fur, snow, breath and sound. No footage or downloaded 3D models are used.

## Rebuilding it

You need Python 3.13, ffmpeg and `pip install -r requirements.txt`. No graphics card is needed. Run everything from the top folder.

| Step | Command | Makes |
|---|---|---|
| 1. Model | `python3 src/sculpt.py body && python3 src/sculpt.py ant && python3 src/fur.py` | `data/` |
| 2. Breath | `src/allbreath.sh` | `out/br/` |
| 3. Render | `src/final.sh` (about 2 hours on 4 cores; it picks up where it left off) | `out/final/` |
| 4. Finish | `src/finish.sh` | `out/png/`, `videos/caribou_migration.mp4` |
| 5. Greeting | `src/cardgo.sh` | `videos/caribou_christmas_card.mp4` |

`data/` and `out/` are generated and not saved in git.

### Changing only the greeting

The wording, timing and position are in `CARDS` in `src/card.py`. You don't need to render again. If `out/png/` is missing, take the frames from the original video, then run step 5:

```
mkdir -p out/png
ffmpeg -i videos/caribou_migration.mp4 -start_number 0 out/png/%04d.png
```

This adds one extra round of video compression compared with using the original frames.

## Where things are

- `anim.py`: herd, path, camera and sun
- `sculpt.py`, `fur.py`, `rig.py`, `hero.py`: the caribou, its coat and its walk
- `scene.py`, `bl.py`: the Blender scene and materials
- `breath.py`: the breath simulation
- `post.py`, `audio.py`: compositing and sound
- `card.py`: the greeting

The other files in `src/` are preview and checking helpers.

## Fonts

Cinzel, Cormorant and Great Vibes are used under the SIL Open Font License. Their licences are in `fonts/`.
