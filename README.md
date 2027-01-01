# Film colorization with DDColor keyframes and optical flow

One script that colorizes a black-and-white video. An AI model (DDColor) colours every third
frame, and optical flow carries that colour to the frames in between, so the result is steadier
and about three times cheaper than colouring every frame on its own.

This is the code behind the GeoAI Lab video "Colorizing a 1921 film with open-source AI".

## How it works

| Step | What happens |
|---|---|
| 1. Inspect | Read size, frame rate and frame count; find the picture area inside black bars |
| 2. Scene cuts | A cut is a frame whose difference from the previous frame spikes far above its neighbours |
| 3. Keyframes | Every third frame, plus the first and last frame of each shot, goes through DDColor at 256 px |
| 4. Propagate | DIS optical flow (OpenCV) warps colour from the two nearest keyframes onto each in-between frame and blends them |
| 5. Stabilise | Colour is smoothed over time along the motion; where motion is too fast to track, a local average is used |
| 6. Recombine | The original full-resolution lightness is kept and only the predicted colour is added (Lab colour space) |
| 7. Title cards | Shots that are mostly black with a little bright text are left black and white |
| 8. Encode | H.264 through FFmpeg; audio is dropped by default |

## Install

```
git clone https://github.com/IbrahimUWA/film-colorization
cd film-colorization
git clone https://github.com/piddnad/DDColor
pip install -r requirements.txt
```

The DDColor weights (`piddnad/ddcolor_modelscope`, about 900 MB) download from Hugging Face on
the first run. A GPU is used if PyTorch can see one; `--cpu` forces the CPU.

## Run

```
python colorize_video.py input.mp4 output.mp4
python colorize_video.py input.mp4 test.mp4 --start 40 --duration 10      # quick test
python colorize_video.py input.mp4 output.mp4 --audio my_music.m4a        # add your own audio
python colorize_video.py input.mp4 output.mp4 --report report.json        # cuts, keyframes, timings
```

Useful options: `--key-every 3`, `--input-size 256`, `--smooth 0.5` (0 turns smoothing off),
`--saturation 1.0`, `--audio none|copy|FILE`.

## What was measured

Test clip: 4 min 59 s, 7,469 frames, 1080p, 25 fps.

| | Original run (shown in the video) | This script |
|---|---|---|
| Hardware | 2-core CPU, no GPU | one NVIDIA GPU |
| Scene cuts found | 47 | 46 |
| Keyframes through the model | 2,538 | 2,394 |
| Model time | about 1.4 s a keyframe, about an hour in total | about 0.02 s a keyframe |
| Flow, smoothing, recombine, encode | not recorded | about 13 minutes |

Flicker check on one 6-second excerpt (150 frames): the mean frame-to-frame change in the Lab
colour channels, after motion compensation, was 2.8 when every frame was coloured on its own and
1.2 with this pipeline. That is one excerpt, not a benchmark.

## Honest notes

- **This script is a rebuild.** The clip in the video was colorized in a cloud workspace and
  those scripts were not kept. This script follows the same steps and gives similar, not
  identical, colours. It has not been run on a CPU-only machine.
- **Colours are guesses.** The model predicts plausible colours, not the real colours of the
  scene.
- **Known limits:** clothing can change colour slightly between shots, fast blurred motion can
  go soft, and logos or watermarks can pick up a tint.
- **Tested on one clip.** The cut and title-card thresholds were set on that clip and may need
  adjusting for other footage.

## Rights

This repository contains code only, no film footage. Check the copyright status of any footage
before you publish a colorized version: a film can be in the public domain in one country and
protected in another, and a restoration or its music can carry separate rights. Colorizing a
film does not give you rights in it.

## Credits

- DDColor: Kang et al., "DDColor: Towards Photo-Realistic Image Colorization via Dual Decoders",
  ICCV 2023. Code and weights: https://github.com/piddnad/DDColor (Apache-2.0)
- OpenCV (DIS optical flow), PyTorch, FFmpeg

Code in this repository: MIT licence.

---

# Version 2: colours that stay the same for each person (`colorize_consistent.py`)

The script above colours every third frame on its own, so a jacket can change colour inside a
shot and again after a cut. `colorize_consistent.py` replaces that with reference frames and a
memory network.

| Step | What happens |
|---|---|
| 1. Inspect | Picture area, scene cuts, title cards (left black and white) |
| 2. References | One frame per shot is the colour reference. The first is coloured by DDColor. Every later one is coloured from the references already made; DDColor fills in only the parts the film has not shown before (decided per patch with DINOv3 feature similarity) |
| 3. Propagate | CMNET2 (ColorMNet with permanent memory) colours every frame of the shot from the reference and the frames before it |
| 4. Recombine | Original full-resolution lightness plus predicted colour (Lab) |

```
git clone https://github.com/piddnad/DDColor
git clone https://github.com/dan64/cmnet2        # then download its weights as its README says (DINOv3 set)
pip install -r requirements.txt einops scikit-image transformers
python colorize_consistent.py input.mp4 output.mp4 --report report.json
python flicker.py report.json old=first_version.mp4 new=output.mp4
```

Needs an NVIDIA GPU. `shims/spatial_correlation_sampler.py` is a pure-PyTorch stand-in for the
compiled correlation extension ColorMNet normally needs, so nothing has to be compiled.

Measured on the same 7,469-frame clip: mean frame-to-frame change of the Lab colour channels
after motion compensation fell from 0.71 (script above, original run) to 0.32, and mean chroma
rose from 10.4 to 13.0. About 15 minutes on one workstation GPU.

Honest notes: colours are still guesses; later shots borrow from earlier ones, so the clip
leans towards the palette of the opening shot (`--match-lo 0.62 --match-hi 0.80` gives fresher
backgrounds but less steady clothing); checked on sample frames of one clip.

Licences: ColorMNet / CMNET2 weights are CC BY-NC-SA 4.0 (non-commercial). DINOv3 has its own
licence from Meta. Credits: Yang et al., "ColorMNet" (ECCV 2024), https://github.com/yyang181/colormnet ;
CMNET2, https://github.com/dan64/cmnet2 .
