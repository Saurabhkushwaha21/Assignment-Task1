# Bowling Scoreboard Video OCR

Extracts scoreboard data (player names, per-frame rolls, and scores)
from `bowling_scoreboard.mp4`. The scoreboard's position in that
video is fixed, so instead of detecting a grid on every frame, the
pipeline reads from a set of manually calibrated cell coordinates
and only uses detection to decide *when* the scoreboard is on
screen (it periodically gets replaced by bowling shots and
strike/open animations).

## How it works

```
video frame
   |
   v
ScoreboardDetector          -- is the scoreboard visible right now?
   |                            (color/structure heuristics on the
   | (if visible)                fixed ROI, not a trained model)
   v
ScoreboardCellExtractor      -- crop each player x frame cell using
   |                            calibrated coordinates
   v
ScoreRecognizer               -- template-match each score cell
   |                            against labelled 0-9 / X / - / /
   |                            character templates
   |
CellOCRProcessor.read_name    -- Tesseract OCR on the player-name
   |                            column
   v
TemporalAggregator            -- smooth per-frame reads into a
   |                            stable value per field (majority
   |                            vote across a sliding window, so a
   |                            single misread frame doesn't corrupt
   |                            the result)
   v
final_scoreboard.json / .csv
```

## Project structure

```
main.py                          End-to-end CLI pipeline
config/scoreboard_config.json    Scoreboard ROI + OCR settings
data/templates/                  Labelled character templates (you build these, see below)
src/
  video_reader.py                Frame-by-frame / sampled video iteration
  scoreboard_detector.py         Scoreboard visibility detection (color + grid structure)
  scoreboard_cells.py            Fixed, calibrated player/frame cell coordinates
  score_recognizer.py            Template-matching recognizer for score cells
  cell_ocr.py                    Glues the above into per-field OCR results
  temporal_aggregator.py         Sliding-window majority vote -> stable values
  scoreboard_layout.py           Cell layout helper used by the calibration scripts
  cell_preprocessor.py, character_segmenter.py,
  digit_recognizer.py, digit_templates.py,
  digit_clustering.py, preprocessing.py   Supporting pieces used by the calibration
                                           scripts below to build templates and
                                           inspect/debug cell extraction
scripts/                          Calibration & debugging utilities (see below)
tests/test_temporal_aggregator.py Unit tests for the aggregation logic
screenshots/                      Put your assessment documentation screenshots here
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Player-name OCR uses Tesseract via `pytesseract`, so the Tesseract
binary needs to be installed separately and on your `PATH`:

```bash
# Debian/Ubuntu
sudo apt-get install tesseract-ocr

# macOS
brew install tesseract

# Windows: install from
# https://github.com/UB-Mannheim/tesseract/wiki, then add it to PATH
```

## 1. Build character templates (one-time calibration)

`ScoreRecognizer` reads score cells by comparing them against
labelled templates in `data/templates/<character>/*.png`. That
folder starts empty, so before scores will resolve to real values
you need to build templates from the actual video once:

```bash
# 1. Pull sample cell crops out of the video
python3 scripts/extract_cells_from_video.py --input path/to/bowling_scoreboard.mp4

# 2. Group visually-similar crops together (fewer things to label by hand)
python3 scripts/inspect_digit_clusters.py

# 3. Label each cluster (0-9, X, /, -) -- writes data/templates/<char>/*.png
python3 scripts/build_digit_templates.py
```

Other scripts in `scripts/` are debugging/inspection aids used while
building and tuning the calibration above (`find_scoreboard_frames.py`
to locate frames where the board is visible, `visualize_layout.py`
and `analyze_video.py` to sanity-check the ROI and grid lines
against real frames, `calibrate_scoreboard.py` to re-derive the
coordinates in `scoreboard_cells.py` if the source video ever
changes, and the various `test_*.py` scripts to visually inspect one
stage of the pipeline at a time). They are not part of the
`pytest` suite -- run them directly against a real frame/video when
you need to debug a specific stage.

## 2. Run the pipeline

```bash
python3 main.py \
  --input path/to/bowling_scoreboard.mp4 \
  --output outputs/ \
  --sample-fps 5 \
  --debug
```

| Flag | Purpose |
|---|---|
| `--input` | Path to the source video (required) |
| `--output` | Output directory (required) |
| `--config` | Scoreboard config JSON (default: `config/scoreboard_config.json`) |
| `--sample-fps` | How many frames per second of video to process (default: 5) |
| `--debug` | Save cropped scoreboard-ROI debug images per processed frame |
| `--verbose` | Debug-level logging |

### Output

```
outputs/
  debug/    scoreboard ROI crop per processed frame (--debug only)
  ocr/      raw per-frame OCR reads (ocr_frame_<n>.json)
  temporal/ final_scoreboard.json, final_scoreboard.csv  <- the result
  video/    annotated_output.mp4 (ROI box + live stable values overlay)
```

`final_scoreboard.json` / `.csv` contain one row per scoreboard
field (`player_<name>_name`, `player_<name>_frame_<1-10>`) with the
stabilized value, the frame/timestamp it stabilized at, and a
confidence score.

## Tests

```bash
pytest tests/ -q
```

Covers the temporal aggregation logic (majority voting, stability
windows, confidence/validity filtering).

## Known limitations

- Score-cell recognition depends entirely on the templates built in
  step 1 above; without them, cells return a low-confidence `"?"`
  and are correctly excluded from the final result rather than
  guessed at.
- The scoreboard detector uses color/structure heuristics tuned to
  this video's on-screen scoreboard (white cells, yellow active-row
  highlight) rather than a trained detector, since the scoreboard's
  visual style is fixed for this assessment.
- Player-name OCR (Tesseract) works best on the video's actual font
  and hasn't been tuned beyond the default preprocessing in
  `src/cell_ocr.py` -- if names come back noisy, that's the first
  place to adjust.
