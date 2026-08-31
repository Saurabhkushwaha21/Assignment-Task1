"""
Visual calibration tool for the bowling scoreboard + coordinate extractor.

This file extends the original calibration by adding
automatic coordinate generation for each player-frame cell.
"""

from __future__ import annotations
from pathlib import Path
import cv2

# ============================================================
# CONFIGURATION
# ============================================================

VIDEO_PATH = Path("data/input/bowling_scoreboard.mp4")
OUTPUT_DIR = Path("data/output/calibration")
TEST_FRAME = 225

# ============================================================
# SCOREBOARD ROI
# ============================================================

ROI_X1, ROI_Y1 = 40, 28
ROI_X2, ROI_Y2 = 1880, 700

# ============================================================
# VERTICAL SCOREBOARD BOUNDARIES
# ============================================================

VERTICAL_LINES = [
    40, 275, 412, 554, 696, 844, 986,
    1126, 1270, 1410, 1552, 1700, 1880
]

# ============================================================
# PLAYER SCORE ROWS
# ============================================================

PLAYER_ROWS = {
    "J": (145, 205),
    "V": (305, 360),
    "P": (465, 520),
    "T": (625, 700),
}

# ============================================================
# COLORS
# ============================================================

GREEN = (0, 255, 0)
MAGENTA = (255, 0, 255)
RED = (0, 0, 255)
YELLOW = (0, 255, 255)

# ============================================================
# DRAW FUNCTIONS
# ============================================================

def draw_vertical_lines(output):
    for x in VERTICAL_LINES:
        cv2.line(output, (x, ROI_Y1), (x, ROI_Y2), GREEN, 2)
        cv2.putText(output, str(x), (x + 3, ROI_Y1 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, GREEN, 1, cv2.LINE_AA)

def draw_player_rows(output):
    for row_number, (y1, y2) in enumerate(PLAYER_ROWS.values()):
        cv2.rectangle(output, (275, y1), (1700, y2), MAGENTA, 2)
        cv2.putText(output, f"PLAYER {row_number}", (45, y1 + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, YELLOW, 2, cv2.LINE_AA)

def draw_frame_labels(output):
    for frame_number in range(1, 11):
        x1 = VERTICAL_LINES[frame_number]
        x2 = VERTICAL_LINES[frame_number + 1]
        center_x = (x1 + x2) // 2
        label = f"F{frame_number}"
        text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)[0]
        text_x = center_x - text_size[0] // 2
        cv2.putText(output, label, (text_x, 135),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, RED, 2, cv2.LINE_AA)

def draw_column_labels(output):
    cv2.putText(output, "PLAYER", (100, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, YELLOW, 2, cv2.LINE_AA)
    cv2.putText(output, "TTL", (1740, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 2, cv2.LINE_AA)

def draw_roi(output):
    cv2.rectangle(output, (ROI_X1, ROI_Y1), (ROI_X2, ROI_Y2), RED, 3)

def draw_grid(frame):
    output = frame.copy()
    draw_roi(output)
    draw_vertical_lines(output)
    draw_player_rows(output)
    draw_frame_labels(output)
    draw_column_labels(output)
    return output

# ============================================================
# NEW: COORDINATE GENERATOR
# ============================================================

def generate_coordinates():
    frames = ["F1","F2","F3","F4","F5","F6","F7","F8","F9","F10","TTL"]
    coords = {}
    for player, (y1, y2) in PLAYER_ROWS.items():
        coords[player] = {}
        for i, frame in enumerate(frames, start=1):
            x1 = VERTICAL_LINES[i]
            x2 = VERTICAL_LINES[i+1]
            coords[player][frame] = {"x1": x1, "x2": x2, "y1": y1, "y2": y2}
    return coords

# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 60)
    print("SCOREBOARD VISUAL CALIBRATION + COORDINATES")
    print("=" * 60)

    if not VIDEO_PATH.exists():
        raise FileNotFoundError(f"Video not found:\n{VIDEO_PATH.resolve()}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError("Could not open video.")

    cap.set(cv2.CAP_PROP_POS_FRAMES, TEST_FRAME)
    success, frame = cap.read()
    cap.release()
    if not success:
        raise RuntimeError(f"Could not read frame {TEST_FRAME}.")

    calibrated = draw_grid(frame)
    output_path = OUTPUT_DIR / "scoreboard_calibration.png"
    cv2.imwrite(str(output_path), calibrated)

    print("-" * 60)
    print("VERTICAL BOUNDARIES")
    print("-" * 60)
    for index, x in enumerate(VERTICAL_LINES):
        print(f"{index:2d} -> X = {x}")

    print("\nPLAYER SCORE ROWS")
    for player, (y1, y2) in PLAYER_ROWS.items():
        print(f"{player}: Y = {y1} -> {y2}")

    print("\nCELL COORDINATES")
    coords = generate_coordinates()
    for player, frames in coords.items():
        print(f"\nPlayer {player}:")
        for frame, rect in frames.items():
            print(f"  {frame}: {rect}")

    print("=" * 60)
    print("CALIBRATION COMPLETE")
    print("=" * 60)

if __name__ == "__main__":
    main()
