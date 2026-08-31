"""
Visual inspection tool for clustered digit candidates.

This script reads the output produced by src.digit_clustering
and creates contact sheets so that clusters can be inspected
visually before assigning digit labels (0-9).

Expected input:
    data/output/digit_clusters

Expected output:
    data/output/digit_clusters_inspection

The script does NOT assign digit labels automatically.
It is only for visual inspection of K-means clusters.
"""

from __future__ import annotations

from pathlib import Path
import math

import cv2
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_DIR = Path(
    "data/output/digit_clusters"
)

OUTPUT_DIR = Path(
    "data/output/digit_clusters_inspection"
)

# Number of candidates displayed in one row.
IMAGES_PER_ROW = 8

# Maximum number of images shown from each cluster.
# This prevents very large clusters from creating huge sheets.
MAX_IMAGES_PER_CLUSTER = 40

# Display size of each candidate.
CELL_WIDTH = 100
CELL_HEIGHT = 100

# Space between images.
PADDING = 10

# Background value.
BACKGROUND = 30

# Maximum number of cluster images expected.
MAX_CLUSTERS = 100


# ============================================================
# IMAGE LOADING
# ============================================================

def find_cluster_directories() -> list[Path]:
    """
    Find cluster directories inside INPUT_DIR.

    Supports directories such as:

        cluster_00
        cluster_01
        cluster_02

    and also:

        0
        1
        2
    """

    if not INPUT_DIR.exists():
        raise FileNotFoundError(
            f"Cluster directory not found:\n"
            f"{INPUT_DIR.resolve()}"
        )

    directories = [
        path
        for path in INPUT_DIR.iterdir()
        if path.is_dir()
    ]

    if not directories:
        raise RuntimeError(
            f"No cluster directories found in:\n"
            f"{INPUT_DIR.resolve()}"
        )

    def sort_key(path: Path):
        digits = "".join(
            character
            for character in path.name
            if character.isdigit()
        )

        if digits:
            return int(digits)

        return MAX_CLUSTERS

    directories.sort(key=sort_key)

    return directories


def find_images(cluster_dir: Path) -> list[Path]:
    """
    Find candidate images inside one cluster directory.
    """

    extensions = {
        ".png",
        ".jpg",
        ".jpeg",
        ".bmp",
        ".webp",
    }

    images = [
        path
        for path in cluster_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in extensions
    ]

    images.sort(
        key=lambda path: path.name.lower()
    )

    return images


def load_image(path: Path) -> np.ndarray | None:
    """
    Load one candidate image.
    """

    image = cv2.imread(
        str(path),
        cv2.IMREAD_GRAYSCALE,
    )

    if image is None:
        return None

    return image


# ============================================================
# IMAGE NORMALIZATION
# ============================================================

def normalize_image(
    image: np.ndarray,
) -> np.ndarray:
    """
    Resize candidate while preserving its aspect ratio.

    The image is placed in a fixed-size square canvas.
    """

    if image is None or image.size == 0:
        return np.zeros(
            (CELL_HEIGHT, CELL_WIDTH),
            dtype=np.uint8,
        )

    height, width = image.shape[:2]

    if height <= 0 or width <= 0:
        return np.zeros(
            (CELL_HEIGHT, CELL_WIDTH),
            dtype=np.uint8,
        )

    scale = min(
        CELL_WIDTH / width,
        CELL_HEIGHT / height,
    )

    new_width = max(
        1,
        int(width * scale),
    )

    new_height = max(
        1,
        int(height * scale),
    )

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA,
    )

    canvas = np.full(
        (
            CELL_HEIGHT,
            CELL_WIDTH,
        ),
        BACKGROUND,
        dtype=np.uint8,
    )

    offset_x = (
        CELL_WIDTH - new_width
    ) // 2

    offset_y = (
        CELL_HEIGHT - new_height
    ) // 2

    canvas[
        offset_y:offset_y + new_height,
        offset_x:offset_x + new_width,
    ] = resized

    return canvas


# ============================================================
# TEXT
# ============================================================

def draw_text(
    image: np.ndarray,
    text: str,
    position: tuple[int, int],
    scale: float = 0.5,
) -> None:
    """
    Draw readable white text on an image.
    """

    cv2.putText(
        image,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        255,
        1,
        cv2.LINE_AA,
    )


# ============================================================
# CONTACT SHEET
# ============================================================

def create_contact_sheet(
    cluster_name: str,
    image_paths: list[Path],
) -> np.ndarray:
    """
    Create a contact sheet for one cluster.

    Example:

        Cluster 00

        [img] [img] [img] [img]
        [img] [img] [img] [img]
        [img] [img] [img] [img]
    """

    if not image_paths:
        raise ValueError(
            f"No images available for {cluster_name}"
        )

    columns = IMAGES_PER_ROW

    rows = math.ceil(
        len(image_paths) / columns
    )

    tile_width = (
        CELL_WIDTH + PADDING
    )

    tile_height = (
        CELL_HEIGHT + 35
    )

    sheet_width = (
        columns * tile_width
        + PADDING
    )

    sheet_height = (
        rows * tile_height
        + PADDING
    )

    sheet = np.full(
        (
            sheet_height,
            sheet_width,
        ),
        BACKGROUND,
        dtype=np.uint8,
    )

    # --------------------------------------------------------
    # Cluster title
    # --------------------------------------------------------

    draw_text(
        sheet,
        cluster_name,
        (10, 20),
        0.55,
    )

    # --------------------------------------------------------
    # Candidates
    # --------------------------------------------------------

    for index, image_path in enumerate(
        image_paths
    ):

        image = load_image(
            image_path
        )

        if image is None:
            continue

        image = normalize_image(
            image
        )

        row = index // columns
        column = index % columns

        x = (
            PADDING
            + column * tile_width
        )

        y = (
            PADDING
            + 25
            + row * tile_height
        )

        sheet[
            y:y + CELL_HEIGHT,
            x:x + CELL_WIDTH,
        ] = image

        # Candidate index
        draw_text(
            sheet,
            str(index + 1),
            (x + 3, y + CELL_HEIGHT + 15),
            0.4,
        )

    return sheet


# ============================================================
# CREATE SUMMARY SHEET
# ============================================================

def create_summary_sheet(
    cluster_information: list[dict],
) -> np.ndarray:
    """
    Create a summary image containing cluster statistics.
    """

    width = 900

    row_height = 40

    header_height = 70

    height = (
        header_height
        + len(cluster_information)
        * row_height
        + 20
    )

    sheet = np.full(
        (
            height,
            width,
        ),
        BACKGROUND,
        dtype=np.uint8,
    )

    # Title
    draw_text(
        sheet,
        "DIGIT CLUSTER SUMMARY",
        (25, 35),
        0.8,
    )

    # Header
    header_y = 65

    draw_text(
        sheet,
        "CLUSTER",
        (25, header_y),
        0.55,
    )

    draw_text(
        sheet,
        "TOTAL",
        (180, header_y),
        0.55,
    )

    draw_text(
        sheet,
        "INSPECTED",
        (300, header_y),
        0.55,
    )

    draw_text(
        sheet,
        "DIRECTORY",
        (500, header_y),
        0.55,
    )

    # Rows
    for index, information in enumerate(
        cluster_information
    ):

        y = (
            header_height
            + index * row_height
        )

        cluster_name = information[
            "cluster"
        ]

        total = information[
            "total"
        ]

        inspected = information[
            "inspected"
        ]

        directory = information[
            "directory"
        ]

        draw_text(
            sheet,
            cluster_name,
            (25, y),
            0.5,
        )

        draw_text(
            sheet,
            str(total),
            (180, y),
            0.5,
        )

        draw_text(
            sheet,
            str(inspected),
            (300, y),
            0.5,
        )

        draw_text(
            sheet,
            directory,
            (500, y),
            0.5,
        )

    return sheet


# ============================================================
# SAVE CLUSTER SHEETS
# ============================================================

def process_cluster(
    cluster_dir: Path,
) -> dict:

    images = find_images(
        cluster_dir
    )

    if not images:
        print(
            f"WARNING: "
            f"No images in {cluster_dir.name}"
        )

        return {
            "cluster": cluster_dir.name,
            "total": 0,
            "inspected": 0,
            "directory": cluster_dir.name,
        }

    selected_images = images[
        :MAX_IMAGES_PER_CLUSTER
    ]

    sheet = create_contact_sheet(
        cluster_dir.name,
        selected_images,
    )

    output_path = (
        OUTPUT_DIR
        / f"{cluster_dir.name}.png"
    )

    cv2.imwrite(
        str(output_path),
        sheet,
    )

    return {
        "cluster": cluster_dir.name,
        "total": len(images),
        "inspected": len(selected_images),
        "directory": cluster_dir.name,
    }


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    print("=" * 60)
    print("DIGIT CLUSTER INSPECTION")
    print("=" * 60)

    print()
    print(
        f"Input directory : "
        f"{INPUT_DIR.resolve()}"
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    cluster_directories = (
        find_cluster_directories()
    )

    print(
        f"Clusters found  : "
        f"{len(cluster_directories)}"
    )

    print()

    cluster_information = []

    # --------------------------------------------------------
    # Process every cluster
    # --------------------------------------------------------

    for cluster_dir in cluster_directories:

        information = process_cluster(
            cluster_dir
        )

        cluster_information.append(
            information
        )

        print(
            f"{information['cluster']:12s}"
            f" : "
            f"{information['total']:3d} candidates"
            f" | inspected "
            f"{information['inspected']:3d}"
        )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    summary = create_summary_sheet(
        cluster_information
    )

    summary_path = (
        OUTPUT_DIR
        / "cluster_summary.png"
    )

    cv2.imwrite(
        str(summary_path),
        summary,
    )

    # --------------------------------------------------------
    # Save text report
    # --------------------------------------------------------

    report_path = (
        OUTPUT_DIR
        / "cluster_summary.txt"
    )

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        file.write(
            "DIGIT CLUSTER SUMMARY\n"
        )

        file.write(
            "=" * 60
            + "\n\n"
        )

        for information in (
            cluster_information
        ):

            file.write(
                f"{information['cluster']} : "
                f"{information['total']} candidates | "
                f"inspected "
                f"{information['inspected']}\n"
            )

    print()
    print("-" * 60)
    print("CLUSTER INSPECTION COMPLETE")
    print("-" * 60)

    print(
        f"Output directory:\n"
        f"{OUTPUT_DIR.resolve()}"
    )

    print()
    print(
        "Generated files:"
    )

    print(
        "  cluster_summary.png"
    )

    print(
        "  cluster_summary.txt"
    )

    print(
        "  cluster_XX.png for each cluster"
    )

    print("=" * 60)


if __name__ == "__main__":
    main()