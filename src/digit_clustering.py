"""
Cluster digit candidates by visual similarity.

This step does NOT assign digit labels yet.
It groups visually similar candidates so that
representative samples can be inspected and labelled.

No Tesseract required.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_DIR = Path(
    "data/output/digit_candidates"
)

OUTPUT_DIR = Path(
    "data/output/digit_clusters"
)

IMAGE_SIZE = (40, 60)

# Number of clusters.
#
# We deliberately use more than 10 because:
# - different digits may have multiple appearances
# - empty cells may exist
# - noise/artifacts may exist
#
N_CLUSTERS = 20

SUPPORTED_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".webp",
}


# ============================================================
# IMAGE DISCOVERY
# ============================================================

def find_images() -> list[Path]:

    if not INPUT_DIR.exists():
        raise FileNotFoundError(
            f"Input directory not found:\n"
            f"{INPUT_DIR.resolve()}"
        )

    images = sorted(
        path
        for path in INPUT_DIR.rglob("*")
        if (
            path.is_file()
            and path.suffix.lower()
            in SUPPORTED_EXTENSIONS
        )
    )

    return images


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_image(
    image: np.ndarray,
) -> np.ndarray:

    if image is None or image.size == 0:
        raise ValueError(
            "Empty image."
        )

    if len(image.shape) == 3:
        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY,
        )

    # Resize.
    image = cv2.resize(
        image,
        IMAGE_SIZE,
        interpolation=cv2.INTER_AREA,
    )

    # Normalize intensity.
    image = cv2.normalize(
        image,
        None,
        0,
        255,
        cv2.NORM_MINMAX,
    )

    return image


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(
    image: np.ndarray,
) -> np.ndarray:

    normalized = normalize_image(
        image
    )

    # Binary representation.
    _, binary = cv2.threshold(
        normalized,
        0,
        255,
        cv2.THRESH_BINARY
        + cv2.THRESH_OTSU,
    )

    # Make foreground white.
    border = np.concatenate(
        [
            binary[0, :],
            binary[-1, :],
            binary[:, 0],
            binary[:, -1],
        ]
    )

    if np.mean(border) > 127:
        binary = cv2.bitwise_not(
            binary
        )

    binary = (
        binary.astype(
            np.float32
        )
        / 255.0
    )

    # Pixel features.
    pixels = binary.flatten()

    # Horizontal projection.
    horizontal = np.mean(
        binary,
        axis=1,
    )

    # Vertical projection.
    vertical = np.mean(
        binary,
        axis=0,
    )

    return np.concatenate(
        [
            pixels,
            horizontal,
            vertical,
        ]
    )


# ============================================================
# LOAD FEATURES
# ============================================================

def load_features(
    images: list[Path],
) -> tuple[list[Path], np.ndarray]:

    valid_paths: list[Path] = []
    features: list[np.ndarray] = []

    for path in images:

        image = cv2.imread(
            str(path),
            cv2.IMREAD_GRAYSCALE,
        )

        if image is None:
            continue

        try:
            feature = extract_features(
                image
            )
        except Exception:
            continue

        valid_paths.append(path)
        features.append(feature)

    if not features:
        raise RuntimeError(
            "Could not extract features "
            "from candidate images."
        )

    return (
        valid_paths,
        np.asarray(
            features,
            dtype=np.float32,
        ),
    )


# ============================================================
# K-MEANS CLUSTERING
# ============================================================

def cluster_features(
    features: np.ndarray,
) -> np.ndarray:

    cluster_count = min(
        N_CLUSTERS,
        len(features),
    )

    criteria = (
        cv2.TERM_CRITERIA_EPS
        + cv2.TERM_CRITERIA_MAX_ITER,
        100,
        0.2,
    )

    compactness, labels, centers = (
        cv2.kmeans(
            features,
            cluster_count,
            None,
            criteria,
            20,
            cv2.KMEANS_PP_CENTERS,
        )
    )

    print(
        f"K-means compactness : "
        f"{compactness:.4f}"
    )

    return (
        labels.flatten(),
        centers,
    )


# ============================================================
# CREATE CLUSTER DIRECTORY
# ============================================================

def create_cluster_directories(
    cluster_count: int,
) -> None:

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for cluster_id in range(
        cluster_count
    ):

        (
            OUTPUT_DIR
            / f"cluster_{cluster_id:02d}"
        ).mkdir(
            parents=True,
            exist_ok=True,
        )


# ============================================================
# SAVE CLUSTER MEMBERS
# ============================================================

def save_cluster_members(
    images: list[Path],
    labels: np.ndarray,
) -> None:

    for image_path, label in zip(
        images,
        labels,
    ):

        cluster_dir = (
            OUTPUT_DIR
            / f"cluster_{int(label):02d}"
        )

        destination = (
            cluster_dir
            / image_path.name
        )

        image = cv2.imread(
            str(image_path)
        )

        if image is None:
            continue

        cv2.imwrite(
            str(destination),
            image,
        )


# ============================================================
# CREATE REPRESENTATIVE IMAGES
# ============================================================

def save_cluster_centers(
    centers: np.ndarray,
) -> None:

    center_dir = (
        OUTPUT_DIR
        / "centers"
    )

    center_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for cluster_id, center in enumerate(
        centers
    ):

        feature_size = (
            IMAGE_SIZE[0]
            * IMAGE_SIZE[1]
        )

        pixel_features = center[
            :feature_size
        ]

        image = (
            pixel_features
            .reshape(
                IMAGE_SIZE[1],
                IMAGE_SIZE[0],
            )
            * 255
        )

        image = np.clip(
            image,
            0,
            255,
        ).astype(
            np.uint8
        )

        output_path = (
            center_dir
            / f"cluster_{cluster_id:02d}.png"
        )

        cv2.imwrite(
            str(output_path),
            image,
        )


# ============================================================
# PRINT SUMMARY
# ============================================================

def print_summary(
    labels: np.ndarray,
) -> None:

    print()
    print(
        "-" * 60
    )
    print(
        "CLUSTER SUMMARY"
    )
    print(
        "-" * 60
    )

    unique, counts = np.unique(
        labels,
        return_counts=True,
    )

    for cluster_id, count in zip(
        unique,
        counts,
    ):

        print(
            f"Cluster {int(cluster_id):02d}"
            f" : {int(count):4d} candidates"
        )


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    print("=" * 60)
    print("DIGIT CANDIDATE CLUSTERING")
    print("=" * 60)

    print()
    print(
        f"Input:\n"
        f"{INPUT_DIR.resolve()}"
    )

    images = find_images()

    if not images:
        raise RuntimeError(
            "No candidate images found."
        )

    print()
    print(
        f"Images found : {len(images)}"
    )

    # --------------------------------------------------------
    # Extract features.
    # --------------------------------------------------------

    valid_images, features = (
        load_features(images)
    )

    print(
        f"Valid images : "
        f"{len(valid_images)}"
    )

    print(
        f"Feature size : "
        f"{features.shape[1]}"
    )

    # --------------------------------------------------------
    # Cluster.
    # --------------------------------------------------------

    labels, centers = (
        cluster_features(
            features
        )
    )

    # --------------------------------------------------------
    # Create directories.
    # --------------------------------------------------------

    create_cluster_directories(
        centers.shape[0]
    )

    # --------------------------------------------------------
    # Save cluster members.
    # --------------------------------------------------------

    save_cluster_members(
        valid_images,
        labels,
    )

    # --------------------------------------------------------
    # Save centers.
    # --------------------------------------------------------

    save_cluster_centers(
        centers
    )

    # --------------------------------------------------------
    # Summary.
    # --------------------------------------------------------

    print_summary(
        labels
    )

    print()
    print("=" * 60)
    print(
        "DIGIT CANDIDATE CLUSTERING COMPLETE"
    )
    print("=" * 60)

    print(
        f"Output:\n"
        f"{OUTPUT_DIR.resolve()}"
    )


if __name__ == "__main__":
    main()