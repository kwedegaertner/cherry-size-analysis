"""
Cherry Fruit Size Measurement

This script detects cherry fruit in images using classical image processing,
uses a US quarter as a scale reference, and exports fruit measurements.

Default folder structure:
    project_folder/
    ├── cherry_fruit_measure_size.py
    ├── CherryPics/
    └── Analysis_Results/

Run from the project folder:
    python cherry_fruit_measure_size.py

Optional custom paths:
    python cherry_fruit_measure_size.py --input "path/to/images" --output "path/to/results"
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


# ============================================================
# DEFAULT PATHS
# ============================================================
# These are relative paths so the script works after cloning from GitHub.
# Put your images in the CherryPics folder unless you pass a custom path.
DEFAULT_INPUT_FOLDER = "CherryPics"
DEFAULT_OUTPUT_FOLDER = "Analysis_Results"


class CherryAnalyzer:
    """Detect and measure cherries in a folder of images."""

    def __init__(self, input_folder: str | Path, output_folder: str | Path):
        self.input_folder = Path(input_folder)
        self.output_folder = Path(output_folder)
        self.quarter_diameter_mm = 24.26  # US quarter diameter in mm

        self.output_folder.mkdir(parents=True, exist_ok=True)

    def find_quarter(self, image: np.ndarray):
        """Detect a US quarter using Hough circle detection."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (9, 9), 2)

        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=80,
            param1=50,
            param2=25,
            minRadius=45,
            maxRadius=250,
        )

        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            height, width = gray.shape

            for x, y, r in circles:
                if x < width // 2 and y < height // 2:
                    return x, y, r * 2

        return None, None, None

    def find_cherries(self, image: np.ndarray):
        """Detect cherry contours using HSV red thresholding and shape filtering."""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        lower_red1 = np.array([0, 70, 50])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([170, 70, 50])
        upper_red2 = np.array([180, 255, 255])

        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        red_mask = cv2.bitwise_or(mask1, mask2)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cleaned_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)
        cleaned_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(
            cleaned_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        cherries = []
        height, width = image.shape[:2]

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 300:
                continue

            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0:
                continue

            circularity = 4 * np.pi * area / (perimeter**2)
            if circularity < 0.65:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            if x <= 5 or y <= 5 or (x + w) >= width - 5 or (y + h) >= height - 5:
                continue

            center, radius = cv2.minEnclosingCircle(contour)
            equiv_diameter = np.sqrt(4 * area / np.pi)

            cherries.append(
                {
                    "contour": contour,
                    "area_pixels": area,
                    "center": center,
                    "radius": radius,
                    "equiv_diameter_pixels": equiv_diameter,
                    "bounding_box": (x, y, w, h),
                }
            )

        return cherries, cleaned_mask

    def pixels_to_mm(self, pixel_measurement: float, quarter_diameter_pixels: float | None):
        """Convert a pixel measurement to millimeters using the quarter diameter."""
        if quarter_diameter_pixels is None:
            return None

        pixels_per_mm = quarter_diameter_pixels / self.quarter_diameter_mm
        return pixel_measurement / pixels_per_mm

    def process_image(self, image_path: Path):
        """Process one image and save detection outputs."""
        print(f"Processing {image_path}...")
        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Could not load image: {image_path}")
            return None

        image_id = image_path.stem

        quarter_x, quarter_y, quarter_diameter_pixels = self.find_quarter(image)
        cherries, mask = self.find_cherries(image)

        result_image = image.copy()

        if quarter_x is not None:
            cv2.circle(
                result_image,
                (quarter_x, quarter_y),
                int(quarter_diameter_pixels // 2),
                (255, 0, 0),
                3,
            )
            cv2.putText(
                result_image,
                "Quarter",
                (quarter_x - 30, quarter_y - 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 0),
                2,
            )

        image_results = []

        for i, cherry in enumerate(cherries, start=1):
            area_mm2 = None
            diameter_mm = None

            if quarter_diameter_pixels is not None:
                diameter_mm = self.pixels_to_mm(
                    cherry["equiv_diameter_pixels"],
                    quarter_diameter_pixels,
                )
                area_mm2 = (
                    self.pixels_to_mm(
                        np.sqrt(cherry["area_pixels"]),
                        quarter_diameter_pixels,
                    )
                    ** 2
                )

            center = (int(cherry["center"][0]), int(cherry["center"][1]))

            cv2.drawContours(result_image, [cherry["contour"]], -1, (0, 255, 0), 2)
            cv2.circle(result_image, center, 3, (0, 0, 255), -1)
            cv2.putText(
                result_image,
                f"C{i}",
                (center[0] + 10, center[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )

            image_results.append(
                {
                    "image_id": image_id,
                    "cherry_number": i,
                    "area_pixels": cherry["area_pixels"],
                    "area_mm2": area_mm2,
                    "diameter_pixels": cherry["equiv_diameter_pixels"],
                    "diameter_mm": diameter_mm,
                    "center_x": cherry["center"][0],
                    "center_y": cherry["center"][1],
                }
            )

        output_base = self.output_folder / image_id

        cv2.imwrite(str(output_base.with_name(f"{image_id}_detections.jpg")), result_image)
        cv2.imwrite(str(output_base.with_name(f"{image_id}_mask.jpg")), mask)

        summary_img = self.create_summary_image(
            image,
            image_results,
            quarter_diameter_pixels,
        )
        cv2.imwrite(str(output_base.with_name(f"{image_id}_summary.jpg")), summary_img)

        print(f"Found {len(cherries)} cherries in {image_id}")
        return image_results

    def create_summary_image(
        self,
        original_image: np.ndarray,
        cherry_results: list[dict],
        quarter_diameter_pixels: float | None,
    ):
        """Create an image summary with basic measurement information."""
        height, width = original_image.shape[:2]
        summary_height = height + 300

        summary_img = np.ones((summary_height, width, 3), dtype=np.uint8) * 255
        summary_img[:height, :width] = original_image

        y_offset = height + 30
        line_height = 20

        cv2.putText(
            summary_img,
            "Cherry Analysis Results",
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 0),
            2,
        )
        y_offset += line_height * 2

        if quarter_diameter_pixels:
            scale_text = (
                f"Scale: Quarter = {quarter_diameter_pixels:.1f} pixels = "
                f"{self.quarter_diameter_mm} mm"
            )
        else:
            scale_text = "Scale: Quarter not detected. Measurements in pixels only."

        cv2.putText(
            summary_img,
            scale_text,
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
        )
        y_offset += line_height * 2

        cv2.putText(
            summary_img,
            f"Cherries detected: {len(cherry_results)}",
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2,
        )
        y_offset += line_height * 2

        for cherry in cherry_results[:8]:
            if cherry["diameter_mm"]:
                text = f"Cherry {cherry['cherry_number']}: {cherry['diameter_mm']:.1f} mm diameter"
            else:
                text = f"Cherry {cherry['cherry_number']}: {cherry['diameter_pixels']:.1f} pixels diameter"

            cv2.putText(
                summary_img,
                text,
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 0, 0),
                1,
            )
            y_offset += line_height

        if len(cherry_results) > 8:
            cv2.putText(
                summary_img,
                f"... and {len(cherry_results) - 8} more cherries",
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 0, 0),
                1,
            )

        return summary_img

    def analyze_folder(self):
        """Analyze every supported image in the input folder."""
        print(f"Starting analysis of folder: {self.input_folder}")

        if not self.input_folder.exists():
            print(f"Input folder does not exist: {self.input_folder}")
            return

        image_files = sorted(
            [
                path
                for path in self.input_folder.iterdir()
                if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
            ]
        )

        if not image_files:
            print("No image files found in the specified folder.")
            return

        print(f"Found {len(image_files)} images to process")

        all_results = []

        for image_path in image_files:
            results = self.process_image(image_path)
            if results:
                all_results.extend(results)

        if all_results:
            df = pd.DataFrame(all_results)
            csv_path = self.output_folder / "cherry_measurements.csv"
            df.to_csv(csv_path, index=False)

            print(f"Results saved to: {csv_path}")
            self.create_summary_report(df)

        print("Analysis complete!")

    def create_summary_report(self, df: pd.DataFrame):
        """Save a text summary of the analysis."""
        report_path = self.output_folder / "analysis_summary.txt"

        with report_path.open("w", encoding="utf-8") as f:
            f.write("Cherry Size Analysis Summary\n")
            f.write("=" * 40 + "\n\n")
            f.write(f"Analysis date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total images processed: {df['image_id'].nunique()}\n")
            f.write(f"Total cherries detected: {len(df)}\n\n")

            if "diameter_mm" in df.columns and df["diameter_mm"].notna().any():
                f.write("Size Statistics (mm):\n")
                f.write("-" * 20 + "\n")

                valid_diameters = df["diameter_mm"].dropna()

                f.write(f"Mean diameter: {valid_diameters.mean():.2f} mm\n")
                f.write(f"Median diameter: {valid_diameters.median():.2f} mm\n")
                f.write(f"Min diameter: {valid_diameters.min():.2f} mm\n")
                f.write(f"Max diameter: {valid_diameters.max():.2f} mm\n")
                f.write(f"Standard deviation: {valid_diameters.std():.2f} mm\n\n")

            f.write("Per-image summary:\n")
            f.write("-" * 20 + "\n")

            for image_id in sorted(df["image_id"].unique()):
                image_cherries = df[df["image_id"] == image_id]
                f.write(f"{image_id}: {len(image_cherries)} cherries detected\n")

        print(f"Summary report saved to: {report_path}")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Detect and measure cherry fruit size from image files."
    )
    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT_FOLDER,
        help=f"Folder containing input images. Default: {DEFAULT_INPUT_FOLDER}",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_FOLDER,
        help=f"Folder where output files will be saved. Default: {DEFAULT_OUTPUT_FOLDER}",
    )

    return parser.parse_args()


def main():
    """Run the cherry analysis."""
    args = parse_args()
    analyzer = CherryAnalyzer(args.input, args.output)
    analyzer.analyze_folder()


if __name__ == "__main__":
    main()
