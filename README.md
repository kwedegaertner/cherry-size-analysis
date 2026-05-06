# Cherry Fruit Size Analysis

This repository contains a Python script for detecting and measuring individual cherries in images using classical image processing methods.

The workflow uses OpenCV to:
- detect a U.S. quarter as a scale reference
- identify red cherry regions using HSV color thresholding
- filter candidate cherries using contour area and circularity
- calculate cherry area and equivalent diameter in pixels and millimeters
- save annotated detection images, binary masks, summary images, a CSV file, and a text summary report

This project does not use deep learning.

## Repository structure

```text
Cherry_Size_Analysis/
├── cherry_fruit_measure_size.py
├── README.md
├── requirements.txt
├── .gitignore
└── CherryPics/
    ├── IMG_1.jpg
    ├── IMG_2.jpg
    └── ...
```

After running the script, output files are saved to:

```text
Analysis_Results/
```

## Installation

Clone the repository or download the files, then install the required Python packages:

```bash
pip install -r requirements.txt
```

## Usage

Place the cherry images in the `CherryPics` folder.

Then run:

```bash
python cherry_fruit_measure_size.py
```

By default, the script expects this input folder:

```text
CherryPics
```

and saves results to:

```text
Analysis_Results
```

If using the command-line version of the script, custom folders can be specified with:

```bash
python cherry_fruit_measure_size.py --input CherryPics --output Analysis_Results
```

## Outputs

For each image, the script saves:

- annotated detection image showing detected cherries and the quarter
- binary mask image used for cherry detection
- summary image with basic measurement information

The script also creates:

- `cherry_measurements.csv`
- `analysis_summary.txt`

## Output columns

The CSV file includes:

- `image_id`
- `cherry_number`
- `area_pixels`
- `area_mm2`
- `diameter_pixels`
- `diameter_mm`
- `center_x`
- `center_y`

## Scale reference

A U.S. quarter is used as the scale reference. The script assumes a quarter diameter of:

```text
24.26 mm
```

If the quarter is not detected in an image, measurements for that image are reported in pixels only.

## Notes

This method works best when:
- cherries are photographed on a light or white background
- the quarter is visible in the image
- lighting and camera distance are relatively consistent
- cherries are not heavily shadowed or overlapping

Because this is a rule-based image processing approach, some cherries may be missed if they are very dark, strongly shadowed, touching other cherries, or outside the red color threshold.
