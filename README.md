# 🌡️ Temperature Outlier Detection System

## Project Overview
This project is a Python-based Temperature Outlier Detection System that analyses temperature readings and identifies unusual temperature behaviour using statistical methods and machine learning.

## Project Features
- CSV file upload
- Temperature data preprocessing
- Missing data identification
- Mean, Median and Mode calculation
- Standard deviation calculation
- Three-Sigma limit calculation
- Statistical outlier detection
- Temperature graph visualization
- Normal readings displayed in Blue
- Outliers displayed in Red
- Missing data displayed as gaps
- Machine learning using Isolation Forest
- Downloadable analysis results

## Technologies Used
- Python
- Streamlit
- Pandas
- NumPy
- Plotly
- Scikit-learn

## Project Workflow
1. Upload temperature CSV file.
2. Read and clean the data.
3. Handle missing temperature values.
4. Calculate statistical measurements.
5. Calculate upper and lower 3-Sigma limits.
6. Identify temperature outliers.
7. Apply Isolation Forest machine learning.
8. Visualize temperature readings.
9. Download the final analysis results.

## Dataset Format

The input CSV should contain two columns:

| Time | Temperature |
|------|-------------|
| 1    | 24.1        |
| 2    | 24.4        |
| 3    | 24.8        |
| 4    | 25.0        |

## Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in your terminal.

## Machine Learning
The project uses the Isolation Forest algorithm to identify unusual temperature patterns.

## Author
Developed as part of an internship learning project.

## Project Status
Completed Prototype.
