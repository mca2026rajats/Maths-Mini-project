# Gradient Descent Lab

An interactive educational mini-project for exploring derivatives, gradient descent, learning rates, and linear regression. The client application runs without a backend; a separate NumPy script reproduces the experiment outputs used in the report.

## Project details

- Project 8 · MCA First Year
- Subject: Mathematical Foundations with Python
- Group roll number range: 46–53
- Category: Machine Learning and Mathematical Optimization

## Student details

- Name: RAJAT SONAR
- Roll number: 150097926049
- PDF: [Student details cover sheet](deliverables/report/Student_Details_Rajat_Sonar.pdf)

## Live project

[Open the deployed Gradient Descent Lab](https://maths-mini-project-f80q4d4zn-rajat-9b63.vercel.app/)

## Objectives

Understand analytical and numerical derivatives, the chain rule, gradients, convexity, learning-rate behavior, convergence, and batch/stochastic/mini-batch optimization. Fit a regression line and analyze actual computed losses.

## Technology stack

React, TypeScript, Vite, Recharts, Lucide React, NumPy, Matplotlib, CSV, and Markdown. The UI calculations are client-side; Python independently generates reproducible experiment artifacts. No database or API is required.

## Requirements and installation

- Node.js 20 or later and npm
- Python 3.10 or later
- Python packages listed in `requirements.txt` (NumPy and Matplotlib are used by the script; pandas is included for optional dataset analysis)

From the project root on a fresh machine:

```bash
npm install
npm run dev
```

Open the local URL printed by Vite. For a production bundle, run `npm run build`; preview it with `npm run preview`.

Python setup and artifact generation:

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python deliverables/python/gradient_descent.py
```

The script writes generated figures, analysis, CSV results, and the PDF report beneath `deliverables/`.

## Features

- Dashboard and learning objectives
- Function Explorer for convex and non-convex functions
- Analytical, forward-difference, and central-difference comparison
- Chain rule calculation for `(3x + 2)^2`
- One-variable gradient descent simulator with run, step, reset, and loss tracking
- Learning-rate playground with computed comparison trajectories
- Linear regression with editable and resettable observations
- Batch, stochastic, and mini-batch comparison with configurable seed and batch size
- Theory glossary with formulas and machine-learning applications
- Responsive layout and light/dark themes

## Folder structure

```text
src/                         React application and styles
deliverables/dataset/        Source CSV and data dictionary
deliverables/python/         NumPy implementation and notebook
deliverables/results/        Generated plots, metrics, and analysis
deliverables/report/         Academic report and student details PDFs
deliverables/demo/           Demonstration script and viva answers
```

## Notebook

Open `deliverables/python/gradient_descent_lab.ipynb` in Jupyter Notebook or JupyterLab. Run all cells from top to bottom. It contains explanations, formulas, and code corresponding to the Python script.

## Screenshots

Run the application, capture screenshots of the Dashboard, Gradient Descent Simulator, and Regression Lab, then add them to a `screenshots/` folder and link them here. No screenshots are bundled because the app has not been launched in a browser as part of this source package.

## Academic deliverables

See `deliverables/` for the dataset, executable experiments, generated results and figures, four-page report, student details cover sheet, demo plan, and 35 viva questions. Student names and individual roll numbers are left editable in the academic report.
