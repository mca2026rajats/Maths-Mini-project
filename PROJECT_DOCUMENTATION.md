# Project documentation

## Architecture

The frontend is a standalone Vite application. `src/App.tsx` contains the module navigation and browser-side numerical experiments. Recharts draws charts using calculated data. The Python pipeline reads the supplied CSV, evaluates derivatives, runs 1D/2D optimization and regression variants, then writes plots, CSV output, analysis, and the PDF.

## Mathematical conventions

For a scalar objective J and parameter vector θ, the update is θ ← θ − α∇J(θ). Regression MSE is mean((y − (wx+b))²); its gradients are mean(2x(wx+b−y)) and mean(2(wx+b−y)). The step size α is held fixed in the supplied comparisons.

## Reproducibility

The canonical dataset is `deliverables/dataset/study_hours_marks.csv`. The Python experiment seed is 46. The Python script is the authoritative source for the reported numerical comparisons and generated report. The UI exposes interactive parameters and computes outcomes live.

## Limitations

The teaching dataset has eight observations. Basic gradient descent has no adaptive step-size schedule, feature scaling, regularization, or stopping criterion beyond fixed iterations. Non-convex objectives can contain stationary points that are not global minima.
