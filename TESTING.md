# Testing and validation record

Run the checks from the project root after generating outputs:

```bash
python deliverables/python/gradient_descent.py
python deliverables/python/validate_project.py
npm run build
```

## Validation performed

- Python experiment generator completed and produced four plots, a results CSV, analysis, and a four-page PDF.
- The generated PDF was rendered with Poppler and visually reviewed. It contains the title page, methods, plotted results, results table, limitations, conclusion, and future scope.
- Python correctness checks cover CSV row count, duplicate/missing data, numerical derivative accuracy, the chain rule, decreasing loss on a convex 1D and 2D objective, divergence for a large step, and expected update counts for batch, SGD, and mini-batch regression.
- The notebook file is valid JSON and its code cells can be syntax-compiled as Python.

## Environment limitation

The production frontend build could not be completed in this environment because npm could not resolve `registry.npmjs.org` (`ENOTFOUND`) and the dependencies are not present locally. On a connected machine, run `npm install` followed by `npm run build`.
