# Five-minute live demonstration

## 0:00–0:40 — Introduction
- Open **Dashboard** and point out the project title and learning path.
- Explain: “Gradient descent repeatedly adjusts parameters in the direction that reduces a model's loss. This lab makes the derivative and each update visible.”

## 0:40–1:20 — Function Explorer and Derivative Calculator
- Open **Function Explorer**; select **Quartic landscape**. Explain that its multiple valleys make it non-convex.
- Open **Derivative Calculator**; choose the quartic, set x near 2.25 and h near 0.1. Compare the analytical slope with forward and central difference estimates. Reduce h and note that numerical error changes.

## 1:20–2:00 — Chain Rule Lab
- Open **Chain Rule Lab** and move the x slider.
- Follow x → u = 3x + 2 → f = u². Explain that the outer derivative 2u is multiplied by the inner derivative 3, giving f′(x)=6(3x+2).

## 2:00–3:10 — Gradient Descent Simulator
- Select **Square bowl**, set start x = 4, learning rate = 0.15, and 20 iterations.
- Click **Run**. Point out the changing loss, coordinates, and iteration table.
- Click **Reset**, then **Step** twice to show single-step updates. Explain xₙ₊₁=xₙ−αf′(xₙ).

## 3:10–4:00 — Learning Rate Playground
- Keep the square bowl and use the comparison chart.
- Explain the three generated curves: α=0.03 takes small steps, α=0.15 makes faster progress, and α=0.70 can cross the minimum and oscillate. Raise the selected rate above 1 to demonstrate instability for this quadratic.

## 4:00–4:40 — Regression and algorithms
- Open **Regression Lab** and show the study-hours dataset, fitted line, MSE, and loss curve.
- Open **Algorithm Comparison**. Explain that batch uses all rows per update, stochastic uses one row, and mini-batch uses a small group. Mention that the seed makes the shuffled comparison repeatable.

## 4:40–5:00 — Close
- Summarize: derivatives give update direction, learning rate controls step size, and the three algorithms trade update cost against gradient noise.
- Mention that the Python script reproduces the experiment figures and report from the included CSV.
