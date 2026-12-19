# Mathematical formulas

- Forward difference: `f'(x) ≈ (f(x+h)-f(x))/h`
- Central difference: `f'(x) ≈ (f(x+h)-f(x-h))/(2h)`
- Chain rule: `df/dx = (df/du)(du/dx)`
- Gradient descent: `θₙ₊₁ = θₙ - α∇J(θₙ)`
- Linear regression: `ŷ = wx + b`
- MSE: `J(w,b) = (1/n) Σ(yᵢ - (wxᵢ+b))²`
- MSE weight gradient: `(2/n)Σxᵢ(wxᵢ+b-yᵢ)`
- MSE bias gradient: `(2/n)Σ(wxᵢ+b-yᵢ)`
- Two-dimensional update: `xₙ₊₁=xₙ-α∂f/∂x`, `yₙ₊₁=yₙ-α∂f/∂y`
