# Viva questions and short answers

1. **What is gradient descent?** An iterative method that updates parameters opposite the gradient to reduce an objective.
2. **What is a derivative?** The instantaneous rate of change of a function.
3. **What does a derivative represent geometrically?** The slope of the tangent line at a point.
4. **What is a partial derivative?** A derivative with respect to one variable while other variables are held constant.
5. **What is a gradient vector?** A vector containing all partial derivatives of a function.
6. **Which way does the gradient point?** Toward the direction of steepest increase.
7. **Why does gradient descent subtract the gradient?** Subtraction moves parameters toward decreasing objective values.
8. **What is the chain rule?** The derivative of a composition is the outer derivative times the inner derivative.
9. **What is the derivative of (3x+2)²?** 6(3x+2).
10. **What is a convex function?** A function whose line segments lie above or on its graph; any local minimum is global.
11. **What is a non-convex function?** A function that may have multiple local minima and maxima.
12. **What is a loss function?** A numerical measure of model prediction error.
13. **What is MSE?** The average of squared differences between actual and predicted values.
14. **Why square regression errors?** Squaring prevents sign cancellation and penalizes larger errors more.
15. **What is the learning rate?** The scale of each gradient update.
16. **What happens if the learning rate is too small?** Convergence can be very slow.
17. **What can a learning rate that is too large do?** Cause oscillation or divergence.
18. **What is convergence?** The updates approach a stable solution or stationary region.
19. **What is divergence?** Updates move away from a stable solution, often with growing loss.
20. **What is linear regression?** A model that predicts a numeric outcome from a weighted sum of inputs.
21. **What do w and b mean in y=wx+b?** w is the slope/weight and b is the intercept/bias.
22. **What is analytical differentiation?** Finding a derivative exactly using calculus rules.
23. **What is numerical differentiation?** Estimating a derivative from nearby function values.
24. **How does central difference differ from forward difference?** It samples on both sides of x and is usually more accurate for the same small step.
25. **What is NumPy used for in this project?** Efficient numerical arrays and vectorized gradient calculations.
26. **What is Batch Gradient Descent?** Each update uses the complete training dataset.
27. **What is Stochastic Gradient Descent?** Each update uses one training example.
28. **What is Mini-batch Gradient Descent?** Each update uses a small subset of training examples.
29. **Why set a random seed?** To make randomized data ordering reproducible.
30. **What is an optimization path?** The sequence of parameter values visited during updates.
31. **What does the project use as its regression dataset?** Eight study-hours and marks observations, from 1 to 8 hours.
32. **How are the browser plots calculated?** They use function values and iterative updates computed in TypeScript in the browser.
33. **How does the Python script relate to the application?** It independently reproduces the math experiments and generates submission artifacts.
34. **Why is the project’s marks dataset limited?** Eight observations are useful for teaching but too few for general claims or causal conclusions.
35. **Does a zero gradient always mean a global minimum?** No; it can also be a local maximum or saddle point, especially in non-convex functions.
