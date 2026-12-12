# Task 1 - General Machine Learning Knowledge

## 1. Features and Labels

A **feature** is an input characteristic used by a Machine Learning model to make predictions.

A **label** is the expected output or correct answer that the model tries to predict in supervised learning.

**Example - House price prediction:**

We want to predict the price of a house based on its characteristics.

- Features: house area, number of rooms, location.
- Label: actual house price.

During training, the model learns the relationship between the features and the corresponding labels.

## 2. Overfitting

**Overfitting** occurs when a model learns the training data too closely, including noise and irrelevant patterns, instead of learning relationships that generalize well to new data.

As a result, the model performs well on the training dataset but poorly on unseen data.

**Example:**

A polynomial regression model with a very high degree may fit almost every training point perfectly. However, its predictions on new samples may be inaccurate.

Overfitting can often be reduced by using more training data, regularization, or a less complex model.

## 3. Gradient and Gradient Descent

A **gradient** is a vector of partial derivatives that indicates the direction of the steepest local increase of a differentiable function.

In Machine Learning, gradients are commonly calculated from a loss function, which measures prediction errors.

**Gradient descent** is an optimization algorithm that repeatedly updates model parameters in the opposite direction of the gradient to reduce the loss.

The update rule is:

\[
\theta_{new} = \theta_{old} - \alpha \nabla L(\theta_{old})
\]

Where:
- \(\theta\): model parameters.
- \(\alpha\): learning rate.
- \(L\): loss function.
- \(\nabla L\): gradient of the loss.

**Example:**

When training linear regression, gradient descent can adjust the slope and intercept of the prediction line to reduce the mean squared error.

## 4. Hyperparameters

**Hyperparameters** are configuration values chosen before or during the training procedure, rather than learned directly as ordinary model parameters.

They control the model structure or the learning process.

**Examples:**
- Learning rate in gradient descent.
- Maximum depth of a decision tree.
- Number of neighbors in K-Nearest Neighbors.
- Regularization strength.

**Difference:**

- Parameters are learned from training data, such as the weights of a neural network.
- Hyperparameters control how the model is configured or trained.

Hyperparameters are often selected using validation data or cross-validation.

## 5. Supervised vs. Unsupervised Learning

### Supervised Learning

Supervised learning uses labeled training data. The model learns to predict outputs from inputs.

Typical problems include classification and regression.

**Example:** Predicting whether an email is spam using emails already labeled as spam or not spam.

### Unsupervised Learning

Unsupervised learning uses data without target labels to discover patterns, structures, or groups.

Typical problems include clustering and dimensionality reduction.

**Example:** Grouping similar clothing images without knowing their clothing categories.

### Main Difference

Supervised learning learns from known target values, while unsupervised learning discovers structure without those target values.

## 6. Why Is Gradient Descent Usually Not Applied Directly to Hyperparameters?

Gradient descent is primarily used to optimize differentiable functions with respect to continuous parameters.

However, many hyperparameters are discrete or categorical, such as the number of tree levels or the choice of an algorithm.

Furthermore, changing a hyperparameter can require retraining the model, making the relationship between hyperparameters and validation performance expensive or difficult to differentiate.

Therefore, hyperparameters are commonly optimized using techniques such as:

- Grid Search.
- Random Search.
- Bayesian Optimization.

**Example:**

Instead of calculating a gradient for the maximum depth of a decision tree, we can train trees with different depths and compare their validation scores.

**Important nuance:** Some continuous hyperparameters can be optimized using gradient-based methods, such as differentiable hyperparameter optimization. It is simply not the standard approach for all hyperparameters.
