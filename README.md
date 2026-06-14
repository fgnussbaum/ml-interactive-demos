# Data Science and Machine Learning Interactive Demos

Browser-based, interactive visualizations for core machine learning concepts. Built for hands-on exploration.

Content: [Available Demos](#available-demos) · [Quickstart](#quickstart) · [Other Materials](#other-materials) · [Datasets used](#datasets-used) · [Credits](#credits) · [License](#license)

## Available Demos

Demos use synthetic data or real datasets from sklearn, seaborn, UCI, and Kaggle.

**Regression**

<p align="center">
  <img src="site/thumbnails/regression.png" width="70" height="70">
  <img src="site/thumbnails/gradient_descent.png" width="70" height="70">
  <img src="site/thumbnails/overfitting.png" width="70" height="70">
  <img src="site/thumbnails/regularized_regression.png" width="70" height="70">
</p>

| Demo | Description |
|---|---|
| **[Loss Functions](http://ds-demos.fgnussbaum.com/#regression)** | Draw your own points and fit lines in real time |
| **[Gradient Descent](http://ds-demos.fgnussbaum.com/#gradient_descent)** | Step through gradient descent on a regression problem |
| **[Under- & Overfitting](http://ds-demos.fgnussbaum.com/#overfitting)** | Explore how polynomial degree affects model fit |
| **[Regularization](http://ds-demos.fgnussbaum.com/#regularized_regression)** | Compare L1 and L2-regularized regression + grid search |

**Classification**

<p align="center">
  <img src="site/thumbnails/classification.png" width="70" height="70">
  <img src="site/thumbnails/decision_tree.png" width="70" height="70">
  <img src="site/thumbnails/neural_network.png" width="70" height="70">
  <img src="site/thumbnails/classification_game.png" width="70" height="70">
</p>

| Demo | Description |
|---|---|
| **[Threshold & Metrics](http://ds-demos.fgnussbaum.com/#classification)** | Adjust a decision threshold and read the confusion matrix |
| **[Decision Trees](http://ds-demos.fgnussbaum.com/#decision_tree)** | Visualize tree splits and compare with a random forest |
| **[Neural Networks](http://ds-demos.fgnussbaum.com/#neural_network)** | Build an MLP layer by layer and watch it learn non-linear 2D decision boundaries |
| **[Classification Game](http://ds-demos.fgnussbaum.com/#classification_game)** | Practice the full ML methodology on cost-asymmetric datasets |

**Unsupervised**

<p align="center">
  <img src="site/thumbnails/kmeans.png" width="70" height="70">
  <img src="site/thumbnails/anomaly_detection.png" width="70" height="70">
  <img src="site/thumbnails/shapley.png" width="70" height="70">
</p>

| Demo | Description |
|---|---|
| **[K-Means Clustering](http://ds-demos.fgnussbaum.com/#kmeans)** | Step through k-means and evaluate with elbow and silhouette |
| **[Anomaly Detection](http://ds-demos.fgnussbaum.com/#anomaly_detection)** | Compare statistical baseline and isolation forest |
| **[Shapley Values](http://ds-demos.fgnussbaum.com/#shapley)** | Decompose house price predictions into per-feature Shapley contributions; coalition table shows the exact calculation |

## Quickstart

The app is fully static: no backend, no build step. All computation runs in the browser. Clone the repo, serve the `site/` folder with any static file server, and open it:

```bash
git clone https://github.com/fgnussbaum/ds-ml-interactive-demos.git
cd ds-ml-interactive-demos/site
python -m http.server 8004
```

Then open [http://localhost:8004](http://localhost:8004).

On Windows you can skip the commands and just double-click `start_interactivedemos_server.bat` in the repo root: It serves `site/` and opens the browser (Python 3 on PATH is the only requirement; no venv needed).

If edits to CSS/JS don't show up, force a fresh fetch: in Chrome/Edge DevTools, right-click the reload button and choose "Empty cache and hard reload".

### Deploying

Upload the `site/` folder to any static host (e.g. over SFTP). Nothing else is required.

### Regenerating data assets (rarely needed)

A few demos ship precomputed data in `site/data/` (real datasets and heavy ML outputs that are too expensive to compute in the browser). These assets are committed, so this step is only needed after changing a generator recipe. Set up the tooling in a virtual environment, then run the orchestrator to rebuild every asset:

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # macOS/Linux: .venv/bin/python

# rebuild all assets:
.venv/Scripts/python offline/regenerate_all.py
# or just one demo:
.venv/Scripts/python offline/regenerate_all.py shapley
```

Each generator under `offline/gen_<demo>.py` also runs standalone; the orchestrator simply runs them all and reports which assets changed.

## Other Materials

Two additional repos for learning data science:

- [Full course script](https://github.com/fgnussbaum/ds-ml-intro-mdscript) (introduction to data science and machine learning)
- [Code- and output reading exercises](https://github.com/fgnussbaum/ds-ml-code-reading) (learn data-science concepts while reading code and plots/charts)

## Datasets used

- [California Housing](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html) (scikit-learn) · used in Shapley Values
- [Diabetes](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html) (scikit-learn) · used in Regularization
- [Palmer Penguins](https://allisonhorst.github.io/palmerpenguins/) (palmerpenguins) · used in Decision Trees
- [Tips](https://github.com/mwaskom/seaborn-data/blob/master/tips.csv) (seaborn) · used in Gradient Descent
- [Thyroid-ann](https://archive.ics.uci.edu/dataset/102/thyroid+disease) (UCI / OpenML) · used in Classification Game
- [Seeds](https://archive.ics.uci.edu/dataset/236/seeds) (UCI) · used in Classification Game
- [Wine Quality](https://www.kaggle.com/datasets/yasserh/wine-quality-dataset) (Kaggle) · used in Classification Game

## Credits

Some of these demos have been inspired by existing demos.
For example,

- the first part of the classification metrics/threshold demo was inspired by this [demo](https://developers.google.com/machine-learning/crash-course/classification/thresholding) from Google's machine learning crash course.
- the neural network demo is strongly influenced by [Tensorflow Playground Neural Network Demo](https://playground.tensorflow.org/).

Also: charts are powered by [Plotly.js](https://plotly.com/javascript/) (MIT license), vendored for offline use.

## License

Released under the [MIT License](LICENSE).

---

As always: Happy learning, happy life! 🫶