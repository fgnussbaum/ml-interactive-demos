# Data Science and Machine Learning Interactive Demos

Browser-based, interactive visualizations for core machine learning concepts. Built for hands-on exploration.

Content: [Available Demos](#available-demos) · [Quickstart](#quickstart) · [Other Materials](#other-materials) · [Credits](#credits)

## Available Demos

Demos use either synthetic data or sklearn/seaborn datasets.

**Regression**

| Demo | Description |
|---|---|
| Loss Functions | Draw your own points and fit lines in real time |
| Gradient Descent | Step through gradient descent on a regression problem |
| Under- & Overfitting | Explore how polynomial degree affects model fit |
| Regularization | Compare L1 and L2-regularized regression + grid search |

**Classification**

| Demo | Description |
|---|---|
| Threshold & Metrics | Adjust a decision threshold and read the confusion matrix |
| Decision Trees | Visualize tree splits and compare with a random forest |

**Unsupervised**

| Demo | Description |
|---|---|
| K-Means Clustering | Step through k-means and evaluate with elbow and silhouette |
| Anomaly Detection | Compare statistical baseline and isolation forest |

## Quickstart

Install Python dependencies:

```bash
pip install -r requirements.txt
```

Finally, start the server
```
python -m uvicorn backend.main:app --reload --port 8000
```

Wait until the server is up running.
Then open [http://localhost:8000](http://localhost:8000).

If you are using VS Code, a start up task is configured: `Ctrl + Shift + B` (Windows).

## Other Materials

Two additional repos for learning data science:

- [Full course script](https://github.com/fgnussbaum/ds-ml-intro-mdscript) (introduction to data dcience and machine learning)
- [Code-reading exercises](https://github.com/fgnussbaum/ds-ml-code-reading) (learn data-science concepts while reading code)

## Credits

Some of these demos have been inspired by existing demos, for example the first part of the classification demo was sparked by this [demo](https://developers.google.com/machine-learning/crash-course/classification/thresholding) from Google's machine learning crash course.

---

As always: Happy learning, happy life! 🫶