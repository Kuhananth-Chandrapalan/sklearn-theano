"""
===============================================
Asirra dataset classification using transformer
===============================================

This example shows a basic use of the OverfeatTransformer in a scikit-learn
pipeline in order to do classification of natural images.

In this case, the images come from the Asirra dataset functionality built into
sklearn-theano. Plots show one example of each class (cats and dogs).
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn_theano.datasets import fetch_asirra  # Ensure this line is added
from sklearn_theano.feature_extraction import OverfeatTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

# Fetch a small subset of the data
data = fetch_asirra(image_count=200)
images = data.images
target = data.target

# Display a sample of each class
fig, axarr = plt.subplots(1, 2)
axarr[0].imshow(images[target == 0][0])
axarr[0].set_title('Cat')
axarr[1].imshow(images[target == 1][0])
axarr[1].set_title('Dog')

plt.show()

# Fit a simple classifier on top of the Overfeat features
transformer = OverfeatTransformer(output_layers=[-3])
clf = make_pipeline(transformer, LogisticRegression())
clf.fit(images, target)

print("Classification accuracy: %f" % clf.score(images, target))
