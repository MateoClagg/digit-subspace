# Digit Subspace

I first wrote [PCA for boat orientation](https://github.com/MateoClagg/ml-from-scratch/blob/main/notebooks/03-pose-and-lda.ipynb) and [softmax for Iris](https://github.com/MateoClagg/ml-from-scratch/blob/main/notebooks/02-classification.ipynb). This browser demo brings those two ideas together on handwritten digits.

**Can half the PCA coordinates preserve classification accuracy?** On one fixed split, both 32 and 64 features gave 341 correct predictions out of 360. With only two components, the model missed 140 digits.

Open [docs/index.html](docs/index.html) locally in a browser. Draw a digit or select a held-out example, then change the feature count to compare five independently trained classifiers. The page embeds the fitted parameters and performs inference offline.

| PCA dimensions | Training variance retained | Held-out accuracy |
|---:|---:|---:|
| 2 | 28.7% | 61.1% |
| 8 | 67.4% | 87.5% |
| 16 | 84.9% | 93.6% |
| 32 | 96.7% | 94.7% |
| 64 | 100% | 94.7% |

## What I learned

I originally implemented PCA and multiclass logistic regression in separate NumPy notebooks. Combining them exposed two details that mattered.

- **Orientation matters.** The original PCA notebook stored examples in columns. Here each row is an image, so the projection uses right singular vectors. Fitting the mean and basis on training rows alone keeps the holdout out of preprocessing.
- **Fewer coordinates don't guarantee cheaper inference.** A 32-feature classifier has half as many non-bias weights as a 64-feature classifier, but projecting 64 pixels into 32 dimensions adds work. For deployment with one fixed rank, the projection and classifier could be multiplied together ahead of time. The demo keeps them separate so the feature budget is visible.

## Reproduce

Python 3.13 and Node 22 were used for testing. Node runs the JavaScript parity test. Training uses NumPy for the SVD, stable softmax and full-batch gradient updates. Scikit-learn supplies the data only.

```sh
python -m pip install -r requirements.txt
python train.py
python -m unittest
```

Edit template.html and rerun training to regenerate the standalone page. For GitHub Pages, serve the docs directory on main.

The loader supplies 1,797 images from the original UCI test subset. Pixel values are divided by 16. A seed-42 permutation assigns 1,437 rows to training and 360 to evaluation. Each model starts at zero and takes 500 steps at learning rate 0.8. The ten sample buttons use the first held-out image per class.

These results compare feature counts on a shared split. They do not measure performance on unseen writers or mouse drawings. The canvas averages ink over an 8×8 grid and does no alignment. Try drawing the same digit off-center to see the effect.

## Data credit

E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The embedded examples are rescaled from the original pixel range.
