# Learning under label noise with ResNet-18

How much do prior training, the loss function and removing suspected errors help when 40.2% of the training labels disagree with the reference labels?

## Findings

Pretraining made the largest difference. With ordinary cross-entropy, ImageNet initialization improved accuracy by 9.05 percentage points on average. Filtering helped when starting from scratch (+2.77 points) and gave a small decrease with pretraining (−0.17 points). Differences use unrounded means.

| Training method | From scratch (%) | ImageNet pretrained (%) |
|---|---:|---:|
| Cross-entropy | 69.36 ± 0.14 | 78.40 ± 0.22 |
| Generalized cross-entropy | 68.32 ± 0.71 | 78.75 ± 0.39 |
| Filtered + cross-entropy | 72.13 ± 0.19 | 78.23 ± 0.23 |

Each entry is the mean ± sample standard deviation across seeds 0, 1 and 2. Dots show individual runs and the labels show means.

![Clean test accuracy for all 18 runs](results.png)

## Experiment

I trained ResNet-18 on 32×32 CIFAR-10 images with the [CIFAR-10N human labels](https://github.com/UCSC-REAL/cifar-10-100n) (`worse_label`). The notebook checks alignment before replacing the training targets. It evaluates the final model on the original clean test set.

- **12 baseline runs** compare cross-entropy and generalized cross-entropy (q = 0.7) for both initializations.
- **6 filtered runs** use cross-entropy. Three pretrained models trained for five epochs each produced out-of-fold probabilities. Each image was scored by a model trained without it. Cleanlab flagged 19,594 images. Of those, 79.8% disagreed with the reference labels. The filter caught 77.8% of all disagreements. All six runs used the same retained subset of 30,406 images.
- **Training** uses 15 epochs, batches of 128, SGD with momentum 0.9, weight decay 0.0005 and a cosine schedule starting at 0.02. All layers are trainable.

## Reproduce in Google Colab

1. Open `experiment.ipynb` in Colab and choose a GPU runtime. Internet access is required for labels, images, weights and dependencies.
2. Run cells in order. The notebook downloads the label file from the upstream repository. Verify its source before loading it with unrestricted PyTorch deserialization.
3. Download `results.csv` and `cleaned_results.csv` from the runtime. Use a fresh directory to preserve the supplied results. Accuracy is a percentage. The supplied filtered CSV was transcribed programmatically from the saved output. This notebook adds automatic export for future runs.

The chart and table summarize the original run. The notebook includes selected original logs as static text. The original environment recorded Cleanlab 2.9.0. Other dependency versions were not captured.

## Limitations

Three seeds and one noise setting make this a pilot. The 0.35-point advantage of pretrained GCE over pretrained cross-entropy varied by seed. Filtering also reduces the number of optimizer updates at fixed epochs. A random subset of equal size would help isolate the effect of label selection. There is no clean-training baseline to measure how much accuracy was lost to label noise.
