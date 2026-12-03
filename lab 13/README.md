# Lab 13 — Vision Transformer vs. CNN

**Author** Adeel Asghar

## Objective

Compare a three-layer CNN and a Mini Vision Transformer (Mini-ViT) on image classification, then measure how each model responds when the original spatial arrangement is disrupted.

## Methodology

1. Sample 2,000 training and 500 test images from the official CIFAR-10 splits using seed 47. The four classes are airplane, automobile, bird, and cat, with 500 training and 125 test images per class.
2. Train both models from scratch for 10 epochs on the same original images. The CNN uses three convolution, ReLU, and max-pooling blocks. The Mini-ViT uses 64 patches of 4 × 4 pixels, 32-dimensional embeddings, two encoder blocks, and two attention heads per block.
3. Evaluate both models on the original test set and on a shuffled copy of the same images. In the shuffled set, each image is divided into a 4 × 4 grid of 8 × 8-pixel blocks. A seeded permutation changes their positions while preserving their contents and labels.

## Results

The saved run used a Tesla T4 in Google Colab.

| Evaluation metric | CNN | Mini-ViT |
| --- | ---: | ---: |
| Trainable parameters | 27,684 | 20,964 |
| Training time for 10 epochs | 2.58 s | 2.66 s |
| Original test accuracy | 69.20% | 61.20% |
| Patch-shuffled test accuracy | 46.80% | 55.40% |
| Accuracy drop | 22.40 percentage points | 5.80 percentage points |

The CNN led by 8.00 percentage points on the original test images. The Mini-ViT led by 8.60 points on the shuffled images and had the smaller drop in this run.

## Run the notebook

Open the notebook in Google Colab, select a GPU runtime, and run all cells. Enter the two assigned digits when prompted. Use 47 to reproduce the saved experiment's seed. The notebook downloads CIFAR-10 and displays sample shuffled images, training losses, and the results table.

| File | Contents |
| --- | --- |
| [Lab 13 - Part A.ipynb](Lab%2013%20-%20Part%20A.ipynb) | Executed PyTorch notebook with both models, the shuffled-test experiment, and saved results |
