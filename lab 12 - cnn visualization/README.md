# Lab 12 — CNN Feature Visualization and Parameter Audit

**Author** Adeel Asghar · **Registration** FA23-BAI-047

## Objective

Visualize how convolution, ReLU and pooling change an image, then verify the trainable parameter counts of two CNNs. The experiment uses an embedded 256 × 384 grayscale photograph of the Treasury at Petra, reused from the Lab 6 landmark dataset. The CNNs are built for the architectural audit without training. [Photo source and attribution](https://commons.wikimedia.org/wiki/File:Treasury_(26158614066).jpg)

## Methodology

1. Apply five fixed 3 × 3 kernels to the same image using cross-correlation with reflected padding. The kernels are Sobel X, Sobel Y, Sharpen, Gaussian Blur and Emboss.
2. Record the signed response in Stage A and apply ReLU in Stage B. Feed Stage B independently to 2 × 2 max pooling and average pooling with stride 2 to obtain Stages C and D. The maps go from 256 × 384 to 128 × 192.
3. Build two Keras CNNs with two convolution/ReLU/pooling blocks, global average pooling and a 10-class dense output. Compare the framework totals with the manual calculations.

## Feature maps and pixel evidence

![Five kernel rows with raw convolution, ReLU, max pooling and average pooling columns](assets/feature_map_grid.png)

The raw panels use a diverging scale to show response sign. Within each filter row, the three post-activation panels share a grayscale range. Cyan markers identify the Sobel pixels used to explain ReLU. Orange markers identify the pooling windows used in the comparison.

| Filter and region | Input coordinate (row, column) | Stage A | Stage B |
| --- | --- | ---: | ---: |
| Sobel X, left doorway jamb | (198, 173) | −0.5373 | 0.0000 |
| Sobel Y, ledge above the columns | (83, 174) | −2.0431 | 0.0000 |

At the doorway jamb, the weighted right side of the Sobel X patch is darker than the left. At the ledge, the weighted bottom of the Sobel Y patch is darker than the top. Both sign differences produce negative responses that ReLU sets to zero.

| Filter | Pooled coordinate (row, column) | Stage C max | Stage D mean |
| --- | --- | ---: | ---: |
| Sobel X | (100, 107) | 0.5020 | 0.2431 |
| Sobel Y | (40, 85) | 1.9176 | 0.9931 |
| Sharpen | (47, 130) | 2.1255 | 0.6833 |

The marked Sharpen window has a pronounced local peak. Max pooling retains it at 2.1255, while averaging it with the other three responses reduces the output to 0.6833.

## Parameter audit

Both models take a 32 × 32 × 3 RGB input. Conv1 outputs five channels and Conv2 outputs ten. Each convolution includes one bias per output channel. Global average pooling reduces the final feature map to ten values, giving the dense layer 110 parameters in both models.

| Model | Kernel | Pooling | Conv1 | Conv2 | Dense | Manual total | Keras total |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | 3 × 3 | Max | 140 | 460 | 110 | **710** | **710** |
| B | 5 × 5 | Average | 380 | 1,260 | 110 | **1,750** | **1,750** |

Model B has **146.48% more trainable parameters**. Two consecutive stride-1 3 × 3 convolutions cover a 5 × 5 receptive field. With five intermediate channels, replacing Model B's second convolution with that stack saves **570 parameters**.

The notebook also compares Leaky ReLU and sigmoid, explains why maximum pooling commutes with ReLU, and outlines how to diagnose redundant or inactive learned filters.

## Run the notebook

Open the executed notebook in Google Colab or Jupyter. Run the cells from top to bottom on CPU. The input photo is embedded. In a local Jupyter environment, install NumPy, Matplotlib, Pillow and TensorFlow if they are missing.

| File | Contents |
| --- | --- |
| [Lab_12_CNN_Feature_Visualization.ipynb](Lab_12_CNN_Feature_Visualization.ipynb) | Executed notebook with the feature maps, numerical evidence, Keras summaries and viva walkthrough |
| [assets/feature_map_grid.png](assets/feature_map_grid.png) | Grid exported from the saved notebook output |

Rerunning the notebook creates feature_map_grid.png and feature_maps.npz in the lab12_outputs directory under the notebook's working directory.
