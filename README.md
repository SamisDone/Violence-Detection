<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/media/banner-light.svg">
    <img alt="AnomLite. Fourteen-class crime detection in surveillance video." src="docs/media/banner-light.svg" width="880">
  </picture>
</p>

<p align="center">
  AnomLite is a lightweight video classifier for surveillance footage. It reads 32 frames from a clip, extracts spatial features with MobileNetV2, models how they change over time with an LSTM, and labels the clip as one of 13 kinds of crime or incident, or as normal. It is trained and evaluated on the UCF-Crime dataset.
</p>

<p align="center">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-torchvision-15181c?style=flat-square">
  <img alt="MobileNetV2 and LSTM" src="https://img.shields.io/badge/model-MobileNetV2%20%2B%20LSTM-15181c?style=flat-square">
  <img alt="UCF-Crime" src="https://img.shields.io/badge/data-UCF--Crime-15181c?style=flat-square">
  <img alt="Macro F1 0.75" src="https://img.shields.io/badge/macro%20F1-0.75-b91c1c?style=flat-square">
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/license-MIT-15181c?style=flat-square"></a>
</p>

## Results

On the validation split, after 20 epochs:

| Metric | Score |
|---|---|
| Accuracy, 14 classes | 0.79 |
| Macro F1, 14 classes | 0.75 |
| Micro F1, 14 classes | 0.79 |
| ROC AUC, normal vs. any incident | 0.97 |
| Average precision, normal vs. any incident | 0.97 |

Per-class accuracy ranges from 0.76 (Vandalism) to 0.85 (Stealing), so no class is left behind despite the heavy imbalance in the data.

<p align="center">
  <img alt="Per-class accuracy for the 14 classes, all between about 0.76 and 0.85." src="docs/media/per-class-accuracy.webp" width="520">
  <img alt="ROC curve for NormalVideos against all other classes, with an area of 0.97." src="docs/media/roc.webp" width="520">
</p>

As a two-way detector (is anything happening?), the model almost never misses an incident: 392 of 404 incident clips were flagged (recall 0.97). Its weaker side is false alarms: 110 of 375 normal clips were flagged as incidents.

## The classes

Abuse, Arrest, Arson, Assault, Burglary, Explosion, Fighting, Road accidents, Robbery, Shooting, Shoplifting, Stealing, Vandalism, and Normal.

## Approach

**Data.** UCF-Crime ships as extracted frames grouped by video. The notebook groups frames back into clips, studies clip lengths (from 11 to over 97,000 frames), and drops extreme outliers so that a few very long normal videos do not dominate. Even after that, normal clips outnumber every other class by about five to one.

<p align="center">
  <img alt="A bar chart of the number of videos per class: about 700 normal videos, 145 robbery, 127 road accidents, and 25 to 90 for each other class." src="docs/media/class-balance.webp" width="720">
</p>

**Imbalance.** The training split is stratified, and the loss is cross-entropy weighted by inverse class frequency, so a rare class such as Shooting counts for far more than a normal clip. A focal-loss variant is included as an experiment.

**Model.**

```
32 frames, evenly spaced, 224 × 224
        │
        ▼
MobileNetV2 (ImageNet weights): spatial features for each frame
        │
        ▼
LSTM over the frame sequence: the last hidden state summarises the clip
        │
        ▼
Fully connected layer → 14 classes
```

MobileNetV2 keeps the model small enough for constrained hardware. Training uses mixed precision, a batch size of 4 and early stopping on validation loss, and is tracked with loss, micro F1 and macro F1.

<p align="center">
  <img alt="Training curves over 20 epochs: training loss falls from about 2.9 to 0.3 and validation loss from 2.6 to about 0.9; training and validation F1 scores rise to about 0.85 and 0.75 to 0.8." src="docs/media/training-curves.webp" width="880">
</p>

## Run it

The notebook was written for Kaggle, where the dataset can be attached directly:

1. Create a Kaggle notebook and add the [UCF-Crime dataset](https://www.kaggle.com/datasets/odins0n/ucf-crime-dataset).
2. Upload [`AnomLite_Multiclass_Clean.ipynb`](AnomLite_Multiclass_Clean.ipynb) and turn on a GPU.
3. Run the cells in order. Paths for Kaggle and Colab are detected automatically.

To run locally instead, download the dataset (about 11 GB) and install the dependencies:

```sh
pip install kaggle torch torchvision scikit-learn matplotlib numpy pillow tqdm
kaggle datasets download -d odins0n/ucf-crime-dataset --unzip
```

**Before re-running:** in this cleaned copy of the notebook, the cell that defines the AnomLite model (just above the training loop) is empty, and some comments in the training loop still refer to an earlier ViViT experiment. The saved outputs and all the numbers above come from the MobileNetV2 + LSTM run. To train again, add back a model class that matches the architecture above.

The notebook is saved with its outputs, so every chart and metric can be read on GitHub without running anything.

## Data and license

The code is released under the [MIT License](LICENSE). The UCF-Crime dataset is not included and keeps its own terms; download it from Kaggle. It comes from Sultani, Chen and Shah, *Real-world Anomaly Detection in Surveillance Videos*, CVPR 2018.
