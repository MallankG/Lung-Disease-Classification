# Lung X-Ray Classification and Analysis

Code for a research paper that compares 16 pretrained image models (CNNs) for sorting chest X-rays into lung disease classes such as COVID-19, pneumonia and lung opacity.

## Paper and authors

*Transfer Learning with Pretrained CNNs for Lung Disease Classification*, by Satishkumar Varma, Maithili Divecha, Mallank Gogri and Vinaya Sawant.

My part: preprocessing, model training and tracking model performance.

## What it does

- **Transfer learning**: each model was first trained on ImageNet (a large general photo dataset). The scripts freeze those layers and train only a new final layer (with dropout) for the X-ray classes.
- **16 models, grouped by input size**:
  - 224 px: ResNet-34/50/101, DenseNet-201, VGG16, VGG19, MobileNetV2, ResNeXt-50, Wide ResNet-50, Res2Net-50, DarkNet-53
  - 299 px: Inception v3
  - 331 px: EfficientNet-B0/B1/B2, NASNet
- **4 training setups per model**: different optimiser (Adam, SGD, AdamW), loss (cross-entropy, label smoothing, focal loss) and learning rate.
- **Outputs**: best checkpoint per model and setup (training stops early when validation accuracy stops improving), training history CSV, loss and accuracy curves, confusion matrix, and a metrics summary (accuracy, precision, recall, F1).

## Stack

Python, PyTorch, torchvision, timm, efficientnet_pytorch, scikit-learn, pandas, matplotlib, tqdm, Jupyter.

## Setup

```sh
pip install torch torchvision timm efficientnet_pytorch scikit-learn pandas matplotlib tqdm jupyter
```

Datasets are not in this repo. Put them next to the scripts:

- `Chest_X-Ray_Image/`: one folder per class (Dataset 1, Mendeley).
- `Data/train/` and `Data/test/`: one folder per class (Dataset 2, Kaggle).

Then run `Preprocessing.ipynb`. It resizes the images and splits them into `Dataset-1/{train,val,test}` (70/15/15) and `Dataset-2/{train,val,test}` (85/15 train/val, plus the given test set).

## Usage

```sh
python classification-224.py     # 224 px models
python classification-299.py     # 299 px model
python classification-331.py     # 331 px models
python plot_all_model_curves.py  # loss and accuracy curves from results-1/
python plot_all_model_roc_auc.py # ROC/AUC curves for Dataset 2
```

The training scripts read `Dataset-1/` and write to `results-1/combo_<n>/`. To train on Dataset 2, change `data_dir` and the `results-1` paths in the script. `plot_all_model_roc_auc.py` reads `Dataset-2/test` and `results-2/`.

## Project structure

- `Preprocessing.ipynb`: resize and split the raw datasets
- `classification-224.py`, `classification-299.py`, `classification-331.py`: train and evaluate the models for each input size
- `plot_all_model_curves.py`: training curves for every model and setup
- `plot_all_model_roc_auc.py`: ROC curves and AUC (how well a model separates each class from the rest)

## Why

Doctors read many chest X-rays, and COVID-19, pneumonia and lung opacity can look alike. We wanted to know which pretrained models, image sizes and training setups work best for this task when only a few thousand labelled X-rays are available.

## What I learned

- Fine-tuning only the last layer of a pretrained model is a fast, cheap way to get strong results on a small medical dataset.
- Different models need different input sizes (224, 299, 331 px), so the data pipeline has to follow the model.
- Focal loss and label smoothing change how a model treats hard or uncertain examples, and comparing them needs the same data split for every model.
- Saving the best checkpoint by validation accuracy, then scoring once on the test set, keeps the reported numbers honest.
- Weighted precision, recall and F1, a confusion matrix and ROC/AUC say much more than accuracy alone when classes are uneven.

## License

No license file. This project is for academic and research purposes only.
