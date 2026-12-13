---
layout: post
title: "Identify Metastatic Cancer"
image: "/assets/projects/Metastatic-Cancer.webp"
permalink: /2019-12-02-Identify-Metastatic-Cancer/
date: 2019-12-02
description: "To identify metastatic cancer in digital pathology image patches, I trained and evaluated an image classifier on the modified PatchCamelyon dataset, reviewing loss, accuracy, ROC, and confusion-matrix outputs. The displayed classification report records 0.84 accuracy on 1,600 samples. Source repository: https://github.com/Zakaria-Alsahfi/identify-metastatic-cancer-"

tags: [Data Science, Machine Learning, Deep Learning, Python, Healthcare]
mathjax: "true"
---

To identify metastatic cancer in digital pathology image patches, I trained and evaluated an image classifier on the modified PatchCamelyon dataset, reviewing loss, accuracy, ROC, and confusion-matrix outputs. The displayed classification report records 0.84 accuracy on 1,600 samples. [Source repository](https://github.com/Zakaria-Alsahfi/identify-metastatic-cancer-).

<!--more-->


Dataset Links [Kaggle](https://www.kaggle.com/c/histopathologic-cancer-detection/data)


## Model Plot
![png](/images/MetastaticCancer/model_plot.png){:.centered width="608" height="3159"}

## Training and validation Loss
![png](/images/MetastaticCancer/training1.png){:.centered width="386" height="278"}

## Training and validation Accuracy
![png](/images/MetastaticCancer/validation1.png){:.centered width="392" height="278"}

## Receiver operating characteristic (roc) curve
![png](/images/MetastaticCancer/roc1.png){:.centered width="386" height="278"}

## Classification Report
![png](/images/MetastaticCancer/ClassificationReport.png){:.centered width="406" height="128"}

## Confusion Matrix
![png](/images/MetastaticCancer/cmatrix1.png){:.centered width="309" height="262"}
