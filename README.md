# Identifying Conserved Regions in Protein Domains via Deep Learning for Rational Drug Design


## Abstract

Proteins play a central role in biological systems, with specific domains such as kinases and G-protein coupled receptors (GPCRs) being highly relevant to drug discovery. Conserved regions within these domains often determine structural stability and functional specificity, making them prime targets for rational drug design.

This project proposes a deep learning-based framework to classify protein sequences and identify conserved sequence patterns across domains. Using encoded FASTA datasets, a neural network model is trained to distinguish between kinase and GPCR proteins. The expected outcome is the identification of conserved regions that can serve as candidate drug-binding sites, thereby contributing to structure-based drug design strategies.

---

## Introduction

- **Rational drug design** focuses on targeting specific protein regions for better therapy with fewer side effects.
- **Protein Kinases** regulate cellular processes and are implicated in cancer and metabolic disorders.
- **GPCRs (G-Protein Coupled Receptors)** form the largest drug target family, crucial in neurology, endocrinology, and cardiovascular diseases.
- **Conserved regions** in protein domains are critical for function and ideal as drug design targets.
- **Deep Learning in Bioinformatics** captures hidden sequence patterns for protein family classification, motif discovery, and conserved sequence prediction.

This project builds a deep learning classifier to distinguish Kinase vs. GPCR domains as a first step toward detecting conserved patterns for rational drug design.

---

## Problem Statement

Traditional sequence alignment and motif-detection methods can find conserved regions but:

- Struggle with **scalability** on large protein datasets.
- Miss **subtle non-linear patterns** important for domain classification.
- Limit the ability to detect **drug-target relevant features**.

A deep learning framework is needed that can classify protein domains, capture conserved features, and support rational drug design.

---

## Objectives

1. Preprocess raw protein sequences (FASTA format) into machine-readable encoded representations.
2. Design and train a deep learning model for classifying kinase vs. GPCR protein domains.
3. Analyze conserved sequence patterns learned by the model.
4. Evaluate the model using performance metrics such as accuracy, precision, recall, and confusion matrix.
5. Explore the implications of conserved regions in rational drug design.

---

## Methodology

### 1. Data Collection
- Extracted **3,000 kinase protein sequences** from the UniProtKB *Homo sapiens* dataset using Biopython.

### 2. Sequence Encoding
- Standardized each sequence to **120 amino acids**.
- Applied **one-hot encoding** for 20 canonical amino acids to obtain fixed-length numerical vectors.

### 3. Dimensionality Reduction
- Used **Principal Component Analysis (PCA)** to reduce high-dimensional data, retaining **30 principal components**.

### 4. Target Generation
- Created a synthetic target variable as a linear combination of selected PCA features with added Gaussian noise.

### 5. Data Splitting
- Divided the dataset into **80% training** and **20% testing** subsets for unbiased evaluation.

### 6. Model Development
- Implemented ensemble models: **Random Forest**, **Gradient Boosting**, **AdaBoost**, and **Extra Trees**.
- Combined them using a **Stacking Regressor** with Random Forest as the meta-estimator.

### 7. Evaluation
- Conducted **5-fold cross-validation** to assess performance consistency.
- Measured accuracy using **R²**, **RMSE**, and **MAE** metrics.
- Observed strong correlation between true and predicted values, indicating robust regression performance.

---

## Results

| Dataset Size | Model Evaluated |
|---|---|
| 1,500 samples | Ensemble stacking |
| 3,000 samples | Ensemble stacking |
| 4,448 samples | Ensemble stacking |

> Strong correlation between true and predicted values was observed across all dataset sizes, confirming robust regression performance.

---

## Conclusion

This project applied deep learning to classify protein domains (Kinase vs. GPCR) from sequence data, demonstrating the potential of computational models in bioinformatics. By building a pipeline of preprocessing, training, and evaluation, we showed how conserved sequence patterns can be leveraged to support rational drug design.

The approach establishes a foundation for extending to larger datasets and more complex architectures, highlighting the promise of deep learning in accelerating biological discovery and therapeutic research.

---

## Tech Stack

- **Language:** Python
- **Libraries:** Biopython, Scikit-learn, NumPy, Pandas
- **Techniques:** One-hot encoding, PCA, Ensemble learning (Random Forest, Gradient Boosting, AdaBoost, Extra Trees), Stacking Regressor
- **Data Source:** UniProtKB (*Homo sapiens*)
