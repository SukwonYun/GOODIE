# Oldie but Goodie: Re-illuminating Label Propagation on Graphs with Partially Observed Features

<p align="center">   
    <a href="https://pytorch.org/" alt="PyTorch">
      <img src="https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?e&logo=PyTorch&logoColor=white" /></a>
    <a href="https://kdd2025.kdd.org/" alt="Conference">
        <img src="https://img.shields.io/badge/KDD'25-brightgreen" /></a>
</p>

The official source code for **Oldie but Goodie: Re-illuminating Label Propagation on Graphs with
  Partially Observed Features**, accepted at KDD 2025.

## Overview

In real-world graphs, we often encounter missing feature situations where a few or the majority of node features, e.g., sensitive information, are missed. In such scenarios, directly utilizing Graph Neural Networks (GNNs) would yield sub-optimal results in downstream tasks such as node classification. Despite the emergence of a few GNN-based methods attempting to mitigate its missing situation, when only a few features are available, they rather perform worse than traditional structure-based models. To this end, we propose a novel framework that further illuminates the potential of classical Label Propagation (Oldie), taking advantage of Feature Propagation, especially when only a partial feature is available. Now called by GOODIE, it takes a hybrid approach to obtain embeddings from the Label Propagation branch and Feature Propagation branch. To do so, we first design a GNN-based decoder that enables the Label Propagation branch to output hidden embeddings that align with those of the FP branch. Then, GOODIE automatically captures the significance of structure and feature information thanks to the newly designed Structure-Feature Attention. Followed by a novel Pseudo-Label contrastive learning that differentiates the contribution of each positive pair within pseudo-labels originating from the LP branch, GOODIE outputs the final prediction for the unlabeled nodes. Through extensive experiments, we demonstrate that our proposed model, GOODIE, outperforms the existing state-of-the-art methods not only when only a few features are available but also in abundantly available situations. 

<img src="https://user-images.githubusercontent.com/68312164/216514092-c993fb3e-85ea-4d89-96d8-45f79eced9d5.png">

### Requirements
- python version: 3.7.11
- numpy version: 1.19.2
- pytorch version: 1.8.0
- torch-geometric version: 2.0.1

### How to run
Following Options can be passed to `main.py`

`--dataset:` Name of the dataset. Cora, CiteSeer, PubMed, wikics, cs, physics, OGBN-Arxiv are available.  
usage example :`--dataset Cora`

`--mask_type:`
Feature missing type. uniform, structural are available.
usage example :`--mask_type structural`

`--missing_rate:`
Feature missing rate. Any value in range 0.0 ~ 1.0 is available (0.0: No features, 1.0: Full features).
usage example :`--missing_rate 0.9999`

`--lp_alpha:`
Relative amount absorbing neighbors' labels.  
usage example :`--lp_alpha 0.99`

`--lamb:`
PseudoCon loss controlling parameter.  
usage example :`--lamb 1.0`

### How to Run

```
python main.py --dataset Cora --mask_type structural --missing_rate 0.9999 --lp_alpha 0.99 --lamb 1.0
```
