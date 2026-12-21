# GlioScope

GlioScope is a deep learning framework for the integrated diagnosis of adult-type diffuse glioma under the 2021 WHO classification. It predicts the tumour subtype and then the grade from haematoxylin and eosin whole-slide images and four omics data types (gene expression, somatic mutation, copy number and DNA methylation).

![The GlioScope framework](docs/framework.png)

*The GlioScope framework. Whole-slide images are tiled and encoded by CONCH, four omics data types are compressed by a masked variational autoencoder, the two streams are fused by bidirectional cross-attention, and cascade heads predict the subtype and then the grade.*

The framework has four models.

| Model | Input | Description |
|---|---|---|
| GlioScope-O | Omics | Masked variational autoencoder (128-dimensional embedding) with cascade heads |
| GlioScope-I | Whole-slide image | CONCH patch features, attention pooling, cascade heads |
| GlioScope-F | Image and omics | Two layers of bidirectional cross-attention between patch features and the omics embedding |
| GlioScope-H | Image and omics | Subtype probability of GlioScope-O multiplied by the within-subtype grade probability of GlioScope-I |

This repository accompanies the manuscript "GlioScope: a deep learning framework for integrated glioma diagnosis from histopathology and multi-omics".

## Quick start with the test data

The folder `demo` holds a test dataset for GlioScope-O. It contains the standardized omics features of the 246 patients of the TCGA hold-out cohort and the five trained omics models, one per cross-validation round.

```
pip install -r requirements.txt
python demo/run_demo.py
```

The script averages the probabilities of the five models, writes `demo/demo_predictions.csv` and prints the accuracy. It runs on a CPU in a few seconds. The expected output is in `demo/expected_output.txt`.

```
patients                        246
six-class accuracy              0.752
subtype accuracy                0.980
grade accuracy, astrocytoma     0.512  (n = 82)
grade accuracy, oligodendroglioma 0.761  (n = 67)
```

These values cover all 246 hold-out patients. The manuscript compares the models in the 244 patients with slide features, where the six-class accuracy of GlioScope-O is 0.750.

## Repository layout

| Folder | Content |
|---|---|
| `glioscope` | Data preparation, training and hold-out testing of the four models, reference methods, ablations and attribution |
| `external/CGGA/analysis` | External validation in the Chinese Glioma Genome Atlas |
| `external/TCGA_holdout/analysis` | Survival analysis and pooled hazard ratios |
| `figures` | Scripts that draw the figures of the manuscript |
| `demo` | Test data, trained GlioScope-O models and the demo script |

## Data

The study uses public data. The repository distributes code, the test data in `demo` and the trained GlioScope-O models. Raw data are obtained from their sources.

| Data | Source |
|---|---|
| TCGA-LGG and TCGA-GBM diagnostic slides | Genomic Data Commons, https://portal.gdc.cancer.gov |
| TCGA expression, methylation, GISTIC2 copy number and MC3 mutation calls | Genomic Data Commons and the PanCancer Atlas |
| TCGA clinical follow-up | TCGA Clinical Data Resource and cBioPortal (lgggbm_tcga_pub) |
| CGGA mRNAseq_693, mRNAseq_325 and WEseq_286 | http://www.cgga.org.cn |
| CONCH patch encoder | https://huggingface.co/MahmoodLab/CONCH (access is requested from the model authors; the weights are under CC-BY-NC-ND 4.0 and are obtained from that page) |
| CLAM (tissue segmentation and tiling) | https://github.com/mahmoodlab/CLAM |

Place the patient-level TCGA tables in `data/TCGA_GLIOMA` and the slide table (one row per slide with its patient and clinical columns) in `data/slide_table.csv`, or set the environment variable `GLIOSCOPE_GLIOMA` to their folder. The scripts treat the repository root as the project folder. Set `GLIOSCOPE_BASE` to use another folder.

## Full pipeline

Run the scripts from the repository root in this order. Each script documents its inputs, outputs and options in its header.

1. `glioscope/extract_conch_features.py` tiles the slides with CLAM and encodes each patch with CONCH. `glioscope/cache_patches.py` stores the patch features for training.
2. `glioscope/build_dataset.py` assembles the omics tables, the patient-level five-fold split and the feature selection of each round from the training patients.
3. `glioscope/train_omics_fold.py` trains GlioScope-O. `glioscope/train_fusion_fold.py --mode image` trains GlioScope-I and `--mode fusion` trains GlioScope-F.
4. `glioscope/holdout_omics_predict.py` and `glioscope/holdout_fusion_predict.py` test the models once in the hold-out cohort and compute GlioScope-H.
5. `glioscope/train_baseline_fold.py` trains ABMIL, CLAM and TransMIL with the same features and folds. `glioscope/train_fusion_ablation.py` and `glioscope/holdout_ablation_predict.py` evaluate the designs of the fusion module.
6. `glioscope/learning_curve.py`, `glioscope/train_image_learning_curve.py` and `glioscope/holdout_data_type_ablation.py` measure the data requirements.
7. `glioscope/omics_attribution.py`, `glioscope/export_attention.py` and `glioscope/holdout_attention_maps.py` compute feature attribution and attention maps.
8. `external/CGGA/analysis/cgga_omics_model_validation.py` validates GlioScope-O in CGGA. The scripts in `external/TCGA_holdout/analysis` compute the risk score and the hazard ratios.

The scripts in `external` and `figures` read intermediate tables from a working folder named `work` and input tables from `data`. Adjust these paths at the top of each script to your folder layout.

## Requirements

Python 3.10 or later with the packages in `requirements.txt`. The demo was tested with Python 3.13, PyTorch 2.15, NumPy 2.5, pandas 2.3 and scikit-learn 1.9. Training GlioScope-I and GlioScope-F uses a GPU. Feature extraction also needs OpenSlide, h5py, CLAM and the CONCH package.

The figure scripts set the font to Arial and matplotlib falls back to its default font when Arial is absent. Font files are not part of this repository.

## Licence

The code is released under the MIT licence. CONCH, CLAM and the TCGA and CGGA data keep the terms of their providers.

## Citation

Please cite the manuscript above when you use this code. The reference will be updated on publication.
