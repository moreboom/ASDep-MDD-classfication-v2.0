# ASDep: Adversarial and Self-Supervised Learning for Cross-Subject EEG Depression Classification

![ASDep framework](main.png)

ASDep is a subject-independent EEG depression classification framework for the Mumtaz/HUSM dataset. It combines subject-wise CSGAN augmentation, a three-layer convolutional input embedding module, and Semantic Sequence Preservation (SSP) to improve robustness under cross-subject variability. Synthetic samples are generated only from training subjects, while validation and test sets contain original EEG recordings from held-out subjects.

## Method

The framework follows a three-stage pipeline. First, resting-state EEG is filtered and segmented into fixed-length 19-channel windows. Second, CSGAN is trained separately for each training subject to generate class-conditional EEG samples without sharing data or weights across subjects. Third, ASDep learns EEG representations through convolutional input embedding and SSP-based masked latent prediction, followed by supervised fine-tuning for depression classification.

## Code Structure

```text
Dataset/                 Data loading and 8-fold split generation
GAN/                     Subject-wise CSGAN generation
Models/                  ASDep model modules
preprocessing/           EEG filtering and split assembly
main.py                  Training entry
evaluate_saved_model.py  Checkpoint evaluation
analyze_saved_model_units.py
                         Unit-level and subject-level analysis
```

Data, generated samples, checkpoints, and result logs are not included.

## Dataset

The experiments use the public Mumtaz/HUSM EEG depression dataset:

- Figshare: https://figshare.com/articles/dataset/EEG_Data_New/4244171
- Optional dataset wrapper: https://huggingface.co/datasets/braindecode/mdd_mumtaz2016

After preprocessing, each subject should be stored as:

```text
(num_windows, 19, 1280)
```

Expected layout:

```text
Dataset/
  MDD_GAN_ORI/
    origion/
      H_S1_EC.npy
      MDD_S1_EC.npy
    s class 0/
      S1_class0_19.npy
    s class 1/
      S1_class1_19.npy
```

## Preprocessing

```powershell
python preprocessing/01_filter/filter_ec_segments.py --input_dir path\to\raw_edf --output_dir Dataset\MDD_GAN_ORI\origion
```

## CSGAN Generation

```powershell
python GAN/generate_subjects.py --input_dir for_gan_mat_19 --output_dir Dataset\MDD_GAN_ORI --prefix H --subjects 1-28 --classes 0 --gpu 0
python GAN/generate_subjects.py --input_dir for_gan_mat_19 --output_dir Dataset\MDD_GAN_ORI --prefix MDD --subjects 1-30 --classes 1 --gpu 0
```

## Fold Generation

```powershell
python Dataset/generate_mdd_gan_8fold_trainGAN_evalORI.py
```

Each fold uses one subject partition for testing, the next partition for validation, and the remaining partitions for training. GAN samples are included only in the training split.

## Training

Full ASDep:

```powershell
python main.py --data_dir Dataset\MDD_GAN_8fold_trainGAN_evalORI\MDD_FOLD_1 --Training_mode Rep-Learning --epochs 30 --gpu 0
```

Supervised baseline:

```powershell
python main.py --data_dir Dataset\MDD_GAN_8fold_trainGAN_evalORI\MDD_FOLD_1 --Training_mode Supervised --epochs 30 --gpu 0
```

100s-unit downstream training:

```powershell
python main.py --data_dir Dataset\MDD_GAN_8fold_trainGAN_evalORI\MDD_FOLD_1 --Training_mode Rep-Learning --epochs 30 --train_unit_100s --gpu 0
```

## Evaluation

```powershell
python evaluate_saved_model.py --result_dir "Results\Rep-Learning\Dataset\MDD_GAN_8fold_trainGAN_evalORI\MDD_FOLD_1\YYYY-MM-DD_HH-MM" --data_dir "Dataset\MDD_GAN_8fold_trainGAN_evalORI\MDD_FOLD_1" --split test --gpu -1
```

```powershell
python analyze_saved_model_units.py --result_dir "Results\Rep-Learning\Dataset\MDD_GAN_8fold_trainGAN_evalORI\MDD_FOLD_1\YYYY-MM-DD_HH-MM" --data_dir "Dataset\MDD_GAN_8fold_trainGAN_evalORI\MDD_FOLD_1" --split test --gpu -1
```

## Ablation

```powershell
python run_mdd_ablation_30epochs.py --epochs 30 --gpu 0
```

Supported settings include `baseline`, `no_ssp`, `no_gan`, and `no_ssp_no_gan`.
