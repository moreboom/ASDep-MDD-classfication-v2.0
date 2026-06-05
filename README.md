# ASDep Code Package

This repository contains the code for ASDep, including cross-subject EEG depression classification, subject-wise CSGAN data generation, and preprocessing utilities. Datasets, generated arrays, checkpoints, result logs, and cached files are intentionally not included.

## 1. Environment

Create a Python environment and install the packages used by the code:

```powershell
pip install numpy scipy pandas scikit-learn matplotlib tqdm tensorboard einops mne
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

Use the CPU PyTorch wheel instead if CUDA is not available.

## 2. Dataset Access

The EEG depression dataset used here is the public Mumtaz/HUSM dataset:

- Figshare: https://figshare.com/articles/dataset/EEG_Data_New/4244171
- Optional Python dataset wrapper: https://huggingface.co/datasets/braindecode/mdd_mumtaz2016

Download the raw EEG data from the official source and preprocess it locally. Do not commit the raw data, preprocessed `.npy` files, generated GAN samples, or fold outputs to Git.

Expected original-window format after preprocessing:

```text
Dataset/
  MDD_GAN_ORI/
    origion/
      H_S1_EC.npy
      ...
      MDD_S1_EC.npy
      ...
    s class 0/
      S1_class0_19.npy
      ...
    s class 1/
      S1_class1_19.npy
      ...
```

Each subject `.npy` should have shape:

```text
(num_windows, 19, 1280)
```

where each window is 10 seconds of 19-channel EEG sampled/resampled to 128 Hz.

## 3. Preprocessing

The preprocessing code is split into filtering and assembling steps.

### 3.1 Filter raw EDF recordings into 10s windows

```powershell
python preprocessing/01_filter/filter_ec_segments.py --input_dir path\to\raw_edf --output_dir Dataset\MDD_GAN_ORI\origion
```

If channel names must be fixed explicitly:

```powershell
python preprocessing/01_filter/filter_ec_segments.py --input_dir path\to\raw_edf --output_dir Dataset\MDD_GAN_ORI\origion --channels Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T3 T4 T5 T6 Fz Cz Pz
```

### 3.2 Merge subject windows for inspection

```powershell
python preprocessing/02_assemble/merge_subject_windows.py --input_dir Dataset\MDD_GAN_ORI\origion --output_dir preprocessing_outputs\merged
```

### 3.3 Pack split arrays into ASDep dictionary format

Use this only when you already have `train_data.npy`, `train_label.npy`, `val_data.npy`, `val_label.npy`, `test_data.npy`, `test_label.npy`, `All_train_data.npy`, and `All_train_label.npy`:

```powershell
python preprocessing/02_assemble/pack_mdd_dict.py --split_dir path\to\split_arrays --output Dataset\MDD_FOLD_1\MDD_FOLD_1.npy
```

For the standard 8-fold experiment, use the fold generator below instead.

## 4. Subject-wise CSGAN Generation

CSGAN is trained separately for each subject. Generated samples from one subject are not used to train the generator of another subject.

Example for healthy controls:

```powershell
python GAN/generate_subjects.py --input_dir for_gan_mat_19 --output_dir Dataset\MDD_GAN_ORI --prefix H --subjects 1-28 --classes 0 --gpu 0
```

Example for MDD subjects:

```powershell
python GAN/generate_subjects.py --input_dir for_gan_mat_19 --output_dir Dataset\MDD_GAN_ORI --prefix MDD --subjects 1-30 --classes 1 --gpu 0
```

The script saves generated samples as:

```text
Dataset/MDD_GAN_ORI/s class 0/S<subject>_class0_19.npy
Dataset/MDD_GAN_ORI/s class 1/S<subject>_class1_19.npy
```

## 5. Generate 8 Cross-subject Folds

Generate the experiment-ready folds:

```powershell
python Dataset/generate_mdd_gan_8fold_trainGAN_evalORI.py
```

Output:

```text
Dataset/
  MDD_GAN_8fold_trainGAN_evalORI/
    MDD_FOLD_1/
      MDD_FOLD_1.npy
    ...
    MDD_FOLD_8/
      MDD_FOLD_8.npy
```

Policy:

- Current fold is test.
- Next fold is validation.
- Remaining folds are training.
- GAN data is used only in train and All_train.
- Validation and test splits use original EEG only.

## 6. Train ASDep

### Full ASDep

```powershell
python main.py --data_dir Dataset\MDD_GAN_8fold_trainGAN_evalORI\MDD_FOLD_1 --Training_mode Rep-Learning --epochs 30 --gpu 0
```

### Supervised baseline without SSP

```powershell
python main.py --data_dir Dataset\MDD_GAN_8fold_trainGAN_evalORI\MDD_FOLD_1 --Training_mode Supervised --epochs 30 --gpu 0
```

### 100s-unit downstream training

```powershell
python main.py --data_dir Dataset\MDD_GAN_8fold_trainGAN_evalORI\MDD_FOLD_1 --Training_mode Rep-Learning --epochs 30 --train_unit_100s --gpu 0
```

### Multi-band variant

```powershell
python main.py --data_dir Dataset\MDD_GAN_8fold_trainGAN_evalORI\MDD_FOLD_1 --Training_mode Rep-Learning --epochs 30 --use_multiband --band_fusion concat --gpu 0
```

## 7. Evaluate a Saved Checkpoint

```powershell
python evaluate_saved_model.py --result_dir "Results\Rep-Learning\Dataset\MDD_GAN_8fold_trainGAN_evalORI\MDD_FOLD_1\YYYY-MM-DD_HH-MM" --data_dir "Dataset\MDD_GAN_8fold_trainGAN_evalORI\MDD_FOLD_1" --split test --gpu -1
```

Analyze 100s-unit and subject-level predictions:

```powershell
python analyze_saved_model_units.py --result_dir "Results\Rep-Learning\Dataset\MDD_GAN_8fold_trainGAN_evalORI\MDD_FOLD_1\YYYY-MM-DD_HH-MM" --data_dir "Dataset\MDD_GAN_8fold_trainGAN_evalORI\MDD_FOLD_1" --split test --gpu -1
```

## 8. Ablation Scripts

Run the 30-epoch ablation command:

```powershell
python run_mdd_ablation_30epochs.py --epochs 30 --gpu 0
```

Run only one condition:

```powershell
python run_mdd_ablation_30epochs.py --only no_ssp --epochs 30 --gpu 0
python run_mdd_ablation_30epochs.py --only no_gan --epochs 30 --gpu 0
python run_mdd_ablation_30epochs.py --only no_ssp_no_gan --epochs 30 --gpu 0
```
