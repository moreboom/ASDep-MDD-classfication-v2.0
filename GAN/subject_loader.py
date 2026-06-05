from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io


@dataclass
class SubjectGANData:
    data: np.ndarray
    csp_data: np.ndarray
    label: np.ndarray
    cov: np.ndarray
    dis_mean: np.ndarray
    dis_std: np.ndarray
    p_matrix: np.ndarray
    b_matrix: np.ndarray
    w_projection: np.ndarray


def _as_channel_time(array, channel_count=19):
    array = np.asarray(array, dtype=np.float32)
    if array.ndim != 3:
        raise ValueError(f"Expected 3D EEG array, got shape {array.shape}")
    if array.shape[1] == channel_count:
        return array
    if array.shape[2] == channel_count:
        return np.transpose(array, (0, 2, 1))
    raise ValueError(f"Could not infer channel axis for shape {array.shape}")


def load_subject_mat(input_dir, subject_id, prefix="H", channel_count=19):
    input_dir = Path(input_dir)
    mat_path = input_dir / f"{prefix}_S{subject_id}_EC_{channel_count}.mat"
    if not mat_path.exists():
        raise FileNotFoundError(mat_path)

    mat = scipy.io.loadmat(mat_path)
    return SubjectGANData(
        data=_as_channel_time(mat["data"], channel_count=channel_count),
        csp_data=_as_channel_time(mat["csp_data"], channel_count=channel_count),
        label=np.asarray(mat["label"]).squeeze().astype(np.int64),
        cov=np.asarray(mat["Cov"], dtype=np.float32),
        dis_mean=np.asarray(mat["Dis_mean"], dtype=np.float32),
        dis_std=np.asarray(mat["Dis_std"], dtype=np.float32),
        p_matrix=np.asarray(mat["PP"], dtype=np.float32),
        b_matrix=np.asarray(mat["BB"], dtype=np.float32),
        w_projection=np.asarray(mat["Wb"], dtype=np.float32),
    )


def class_view(subject_data, class_id):
    indices = np.where(subject_data.label == class_id)[0]
    if len(indices) == 0:
        return None
    return (
        subject_data.data[indices],
        subject_data.csp_data[indices],
        subject_data.label[indices],
    )


def select_class_matrix(array, class_id):
    array = np.asarray(array)
    if array.ndim >= 3 and array.shape[-1] > class_id:
        return array[..., class_id]
    if array.ndim >= 2 and array.shape[-1] > class_id:
        return array[:, class_id]
    return array
