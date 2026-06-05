import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def fit_svm(features, y, max_samples=10000):
    num_classes = np.unique(y, return_counts=True)[1].shape[0]
    train_size = features.shape[0]

    svm = SVC(C=np.inf, gamma="scale")
    if train_size // num_classes < 5 or train_size < 50:
        return svm.fit(features, y)

    if train_size > max_samples:
        split = train_test_split(features, y, train_size=max_samples, random_state=0, stratify=y)
        features, y = split[0], split[2]

    grid_search = GridSearchCV(
        svm,
        {
            "C": [0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000, np.inf],
            "kernel": ["rbf"],
            "gamma": ["scale"],
            "probability": [False],
            "max_iter": [10000000],
            "decision_function_shape": ["ovr"],
        },
        cv=5,
        n_jobs=5,
    )
    grid_search.fit(features, y)
    return grid_search.best_estimator_


def fit_lr(features, y, max_samples=100000):
    if features.shape[0] > max_samples:
        split = train_test_split(features, y, train_size=max_samples, random_state=0, stratify=y)
        features, y = split[0], split[2]

    classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(random_state=3407, max_iter=1000000),
    )
    classifier.fit(features, y)
    return classifier


def fit_knn(features, y):
    classifier = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1))
    classifier.fit(features, y)
    return classifier


def fit_ridge(train_features, train_y, valid_features, valid_y, max_samples=100000):
    if train_features.shape[0] > max_samples:
        split = train_test_split(train_features, train_y, train_size=max_samples, random_state=0)
        train_features, train_y = split[0], split[2]
    if valid_features.shape[0] > max_samples:
        split = train_test_split(valid_features, valid_y, train_size=max_samples, random_state=0)
        valid_features, valid_y = split[0], split[2]

    alphas = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
    valid_scores = []
    for alpha in alphas:
        model = Ridge(alpha=alpha).fit(train_features, train_y)
        valid_pred = model.predict(valid_features)
        score = np.sqrt(((valid_pred - valid_y) ** 2).mean()) + np.abs(valid_pred - valid_y).mean()
        valid_scores.append(score)

    model = Ridge(alpha=alphas[int(np.argmin(valid_scores))])
    model.fit(train_features, train_y)
    return model


def make_representation(model, data_loader):
    representations = []
    labels = []
    device = next(model.parameters()).device

    model.eval()
    with torch.no_grad():
        for batch in data_loader:
            x, targets, _ = batch
            rep = model.linear_prob(x.to(device))
            if rep.ndim != 2:
                raise RuntimeError(f"Unexpected representation shape: {rep.shape}")
            representations.append(rep.cpu())
            labels.append(targets.cpu())

    if not representations:
        raise RuntimeError("No valid representation tensors found")
    return torch.cat(representations, dim=0), torch.cat(labels, dim=0)
