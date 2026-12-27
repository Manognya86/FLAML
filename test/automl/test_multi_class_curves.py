import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import precision_recall_curve, roc_curve

from flaml.automl.ml import multi_class_curves


def _data(n_classes=4, n_samples=200):
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, n_classes, n_samples)
    y_pred_proba = rng.random((n_samples, n_classes)) + np.eye(n_classes)[y_true]
    return y_true, y_pred_proba / y_pred_proba.sum(axis=1, keepdims=True)


def _check(curves, y_true, y_pred_proba, classes, curve_func):
    curve_x, curve_y = curves
    present = [i for i, label in enumerate(classes) if label in set(y_true)]
    assert list(curve_x) == list(curve_y) == present
    for i in present:
        x, y, _ = curve_func(np.asarray(y_true) == classes[i], y_pred_proba[:, i])
        np.testing.assert_allclose(curve_x[i], x)
        np.testing.assert_allclose(curve_y[i], y)


@pytest.mark.parametrize("curve_func", [roc_curve, precision_recall_curve])
@pytest.mark.parametrize("absent", [[], [0], [1], [3], [0, 2]])
def test_curves_use_the_column_of_their_class(curve_func, absent):
    y_true, y_pred_proba = _data()
    keep = ~np.isin(y_true, absent)
    y_true, y_pred_proba = y_true[keep], y_pred_proba[keep]
    _check(multi_class_curves(y_true, y_pred_proba, curve_func), y_true, y_pred_proba, range(4), curve_func)

    names = np.array(["a", "b", "c", "d"])
    for labels in (names[y_true], pd.Series(names[y_true], index=range(10, 10 + len(y_true)))):
        curves = multi_class_curves(labels, y_pred_proba, curve_func, classes=names)
        _check(curves, labels, y_pred_proba, names, curve_func)


def test_all_labels_present_without_classes():
    y_true, y_pred_proba = _data(3)
    names = np.array(["a", "b", "c"])[y_true]
    for labels, classes in ((names, ["a", "b", "c"]), (y_true + 1, [1, 2, 3])):
        curves = multi_class_curves(labels, pd.DataFrame(y_pred_proba), roc_curve)
        _check(curves, labels, y_pred_proba, classes, roc_curve)


def test_unknown_column_labels_raise():
    y_true, y_pred_proba = _data(3)
    names = np.array(["a", "b", "c"])[y_true]
    keep = names != "a"
    with pytest.raises(ValueError, match="classes"):
        multi_class_curves(names[keep], y_pred_proba[keep], roc_curve)
    with pytest.raises(ValueError, match="3 columns, but there are 2 classes"):
        multi_class_curves(names, y_pred_proba, roc_curve, classes=["a", "b"])
