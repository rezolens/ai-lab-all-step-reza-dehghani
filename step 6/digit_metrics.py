"""کد محاسبه معیارهای ارزیابی پروژه تشخیص اعداد دست نویس.

نقش من در گام ۶ «کد» است و وظیفه ام نوشتن کد محاسبه معیارها است.
طرح معیارها را نفر قبلی گروه (نقش طراحی: انتخاب و توجیه معیارها) نوشته
است و من همان معیارها را به کد تبدیل کرده ام.

این فایل فقط معیارها را حساب می کند. بارگذاری داده، تقسیم داده، انتخاب
ابرپارامترها، اجرای چندباره آزمایش ها و ساختن جدول نتایج کار نفر بعدی
(نقش داده و ارزیابی) است. برای همین توابع این فایل فقط برچسب واقعی و
برچسب پیش بینی شده می گیرند و به مدل خاصی وابسته نیستند.

معیارهای این فایل دقیقا همان موارد طرح هستند:
1. Accuracy
2. Macro F1 همراه با Precision و Recall هر کلاس
3. Recall هر کلاس به صورت جداگانه
4. مدل پایه (پرتکرارترین رقم)
5. ماتریس درهم ریختگی و پرتکرارترین خطاها
6. پایداری با اعتبارسنجی متقاطع طبقه بندی شده
7. زمان آموزش و پیش بینی
8. بررسی شرط های موفقیت با آستانه های طرح
"""

from __future__ import annotations

import time
from typing import Callable, Sequence

import numpy as np
from sklearn.model_selection import StratifiedKFold

# تعداد کلاس های پروژه: رقم های ۰ تا ۹
N_CLASSES = 10
DEFAULT_LABELS = tuple(range(N_CLASSES))

# همان عدد ثابت که در گام های قبل استفاده شد
RANDOM_STATE = 42

# آستانه های پیشنهادی طرح نفر قبلی برای مدل نهایی
TARGET_ACCURACY = 0.98
TARGET_MACRO_F1 = 0.98
TARGET_CLASS_RECALL = 0.95


def _check_arrays(
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """بررسی اینکه دو آرایه برچسب هم طول و یک بعدی هستند."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("y_true and y_pred must be 1D")
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"y_true and y_pred must have the same length, "
            f"got {len(y_true)} and {len(y_pred)}"
        )
    if len(y_true) == 0:
        raise ValueError("y_true is empty")

    if not np.issubdtype(y_true.dtype, np.integer):
        raise ValueError("y_true must contain integer labels")
    if not np.issubdtype(y_pred.dtype, np.integer):
        raise ValueError("y_pred must contain integer labels")

    return y_true.astype(np.int64), y_pred.astype(np.int64)


def _check_labels(labels: Sequence[int] | None) -> np.ndarray:
    """فهرست کلاس ها را مرتب و بدون تکرار برمی گرداند."""
    if labels is None:
        return np.asarray(DEFAULT_LABELS, dtype=np.int64)

    labels = np.asarray(labels, dtype=np.int64)
    if labels.ndim != 1 or len(labels) == 0:
        raise ValueError("labels must be a non empty 1D sequence")
    if len(np.unique(labels)) != len(labels):
        raise ValueError("labels must not have duplicates")
    return np.sort(labels)


def accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """نسبت پیش بینی های درست به کل نمونه ها."""
    y_true, y_pred = _check_arrays(y_true, y_pred)
    return float(np.mean(y_true == y_pred))


def confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    labels: Sequence[int] | None = None,
) -> np.ndarray:
    """ماتریس درهم ریختگی.

    سطرها رقم واقعی و ستون ها رقم پیش بینی شده هستند. خانه قطر اصلی
    پیش بینی های درست و خانه های بیرون قطر خطاها را نشان می دهند.
    """
    y_true, y_pred = _check_arrays(y_true, y_pred)
    label_list = _check_labels(labels)

    unknown_true = np.setdiff1d(np.unique(y_true), label_list)
    unknown_pred = np.setdiff1d(np.unique(y_pred), label_list)
    if len(unknown_true) or len(unknown_pred):
        raise ValueError(
            f"found labels outside the label list: "
            f"true={unknown_true.tolist()}, pred={unknown_pred.tolist()}"
        )

    # چون label_list مرتب است، جای هر رقم را می توان با searchsorted پیدا کرد
    rows = np.searchsorted(label_list, y_true)
    cols = np.searchsorted(label_list, y_pred)

    matrix = np.zeros((len(label_list), len(label_list)), dtype=np.int64)
    np.add.at(matrix, (rows, cols), 1)
    return matrix


def precision_recall_f1(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    labels: Sequence[int] | None = None,
) -> dict[str, np.ndarray]:
    """Precision، Recall، F1 و تعداد نمونه هر کلاس.

    اگر برای کلاسی هیچ پیش بینی یا هیچ نمونه واقعی وجود نداشته باشد،
    مقدار آن معیار صفر گذاشته می شود. اگر هم Precision و هم Recall صفر
    باشند، F1 هم صفر می شود.
    """
    label_list = _check_labels(labels)
    matrix = confusion_matrix(y_true, y_pred, label_list)

    true_positive = np.diag(matrix).astype(np.float64)
    actual = matrix.sum(axis=1).astype(np.float64)  # تعداد واقعی هر کلاس
    predicted = matrix.sum(axis=0).astype(np.float64)  # تعداد پیش بینی هر کلاس

    precision = np.divide(
        true_positive,
        predicted,
        out=np.zeros_like(true_positive),
        where=predicted > 0,
    )
    recall = np.divide(
        true_positive,
        actual,
        out=np.zeros_like(true_positive),
        where=actual > 0,
    )

    denominator = precision + recall
    f1 = np.divide(
        2.0 * precision * recall,
        denominator,
        out=np.zeros_like(true_positive),
        where=denominator > 0,
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": actual.astype(np.int64),
    }


def macro_f1(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    labels: Sequence[int] | None = None,
) -> float:
    """میانگین ساده F1 همه کلاس ها.

    چون میانگین ساده است، به همه رقم ها وزن یکسان داده می شود و تعداد
    نمونه های هر کلاس روی نتیجه اثر نمی گذارد.
    """
    counts = precision_recall_f1(y_true, y_pred, labels)
    return float(np.mean(counts["f1"]))


def per_class_recall(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    labels: Sequence[int] | None = None,
) -> np.ndarray:
    """Recall هر کلاس به ترتیب صعودی شماره کلاس ها."""
    counts = precision_recall_f1(y_true, y_pred, labels)
    return counts["recall"]


def top_confusions(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    labels: Sequence[int] | None = None,
    top_n: int = 5,
) -> list[dict[str, int]]:
    """پرتکرارترین خطاهای طبقه بندی.

    برای هر خطا مشخص می کند چند تصویر از رقم واقعی به چه رقمی اشتباه
    نسبت داده شده است. خطاهای با تعداد برابر به ترتیب شماره کلاس می آیند.
    """
    label_list = _check_labels(labels)
    matrix = confusion_matrix(y_true, y_pred, label_list)

    errors: list[dict[str, int]] = []
    for i, true_label in enumerate(label_list):
        for j, predicted_label in enumerate(label_list):
            if i == j:
                continue
            count = int(matrix[i, j])
            if count > 0:
                errors.append(
                    {
                        "true": int(true_label),
                        "predicted": int(predicted_label),
                        "count": count,
                    }
                )

    errors.sort(key=lambda item: (-item["count"], item["true"], item["predicted"]))
    if top_n is not None:
        if top_n < 1:
            raise ValueError("top_n must be at least 1")
        errors = errors[:top_n]
    return errors


def most_frequent_class(y_train: Sequence[int]) -> int:
    """پرتکرارترین رقم در داده آموزش.

    مدل پایه همیشه همین رقم را پیش بینی می کند. اگر دو رقم تکرار برابر
    داشته باشند، رقم کوچک تر انتخاب می شود.
    """
    y_train = np.asarray(y_train)
    if y_train.ndim != 1 or len(y_train) == 0:
        raise ValueError("y_train must be a non empty 1D array")
    if not np.issubdtype(y_train.dtype, np.integer):
        raise ValueError("y_train must contain integer labels")

    values, counts = np.unique(y_train, return_counts=True)
    return int(values[np.argmax(counts)])


def baseline_predict(y_train: Sequence[int], n_samples: int) -> np.ndarray:
    """پیش بینی مدل پایه: یک برچسب ثابت برای همه نمونه های آزمون."""
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1")
    label = most_frequent_class(y_train)
    return np.full(int(n_samples), label, dtype=np.int64)


def evaluate_predictions(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    labels: Sequence[int] | None = None,
) -> dict[str, object]:
    """محاسبه یکجای همه معیارهای طرح به جز زمان و پایداری.

    این تابع نقطه ورود اصلی برای نفر بعدی است. خروجی یک دیکشنری است که
    Accuracy، Macro F1، Precision، Recall، F1، تعداد نمونه هر کلاس،
    ماتریس درهم ریختگی و پرتکرارترین خطاها را دارد.
    """
    label_list = _check_labels(labels)
    counts = precision_recall_f1(y_true, y_pred, label_list)
    matrix = confusion_matrix(y_true, y_pred, label_list)

    return {
        "accuracy": accuracy(y_true, y_pred),
        "macro_f1": float(np.mean(counts["f1"])),
        "precision": counts["precision"],
        "recall": counts["recall"],
        "f1": counts["f1"],
        "support": counts["support"],
        "confusion_matrix": matrix,
        "top_errors": top_confusions(y_true, y_pred, label_list),
        "labels": label_list,
    }


def cross_validate_scores(
    model_factory: Callable[[], object],
    X: np.ndarray,
    y: Sequence[int],
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> dict[str, dict[str, object]]:
    """پایداری مدل با اعتبارسنجی متقاطع طبقه بندی شده.

    ورودی model_factory یک تابع است که هر بار یک مدل آموزش ندیده تازه
    برمی گرداند. دلیلش این است که هر چینش باید با مدل تازه اجرا شود و
    مدل یک چینش روی چینش بعدی اثر نگذارد. برای مدل های گام ۵ مثلا:

        cross_validate_scores(lambda: KNearestNeighbours(n_neighbours=3), X, y)

    تقسیم داده طبقه بندی شده است تا نسبت رقم ها در همه چینش ها تقریبا
    یکسان بماند. برای هر چینش Accuracy و Macro F1 حساب می شود و در آخر
    میانگین و انحراف معیار همه چینش ها برگردانده می شود.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    if len(X) != len(y):
        raise ValueError("X and y must have the same length")
    if not np.issubdtype(y.dtype, np.integer):
        raise ValueError("y must contain integer labels")
    if not callable(model_factory):
        raise TypeError("model_factory must be a function that returns a model")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")

    splitter = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )

    fold_accuracy: list[float] = []
    fold_macro_f1: list[float] = []

    for train_index, val_index in splitter.split(X, y):
        model = model_factory()
        model.fit(X[train_index], y[train_index])
        predictions = model.predict(X[val_index])

        fold_accuracy.append(accuracy(y[val_index], predictions))
        fold_macro_f1.append(macro_f1(y[val_index], predictions))

    return {
        "accuracy": {
            "folds": fold_accuracy,
            "mean": float(np.mean(fold_accuracy)),
            "std": float(np.std(fold_accuracy)),
        },
        "macro_f1": {
            "folds": fold_macro_f1,
            "mean": float(np.mean(fold_macro_f1)),
            "std": float(np.std(fold_macro_f1)),
        },
        "n_splits": n_splits,
    }


def fit_and_time(
    model: object,
    X_train: np.ndarray,
    y_train: Sequence[int],
    X_test: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    """آموزش مدل و اندازه گیری زمان آموزش و پیش بینی.

    زمان با time.perf_counter اندازه گرفته می شود. زمان پیش بینی هم به
    صورت کل ثانیه، ثانیه برای هر تصویر و تعداد تصویر در ثانیه گزارش
    می شود. مقایسه زمان مدل ها فقط وقتی منصفانه است که روی یک سخت افزار
    و با یک اندازه داده انجام شود.
    """
    X_test = np.asarray(X_test)
    if len(X_test) == 0:
        raise ValueError("X_test is empty")

    start = time.perf_counter()
    model.fit(X_train, y_train)
    train_seconds = time.perf_counter() - start

    start = time.perf_counter()
    predictions = model.predict(X_test)
    predict_seconds = time.perf_counter() - start

    n_test = len(X_test)
    timing = {
        "train_seconds": float(train_seconds),
        "predict_seconds": float(predict_seconds),
        "seconds_per_image": float(predict_seconds / n_test),
        "images_per_second": (
            float(n_test / predict_seconds) if predict_seconds > 0 else float("inf")
        ),
    }
    return predictions, timing


def check_success_conditions(
    report: dict[str, object],
    baseline_accuracy_value: float,
) -> dict[str, bool]:
    """بررسی شرط های موفقیت مدل نهایی طبق جدول طرح.

    report همان خروجی evaluate_predictions است. baseline_accuracy_value هم
    Accuracy مدل پایه روی همان مجموعه آزمون است.
    """
    recall = np.asarray(report["recall"])
    return {
        "accuracy_at_least_98_percent": bool(
            float(report["accuracy"]) >= TARGET_ACCURACY
        ),
        "macro_f1_at_least_98_percent": bool(
            float(report["macro_f1"]) >= TARGET_MACRO_F1
        ),
        "all_class_recall_at_least_95_percent": bool(
            len(recall) > 0 and bool(np.all(recall >= TARGET_CLASS_RECALL))
        ),
        "accuracy_better_than_baseline": bool(
            float(report["accuracy"]) > float(baseline_accuracy_value)
        ),
    }
