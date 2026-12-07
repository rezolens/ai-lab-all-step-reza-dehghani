"""پیاده سازی الگوریتم اصلی پروژه تشخیص اعداد دست نویس.

نقش من در گام ۵ «کد» است و وظیفه ام پیاده سازی الگوریتم اصلی است.
شبه کد و تقسیم الگوریتم را نفر قبلی (طراح) در گام قبل نوشته است و من
همان بخش ها را به کد تبدیل کرده ام.

این فایل فقط خود الگوریتم را پیاده سازی می کند. بارگذاری داده، نرمال
سازی ورودی و محاسبه معیارهای ارزیابی کار نفر بعدی است. برای همین
توابع این فایل فقط دو آرایه می گیرند: تصاویر و برچسب ها.
"""

from __future__ import annotations

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# همان عدد ثابتی که در طرح گام قبل تعیین شد
RANDOM_STATE = 42


def flatten_images(images: np.ndarray) -> np.ndarray:
    """مرحله Flatten شبه کد.

    تصویر ۲۸×۲۸ به یک بردار ۷۸۴ بعدی تبدیل می شود تا بتوان فاصله
    دو تصویر را حساب کرد.
    """
    images = np.asarray(images)
    if images.ndim != 3:
        raise ValueError(
            f"images must have shape (n, height, width), got {images.shape}"
        )
    return images.reshape(len(images), -1).astype(np.float32)


class KNearestNeighbours:
    """پیاده سازی KNN از صفر با NumPy.

    این همان چهار مرحله شبه کد است: محاسبه فاصله، انتخاب K همسایه،
    رای گیری و انتخاب رقم.
    """

    def __init__(self, n_neighbours: int = 5, chunk_size: int = 256) -> None:
        if n_neighbours < 1:
            raise ValueError("n_neighbours must be at least 1")
        self.n_neighbours = n_neighbours
        self.chunk_size = chunk_size
        self.X_train: np.ndarray | None = None
        self.y_train: np.ndarray | None = None
        self.n_classes = 0
        self._train_sq_norms: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNearestNeighbours":
        """مرحله یادگیری KNN فقط ذخیره نمونه های آموزش است."""
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)

        if X.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X.shape}")
        if len(X) != len(y):
            raise ValueError("X and y must have the same length")
        if len(X) < self.n_neighbours:
            raise ValueError("fewer training samples than neighbours")

        self.X_train = X
        self.y_train = y
        self.n_classes = int(y.max()) + 1
        # برای سرعت، اندازه هر بردار آموزش را یک بار حساب می کنم
        self._train_sq_norms = np.einsum("ij,ij->i", X, X)
        return self

    def _squared_distances(self, batch: np.ndarray) -> np.ndarray:
        """فاصله اقلیدسی مربع هر نمونه آزمون از همه نمونه های آموزش."""
        assert self.X_train is not None and self._train_sq_norms is not None
        batch_sq_norms = np.einsum("ij,ij->i", batch, batch)[:, None]
        # (a - b)^2 = |a|^2 + |b|^2 - 2 a.b
        return (
            batch_sq_norms
            + self._train_sq_norms[None, :]
            - 2.0 * batch @ self.X_train.T
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        """مرحله پیش بینی: انتخاب K همسایه، رای گیری و برگرداندن رقم."""
        if self.X_train is None or self.y_train is None:
            raise RuntimeError("call fit before predict")

        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X.shape}")
        if X.shape[1] != self.X_train.shape[1]:
            raise ValueError(
                f"expected {self.X_train.shape[1]} features, got {X.shape[1]}"
            )

        predictions = np.empty(len(X), dtype=np.int64)

        for start in range(0, len(X), self.chunk_size):
            batch = X[start : start + self.chunk_size]
            distances = self._squared_distances(batch)

            # انتخاب K همسایه نزدیک تر. اگر K از تعداد نمونه ها بیشتر بود
            # مجبوریم همه را مرتب کنیم.
            if self.n_neighbours >= self.X_train.shape[0]:
                neighbours = np.argsort(distances, axis=1)[:, : self.n_neighbours]
            else:
                neighbours = np.argpartition(
                    distances, self.n_neighbours - 1, axis=1
                )[:, : self.n_neighbours]

            neighbour_labels = self.y_train[neighbours]  # (batch, k)

            # رای گیری: هر همسایه یک رای به کلاس خودش می دهد
            votes = np.zeros((len(batch), self.n_classes), dtype=np.int64)
            rows = np.repeat(np.arange(len(batch)), neighbour_labels.shape[1])
            np.add.at(votes, (rows, neighbour_labels.ravel()), 1)

            predictions[start : start + len(batch)] = votes.argmax(axis=1)

        return predictions


def build_mlp(
    hidden_layer_sizes: tuple[int, ...] = (256, 128),
    alpha: float = 1e-4,
    batch_size: int = 128,
    learning_rate_init: float = 1e-3,
    max_iter: int = 100,
) -> object:
    """پیاده سازی MLP طبق معماری طرح گام قبل.

    ورودی ۷۸۴ نورون، دو لایه پنهان ۲۵۶ و ۱۲۸ نورونی با ReLU و خروجی
    ۱۰ کلاسی با Softmax. مقیاس بندی داخل خود مدل است تا داده خام
    (۰ تا ۲۵۵) هم قابل استفاده باشد.
    """
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            activation="relu",
            solver="adam",
            alpha=alpha,
            batch_size=batch_size,
            learning_rate_init=learning_rate_init,
            max_iter=max_iter,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10,
            random_state=RANDOM_STATE,
        ),
    )


def predict_one(model, image: np.ndarray) -> int:
    """تشخیص رقم یک تصویر تکی. برای هر دو مدل بالا کار می کند."""
    vector = np.asarray(image).reshape(1, -1).astype(np.float32)
    return int(model.predict(vector)[0])
