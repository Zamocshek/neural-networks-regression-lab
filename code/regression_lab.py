from pathlib import Path
import json
import pickle

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    explained_variance_score,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
SEED = 42

METRICS = {
    "MAE": mean_absolute_error,
    "MSE": mean_squared_error,
    "MedAE": median_absolute_error,
    "EVS": explained_variance_score,
    "R2": r2_score,
}


def evaluate(y, prediction):
    return {name: float(metric(y, prediction)) for name, metric in METRICS.items()}


def print_scores(name, scores):
    print(name + "   " + "   ".join(f"{key}={value:.4f}" for key, value in scores.items()))


def save_result(name, result):
    (RESULTS / f"{name}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def save_plot(fig, name):
    fig.savefig(RESULTS / f"{name}.png", dpi=180, facecolor="white")
    plt.close(fig)


def read_data(filename):
    data = np.loadtxt(DATA / filename, delimiter=",")
    return data[:, :-1], data[:, -1]


def ordered_split(x, y):
    boundary = int(0.8 * len(y))
    return x[:boundary], x[boundary:], y[:boundary], y[boundary:]


def polynomial(degree):
    return make_pipeline(PolynomialFeatures(degree=degree, include_bias=False), LinearRegression())


def plot_predictions(ax, actual, predicted, title):
    ax.scatter(actual, predicted, s=22, alpha=0.62, color="#235d95")
    lower = min(actual.min(), predicted.min())
    upper = max(actual.max(), predicted.max())
    ax.plot([lower, upper], [lower, upper], "--", color="#6e6e6e", label="Ідеальний прогноз")
    ax.set(title=title, xlabel="Фактичне значення", ylabel="Передбачене значення")
    ax.grid(alpha=0.2)
    ax.legend(loc="best")


def single_variable(filename, task):
    x, y = read_data(filename)
    x_train, x_test, y_train, y_test = ordered_split(x, y)
    model = LinearRegression().fit(x_train, y_train)
    prediction = model.predict(x_test)
    scores = evaluate(y_test, prediction)

    model_path = RESULTS / f"{task}_model.pkl"
    with model_path.open("wb") as stream:
        pickle.dump(model, stream)
    with model_path.open("rb") as stream:
        restored = pickle.load(stream)
    reloaded_prediction = restored.predict(x_test)
    np.testing.assert_array_equal(prediction, reloaded_prediction)

    grid = np.linspace(x.min(), x.max(), 200).reshape(-1, 1)
    fig, ax = plt.subplots(figsize=(7.1, 3.8), layout="constrained")
    ax.scatter(x_train[:, 0], y_train, label="Навчання", color="#235d95", s=27, alpha=0.7)
    ax.scatter(x_test[:, 0], y_test, label="Тест", color="#b85223", marker="^", s=39)
    ax.plot(grid[:, 0], model.predict(grid), label="Лінійна регресія", color="#252525")
    ax.set(xlabel="Ознака x", ylabel="Цільова змінна y")
    ax.grid(alpha=0.2)
    ax.legend()
    save_plot(fig, task)

    save_result(task, {
        "source": filename, "n_train": len(y_train), "n_test": len(y_test),
        "intercept": float(model.intercept_), "slope": float(model.coef_[0]),
        "test": scores, "reloaded_mae": float(mean_absolute_error(y_test, reloaded_prediction)),
    })
    print(f"{filename}   навчання: {len(y_train)}   тест: {len(y_test)}")
    print(f"Модель: y = {model.intercept_:.5f} {model.coef_[0]:+.5f} x")
    print_scores("Тест", scores)
    print(f"Після читання {model_path.name} MAE={scores['MAE']:.4f}   Прогнози збігаються.")


def sine_variant():
    rng = np.random.default_rng(SEED)
    x = np.linspace(-3, 3, 100).reshape(-1, 1)
    y = np.sin(x[:, 0]) + rng.uniform(-0.5, 0.5, size=len(x))
    return x, y


def sine_split():
    x, y = sine_variant()
    return train_test_split(x, y, test_size=0.2, random_state=SEED)
