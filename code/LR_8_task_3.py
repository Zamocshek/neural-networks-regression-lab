import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, learning_curve

from regression_lab import SEED, polynomial, save_plot, save_result, sine_split


def main():
    x_train, _, y_train, _ = sine_split()
    folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
    sizes = [12, 16, 24, 32, 40, 50, 64]
    models = (
        ("Лінійна", LinearRegression()),
        ("Поліном 2", polynomial(2)),
        ("Поліном 10", polynomial(10)),
    )
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.65), layout="constrained")
    output = {}
    print("Криві навчання   5 згортків   метрика RMSE   тестові дані відкладено")
    for ax, (name, model) in zip(axes, models, strict=True):
        n, train, validation = learning_curve(
            model, x_train, y_train, cv=folds, train_sizes=sizes,
            scoring="neg_root_mean_squared_error", shuffle=True, random_state=SEED,
            error_score="raise",
        )
        train = (-train).mean(axis=1)
        validation = (-validation).mean(axis=1)
        assert np.isfinite(train).all() and np.isfinite(validation).all()
        output[name] = {"sizes": n.tolist(), "train_rmse": train.tolist(), "validation_rmse": validation.tolist()}
        print(f"{name:10}  n={n[0]:2}   RMSE: {train[0]:.4f} / {validation[0]:.4f}"
              f"    n={n[-1]:2}   RMSE: {train[-1]:.4f} / {validation[-1]:.4f}")
        ax.plot(n, train, "o-", color="#246396", label="Навчання")
        ax.plot(n, validation, "s-", color="#b45529", label="Валідація")
        if name == "Поліном 10":
            ax.set_yscale("log")
        ax.set(title=name, xlabel="Навчальні зразки", ylabel="RMSE")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="best")
    save_plot(fig, "task_8_3")
    save_result("task_8_3", output)


if __name__ == "__main__":
    main()
