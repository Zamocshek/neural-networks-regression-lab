import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression

from regression_lab import evaluate, polynomial, print_scores, save_plot, save_result, sine_split, sine_variant


def main():
    x, y = sine_variant()
    x_train, x_test, y_train, y_test = sine_split()
    grid = np.linspace(-3, 3, 301).reshape(-1, 1)
    fig, ax = plt.subplots(figsize=(8, 3.9), layout="constrained")
    ax.scatter(x_train[:, 0], y_train, color="#747b82", s=17, alpha=0.65, label="Навчання")
    ax.scatter(x_test[:, 0], y_test, facecolors="none", edgecolors="#343434", s=31, label="Тест")
    ax.plot(grid[:, 0], np.sin(grid[:, 0]), ":", color="#555e4b", label="sin(x) без шуму")

    models = (
        ("Лінійна", LinearRegression(), "#b45529"),
        ("Поліном 2", polynomial(2), "#246396"),
        ("Поліном 3", polynomial(3), "#2c8259"),
    )
    output = {}
    print("Варіант 7: y = sin(x) + U(-0.5, 0.5), 100 точок, seed=42")
    print(f"Навчання: {len(y_train)}   тест: {len(y_test)}")
    for name, model, color in models:
        model.fit(x_train, y_train)
        test = evaluate(y_test, model.predict(x_test))
        linear = model.named_steps["linearregression"] if name.startswith("Поліном") else model
        output[name] = {"test": test, "weights": linear.coef_.tolist(), "intercept": float(linear.intercept_)}
        print_scores(name, test)
        print(f"  b={linear.intercept_:.5f}   коефіцієнти: " + ", ".join(f"{v:.5f}" for v in linear.coef_))
        ax.plot(grid[:, 0], model.predict(grid), color=color, label=name)
    quad = models[1][1].named_steps["polynomialfeatures"]
    example = {"x0": float(x[0, 0]), "poly_x0": quad.transform(x[:1])[0].tolist()}
    print(f"X[0]={example['x0']:.0f}   X_poly[0]={example['poly_x0']}")
    assert len(x) == len(y) == 100
    ax.set(xlabel="Ознака x", ylabel="Цільова змінна y")
    ax.grid(alpha=0.2)
    ax.legend(ncols=2, loc="best")
    save_plot(fig, "task_8_2")
    save_result("task_8_2", {"models": output, "example": example})


if __name__ == "__main__":
    main()
