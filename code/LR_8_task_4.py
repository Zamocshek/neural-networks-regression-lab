import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from regression_lab import evaluate, plot_predictions, print_scores, save_plot, save_result


def main():
    data = load_diabetes()
    x_train, x_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.5, random_state=0
    )
    model = LinearRegression().fit(x_train, y_train)
    prediction = model.predict(x_test)
    scores = evaluate(y_test, prediction)
    weights = dict(zip(data.feature_names, map(float, model.coef_), strict=True))

    print(f"load_diabetes   ознак: {x_train.shape[1]}   навчання: {len(y_train)}   тест: {len(y_test)}")
    print(f"Вільний член: {model.intercept_:.4f}")
    print("Коефіцієнти:", "   ".join(f"{name}={value:.2f}" for name, value in weights.items()))
    print_scores("Тест", scores)

    fig, ax = plt.subplots(figsize=(6.3, 4.1), layout="constrained")
    plot_predictions(ax, y_test, prediction, "Набір даних про діабет")
    save_plot(fig, "task_8_1")
    save_result("task_8_1", {
        "n_train": len(y_train), "n_test": len(y_test), "weights": weights,
        "intercept": float(model.intercept_), "test": scores,
    })


if __name__ == "__main__":
    main()
