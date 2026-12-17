import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

from regression_lab import (
    evaluate, ordered_split, plot_predictions, polynomial,
    print_scores, read_data, save_plot, save_result,
)


def main():
    x, y = read_data("data_multivar_regr.txt")
    x_train, x_test, y_train, y_test = ordered_split(x, y)
    models = {"Лінійна": LinearRegression(), "Поліном 10": polynomial(10)}
    probe = [[7.75, 6.35, 5.56]]
    reference_y = float(y[10])
    np.testing.assert_allclose(x[10], [7.66, 6.29, 5.66])
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), layout="constrained")
    result = {"n_train": len(y_train), "n_test": len(y_test), "nearby_target": reference_y, "models": {}}
    print(f"data_multivar_regr.txt   навчання: {len(y_train)}   тест: {len(y_test)}")
    print(f"Точка прогнозу: {probe[0]}   ціль сусіднього рядка: {reference_y:.2f}")
    for ax, (name, model) in zip(axes, models.items(), strict=True):
        model.fit(x_train, y_train)
        prediction = model.predict(x_test)
        test = evaluate(y_test, prediction)
        train = evaluate(y_train, model.predict(x_train))
        probe_prediction = float(model.predict(probe)[0])
        probe_delta = abs(probe_prediction - reference_y)
        result["models"][name] = {
            "test": test, "train": train, "probe": probe_prediction, "probe_delta": probe_delta,
        }
        plot_predictions(ax, y_test, prediction, name)
        print_scores(name, test)
        print(f"  прогноз точки={probe_prediction:.4f}   |відхилення від 41,35|={probe_delta:.4f}")
    result["poly_features"] = models["Поліном 10"].named_steps["polynomialfeatures"].n_output_features_
    print(f"Поліноміальних ознак: {result['poly_features']}")
    save_plot(fig, "task_7_3")
    save_result("task_7_3", result)


if __name__ == "__main__":
    main()
