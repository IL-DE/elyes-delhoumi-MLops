import argparse
from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
    predict,
)

# Client exemple : CreditScore, Gender, Age, Tenure, Balance,
# NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary
SAMPLE = [[850, 0, 43, 2, 125510.82, 1, 1, 1, 79084.10]]


def run_all():
    """Exécute tout le pipeline : prepare, train, evaluate, predict."""
    print("=== 1) Prepare ===")
    x_train, x_test, y_train, y_test = prepare_data()
    print("Data prepared.")

    print("=== 2) Train ===")
    model = train_model(x_train, y_train)
    save_model(model)
    print("Model trained and saved.")

    print("=== 3) Evaluate ===")
    model = load_model()
    evaluate_model(model, x_test, y_test)

    print("=== 4) Predict ===")
    print("Prediction:", predict(SAMPLE))


def main():
    """Lit les arguments de la ligne de commande et lance les étapes demandées."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true", help="Prepare the data")
    parser.add_argument("--train", action="store_true", help="Train the model")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate the model")
    parser.add_argument("--predict", action="store_true", help="Predict on a sample")
    parser.add_argument("--save", action="store_true", help="Train and save the model")
    parser.add_argument("--load", action="store_true", help="Load the model")
    parser.add_argument("--all", action="store_true", help="Run the whole pipeline")
    args = parser.parse_args()

    if args.all:
        run_all()
        return

    if args.prepare:
        prepare_data()
        print("Data prepared.")

    if args.train or args.save:
        x_train, x_test, y_train, y_test = prepare_data()
        model = train_model(x_train, y_train)
        save_model(model)
        print("Model trained and saved.")

    if args.evaluate:
        x_train, x_test, y_train, y_test = prepare_data()
        model = load_model()
        evaluate_model(model, x_test, y_test)

    if args.predict:
        print("Prediction:", predict(SAMPLE))

    if args.load:
        prepare_data()
        load_model()


if __name__ == "__main__":
    main()
