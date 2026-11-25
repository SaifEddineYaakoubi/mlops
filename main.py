"""Point d'entrée : exécute les étapes du pipeline via des arguments CLI.

Exemples :
    python main.py --prepare
    python main.py --train
    python main.py --evaluate
    python main.py --all
"""

import argparse

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

DATA_PATH = "Churn_Modelling.csv"
MODEL_PATH = "classifier.joblib"


def afficher_resultats(resultats):
    """Affiche les métriques de façon lisible."""
    print(f"Accuracy : {resultats['accuracy'] * 100:.2f} %")
    print("Matrice de confusion :")
    print(resultats["confusion_matrix"])
    print(resultats["report"])


def main():
    parser = argparse.ArgumentParser(description="Pipeline ML - churn bancaire")
    parser.add_argument(
        "--prepare", action="store_true", help="Charger et prétraiter les données"
    )
    parser.add_argument(
        "--train", action="store_true", help="Entraîner le modèle et le sauvegarder"
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Charger le modèle sauvegardé et l'évaluer",
    )
    parser.add_argument("--all", action="store_true", help="Exécuter toutes les étapes")
    args = parser.parse_args()

    if not (args.prepare or args.train or args.evaluate or args.all):
        parser.print_help()
        return

    # Les données sont nécessaires à toutes les étapes
    X_train, X_test, y_train, y_test = prepare_data(DATA_PATH)

    if args.prepare or args.all:
        print(f"Données prêtes : train={X_train.shape}, test={X_test.shape}")

    model = None

    if args.train or args.all:
        model = train_model(X_train, y_train)
        print("Modèle entraîné.")
        if args.train and not args.all:
            # Lancé seul, l'entraînement doit sauvegarder le modèle,
            # sinon il serait perdu à la fin du programme.
            save_model(model, MODEL_PATH)
            print(f"Modèle sauvegardé dans {MODEL_PATH}")

    if args.evaluate or args.all:
        if model is None:
            model = load_model(MODEL_PATH)
        afficher_resultats(evaluate_model(model, X_test, y_test))

    if args.all:
        # Sauvegarde APRÈS l'évaluation
        save_model(model, MODEL_PATH)
        print(f"Modèle sauvegardé dans {MODEL_PATH}")


if __name__ == "__main__":
    main()
