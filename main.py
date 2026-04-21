from src.pipeline import run_preprocessing
from src.train import train_model
from src.evaluate import evaluate_model

if __name__ == "__main__":
    print("Step 1: Preprocessing")
    run_preprocessing()

    print("\nStep 2: Training ViT model")
    train_model(epochs=10, lr=5e-5, batch_size=16)

    print("\nStep 3: Evaluating model")
    evaluate_model()