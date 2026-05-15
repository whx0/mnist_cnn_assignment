# options.py
import argparse


def get_options():
    parser = argparse.ArgumentParser(
        description="CNN-based MNIST handwritten digit recognition on GPU"
    )

    # ============================================================
    # Path settings
    # ============================================================
    parser.add_argument(
        "--data_dir",
        type=str,
        default="./data",
        help="Directory where the MNIST dataset will be downloaded."
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="./outputs",
        help="Directory to save logs and model checkpoints."
    )

    # ============================================================
    # Hyperparameters adjusted by command-line arguments
    # ============================================================
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Number of training epochs. Default: 5"
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Mini-batch size. Default: 64"
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Learning rate. Default: 0.001"
    )

    # ============================================================
    # Execution settings
    # ============================================================
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed. Default: 42"
    )

    parser.add_argument(
        "--num_workers",
        type=int,
        default=2,
        help="Number of DataLoader workers. Default: 2"
    )

    # ============================================================
    # Saving option
    # ============================================================
    parser.add_argument(
        "--save_model",
        action="store_true",
        help="Save the best model according to test accuracy."
    )

    args = parser.parse_args()

    # ============================================================
    # Validation
    # ============================================================
    if args.epochs <= 0:
        raise ValueError("--epochs must be greater than 0.")

    if args.batch_size <= 0:
        raise ValueError("--batch_size must be greater than 0.")

    if args.lr <= 0:
        raise ValueError("--lr must be greater than 0.")

    if args.num_workers < 0:
        raise ValueError("--num_workers must be 0 or larger.")

    return args
