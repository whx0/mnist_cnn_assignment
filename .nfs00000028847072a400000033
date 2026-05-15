# main.py
import torch.nn as nn
import torch.optim as optim

from options import get_options
from model import (
    SimpleCNN,
    CONV1_CHANNELS,
    CONV2_CHANNELS,
    KERNEL_SIZE,
    DROPOUT_RATE,
    FC_HIDDEN_DIM
)
from utils import (
    ensure_dir,
    set_seed,
    get_cuda_device,
    create_dataloaders,
    count_trainable_parameters,
    train_one_epoch,
    evaluate,
    save_training_log,
    save_checkpoint
)


def main():
    args = get_options()

    ensure_dir(args.output_dir)
    set_seed(args.seed)

    device = get_cuda_device()

    train_loader, test_loader = create_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )

    model = SimpleCNN().to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=args.lr
    )

    model_config = model.model_config
    num_params = count_trainable_parameters(model)

    print("=" * 80)
    print("CNN-based MNIST Handwritten Digit Recognition")
    print("GPU execution: enabled")
    print("=" * 80)

    print("[Arguments]")
    print(f"Data directory        : {args.data_dir}")
    print(f"Output directory      : {args.output_dir}")
    print(f"Epochs                : {args.epochs}")
    print(f"Batch size            : {args.batch_size}")
    print(f"Learning rate         : {args.lr}")
    print(f"Seed                  : {args.seed}")
    print(f"Num workers           : {args.num_workers}")
    print(f"Save model            : {args.save_model}")

    print("-" * 80)

    print("[GPU]")
    print(f"Device                : {device}")
    print(f"CUDA device name      : {__import__('torch').cuda.get_device_name(0)}")

    print("-" * 80)

    print("[CNN parameters changed by editing model.py]")
    print(f"Conv1 channels        : {CONV1_CHANNELS}")
    print(f"Conv2 channels        : {CONV2_CHANNELS}")
    print(f"Kernel size           : {KERNEL_SIZE}")
    print(f"Dropout rate          : {DROPOUT_RATE}")
    print(f"FC hidden dim         : {FC_HIDDEN_DIM}")
    print(f"Trainable parameters  : {num_params:,}")

    print("=" * 80)

    history = []
    best_test_accuracy = 0.0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy, epoch_time = train_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device
        )

        test_loss, test_accuracy = evaluate(
            model=model,
            test_loader=test_loader,
            criterion=criterion,
            device=device
        )

        history.append([
            epoch,
            train_loss,
            train_accuracy,
            test_loss,
            test_accuracy,
            epoch_time
        ])

        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy * 100:.2f}% | "
            f"Test Loss: {test_loss:.4f} | "
            f"Test Acc: {test_accuracy * 100:.2f}% | "
            f"Time: {epoch_time:.2f} sec"
        )

        if args.save_model and test_accuracy > best_test_accuracy:
            best_test_accuracy = test_accuracy

            save_checkpoint(
                output_dir=args.output_dir,
                model=model,
                epoch=epoch,
                test_accuracy=test_accuracy,
                model_config=model_config
            )

    save_training_log(
        output_dir=args.output_dir,
        history=history
    )

    print("=" * 80)
    print("Training completed.")
    print(f"Final test accuracy   : {test_accuracy * 100:.2f}%")
    print(f"Training log          : {args.output_dir}/training_log.csv")

    if args.save_model:
        print(f"Best model checkpoint : {args.output_dir}/best_model.pth")

    print("=" * 80)


if __name__ == "__main__":
    main()
