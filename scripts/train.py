import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from utils.dataset import VisemePseudoDataset
from models.viseme_regression import VisemeRegressor
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, r2_score


print("PyTorch version:", torch.__version__)
print("MPS available:", torch.backends.mps.is_available())
print("MPS built:", torch.backends.mps.is_built())


def collate_fn(batch):
    mels, opens = zip(*batch)
    lengths = [m.shape[0] for m in mels]

    max_len = max(lengths)
    B = len(mels)

    mel_batch = torch.zeros(B, max_len, 80)
    open_batch = torch.zeros(B, max_len)
    length_batch = torch.tensor(lengths)

    for i in range(B):
        T = lengths[i]
        mel_batch[i, :T] = mels[i]
        open_batch[i, :T] = opens[i]

    return mel_batch, open_batch, length_batch


# =====================================================
# 图形保存
# =====================================================
def save_plot(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_loss_curves(train_losses, test_losses):
    plt.figure()
    plt.plot(train_losses, label="Train Loss")
    plt.plot(test_losses, label="Test Loss")
    plt.title("Train vs Test Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    save_plot("plots/train_test_loss_curve.png")


def plot_loss_histogram(batch_losses, epoch, is_test=False):
    plt.figure()
    plt.hist(batch_losses, bins=20)
    title = "Test Loss Distribution" if is_test else "Train Loss Distribution"
    plt.title(f"{title} (Epoch {epoch})")
    tag = "test" if is_test else "train"
    save_plot(f"plots/loss_hist_{tag}_epoch_{epoch}.png")


def plot_pred_vs_true(true_open, pred_open, epoch, split="test"):
    plt.figure(figsize=(10, 4))
    plt.plot(true_open, label="True", linewidth=2)
    plt.plot(pred_open, label="Predicted", alpha=0.8)
    plt.title(f"Prediction vs Ground Truth ({split}, Epoch {epoch})")
    plt.legend()
    save_plot(f"plots/pred_vs_true_{split}_epoch_{epoch}.png")


# =====================================================
# 主训练流程
# =====================================================
def main():

    print("\n[INFO] Loading dataset...")
    dataset = VisemePseudoDataset(root="data/pseudo")

    total = len(dataset)
    test_size = int(total * 0.2)
    train_size = total - test_size

    train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

    print(f"[INFO] Train size = {train_size}, Test size = {test_size}")

    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False, collate_fn=collate_fn)

    model = VisemeRegressor(n_mels=80, hidden=128, gru_layers=2)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    EPOCHS = 10
    train_losses, test_losses = [], []
    best_test_loss = 999

    print("\n[INFO] Start Training...\n")

    for epoch in range(1, EPOCHS + 1):

        # ============================
        # TRAIN
        # ============================
        model.train()
        total_train_loss = 0
        batch_train_losses = []

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} [Train]")
        for mel, open_rate, lengths in pbar:
            optimizer.zero_grad()
            pred = model(mel)
            loss = criterion(pred, open_rate)
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()
            batch_train_losses.append(loss.item())
            pbar.set_postfix({"train_loss": loss.item()})

        avg_train = total_train_loss / len(train_loader)
        train_losses.append(avg_train)
        print(f"[TRAIN] Epoch {epoch}: avg loss = {avg_train:.4f}")

        plot_loss_histogram(batch_train_losses, epoch, is_test=False)

        # ============================
        # TEST
        # ============================
        model.eval()
        total_test_loss = 0
        batch_test_losses = []
        all_true = []
        all_pred = []

        with torch.no_grad():
            pbar2 = tqdm(test_loader, desc=f"Epoch {epoch}/{EPOCHS} [Test]")
            for mel, open_rate, lengths in pbar2:
                pred = model(mel)
                loss = criterion(pred, open_rate)

                total_test_loss += loss.item()
                batch_test_losses.append(loss.item())
                pbar2.set_postfix({"test_loss": loss.item()})

                # ✨ 只收集有效帧：按长度裁剪
                for b in range(len(lengths)):
                    T = lengths[b].item()
                    all_true.append(open_rate[b, :T].cpu().numpy())
                    all_pred.append(pred[b, :T].cpu().numpy())

        avg_test = total_test_loss / len(test_loader)
        test_losses.append(avg_test)

        # ✨ 拼接所有 frame
        all_true = np.concatenate(all_true)
        all_pred = np.concatenate(all_pred)

        test_mae = mean_absolute_error(all_true, all_pred)
        test_r2 = r2_score(all_true, all_pred)

        print(f"[TEST] Epoch {epoch}: avg loss = {avg_test:.4f}, MAE = {test_mae:.4f}, R2 = {test_r2:.4f}")

        plot_loss_histogram(batch_test_losses, epoch, is_test=True)

        # ===================================
        # Random sample prediction plot
        # ===================================
        sample_mel, sample_open = test_dataset[np.random.randint(len(test_dataset))]
        sample_pred = model(sample_mel.unsqueeze(0)).detach().cpu().numpy()[0]

        plot_pred_vs_true(
            sample_open.numpy(), sample_pred, epoch, split="test"
        )

        if avg_test < best_test_loss:
            best_test_loss = avg_test
            torch.save(model.state_dict(), "models/best_model.pt")
            print("[INFO] Saved best model → models/best_model.pt")

    plot_loss_curves(train_losses, test_losses)

    print("\n[INFO] Training complete. All plots saved to ./plots/")


if __name__ == "__main__":
    main()
