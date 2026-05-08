import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.model_selection import KFold
from sklearn.decomposition import PCA
import numpy as np


# ---------------------------
# Load and Normalize Data
# ---------------------------
actual_maps = np.load(r'C:\Users\ADMIN\Y7gamb_true_all.npy') #Stage1 results
predicted_maps = np.load(r'C:\Users\ADMIN\Y7gamb_pred_all.npy') #Stage1 results


pca_components =100
# ---------------------------
# GAN Models
# ---------------------------
class Generator(nn.Module):
    def __init__(self, input_dim=100):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim * 2, 2048),
            nn.LayerNorm(2048),
            nn.LeakyReLU(0.2),
            nn.Linear(2048, 2048),
            nn.LayerNorm(2048),
            nn.LeakyReLU(0.2),
            nn.Linear(2048, input_dim)
        )

    def forward(self, x, cond):
        return x + self.model(torch.cat([x, cond], dim=1))

class Discriminator(nn.Module):
    def __init__(self, input_dim=100):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim * 2, 1024),
            nn.LeakyReLU(0.2),
            nn.Linear(1024, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 1),
            nn.Sigmoid()
        )

    def forward(self, x, cond):
        return self.model(torch.cat([x, cond], dim=1))

# ---------------------------
# Loss Functions
# ---------------------------
def correlation_loss(pred, target):
    vx = pred - pred.mean(dim=1, keepdim=True)
    vy = target - target.mean(dim=1, keepdim=True)
    corr = torch.sum(vx * vy, dim=1) / (torch.norm(vx, dim=1) * torch.norm(vy, dim=1) + 1e-8)
    return 1 - corr.mean()

def cosine_loss(pred, target):
    pred_norm = pred / (pred.norm(dim=1, keepdim=True) + 1e-8)
    target_norm = target / (target.norm(dim=1, keepdim=True) + 1e-8)
    return 1 - (pred_norm * target_norm).sum(dim=1).mean()

# ---------------------------
# K-Fold Cross-Validation Setup
# ---------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

kf = KFold(n_splits=5, shuffle=True, random_state=42)
fold_results = []

batch_size = 16
num_epochs = 100
lambda_l1 = 50
lambda_corr = 20
lambda_cos = 5
patience = 15

actual = []
predictions = []

# ---------------------------
# Start K-Fold Loop
# ---------------------------
for fold, (train_idx, test_idx) in enumerate(kf.split(predicted_maps)):

    print(f"\n===== Fold {fold + 1} / 5 =====")

    # -----------------------------------
    # Split ORIGINAL DATA FIRST
    # -----------------------------------
    X_trainval_full = predicted_maps[train_idx]
    Y_trainval_full = actual_maps[train_idx]

    X_test_full = predicted_maps[test_idx]
    Y_test_full = actual_maps[test_idx]

    # -----------------------------------
    # Validation Split
    # -----------------------------------
    indices = np.random.permutation(len(X_trainval_full))

    val_size = int(0.2 * len(indices))

    val_idx = indices[:val_size]
    train_only_idx = indices[val_size:]

    X_train_full = X_trainval_full[train_only_idx]
    Y_train_full = Y_trainval_full[train_only_idx]

    X_val_full = X_trainval_full[val_idx]
    Y_val_full = Y_trainval_full[val_idx]

    # -----------------------------------
    # FIT PCA ONLY ON TRAINING DATA
    # -----------------------------------
    pca_X = PCA(n_components=pca_components)
    pca_Y = PCA(n_components=pca_components)

    X_train = pca_X.fit_transform(X_train_full)
    Y_train = pca_Y.fit_transform(Y_train_full)

    # Transform validation/test using TRAIN PCA
    X_val = pca_X.transform(X_val_full)
    Y_val = pca_Y.transform(Y_val_full)

    X_test = pca_X.transform(X_test_full)
    Y_test = pca_Y.transform(Y_test_full)

    print("PCA shapes:",
          X_train.shape,
          Y_train.shape)

    # -----------------------------------
    # Convert to tensors
    # -----------------------------------
    X_train = torch.tensor(X_train, dtype=torch.float32).to(device)
    Y_train = torch.tensor(Y_train, dtype=torch.float32).to(device)

    X_val = torch.tensor(X_val, dtype=torch.float32).to(device)
    Y_val = torch.tensor(Y_val, dtype=torch.float32).to(device)

    X_test = torch.tensor(X_test, dtype=torch.float32).to(device)
    Y_test = torch.tensor(Y_test, dtype=torch.float32).to(device)

    # -----------------------------------
    # Initialize Models
    # -----------------------------------
    G = Generator(input_dim=pca_components).to(device)
    D = Discriminator(input_dim=pca_components).to(device)

    criterion = nn.BCELoss()
    l1_loss = nn.L1Loss()

    opt_G = optim.Adam(G.parameters(), lr=1e-4)
    opt_D = optim.Adam(D.parameters(), lr=1e-4)

    # -----------------------------------
    # Generator Pretraining
    # -----------------------------------
    print("Pretraining Generator...")

    for epoch in range(10):

        perm = torch.randperm(X_train.size(0))
        total_loss = 0

        for i in range(0, X_train.size(0), batch_size):

            idx = perm[i:i + batch_size]

            x, y = X_train[idx], Y_train[idx]

            opt_G.zero_grad()

            pred = G(x, x)

            loss = correlation_loss(pred, y) + l1_loss(pred, y)

            loss.backward()
            opt_G.step()

            total_loss += loss.item()

        print(f"Pretrain Epoch {epoch+1}/10 | Loss: {total_loss:.4f}")

    # -----------------------------------
    # Adversarial Training
    # -----------------------------------
    best_val_corr = -1
    counter = 0

    print("Starting adversarial training...")

    for epoch in range(num_epochs):

        perm = torch.randperm(X_train.size(0))

        d_loss_total = 0
        g_loss_total = 0

        for i in range(0, X_train.size(0), batch_size):

            idx = perm[i:i + batch_size]

            x, y = X_train[idx], Y_train[idx]

            x_noisy = x + 0.01 * torch.randn_like(x)

            # -------------------
            # Train Discriminator
            # -------------------
            D.zero_grad()

            real_out = D(y, x_noisy)

            fake = G(x_noisy, x_noisy).detach()

            fake_out = D(fake, x_noisy)

            real_labels = torch.ones_like(real_out)
            fake_labels = torch.zeros_like(fake_out)

            d_loss = (
                criterion(real_out, real_labels) +
                criterion(fake_out, fake_labels)
            )

            d_loss.backward()
            opt_D.step()

            # -------------------
            # Train Generator
            # -------------------
            G.zero_grad()

            fake = G(x_noisy, x_noisy)

            fake_out = D(fake, x_noisy)

            g_adv = criterion(fake_out, real_labels)
            g_l1 = l1_loss(fake, y)
            g_corr = correlation_loss(fake, y)
            g_cos = cosine_loss(fake, y)

            g_loss = (
                g_adv +
                lambda_l1 * g_l1 +
                lambda_corr * g_corr +
                lambda_cos * g_cos
            )

            g_loss.backward()
            opt_G.step()

            d_loss_total += d_loss.item()
            g_loss_total += g_loss.item()

        # -----------------------------------
        # Validation
        # -----------------------------------
        G.eval()

        with torch.no_grad():

            val_pred = G(X_val, X_val).cpu().numpy()
            val_true = Y_val.cpu().numpy()

            val_corr = np.mean([
                np.corrcoef(p, t)[0, 1]
                for p, t in zip(val_pred, val_true)
            ])

        G.train()

        print(
            f"Epoch {epoch+1}/{num_epochs} | "
            f"D Loss: {d_loss_total:.4f} | "
            f"G Loss: {g_loss_total:.4f} | "
            f"Val Corr: {val_corr:.4f}"
        )

        if val_corr > best_val_corr:

            best_val_corr = val_corr
            best_weights = G.state_dict()

            counter = 0

        else:

            counter += 1

            if counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    # -----------------------------------
    # Test Evaluation
    # -----------------------------------
    G.load_state_dict(best_weights)

    G.eval()

    with torch.no_grad():

        refined_pca = G(X_test, X_test).cpu().numpy()

        # IMPORTANT:
        # inverse transform using TRAIN PCA ONLY
        refined_full = pca_Y.inverse_transform(refined_pca)

        ground_truth = pca_Y.inverse_transform(
            Y_test.cpu().numpy()
        )

        corr_score = np.mean([
            np.corrcoef(r, t)[0, 1]
            for r, t in zip(refined_full, Y_test)
        ])

        mse_score = np.mean(
            (refined_full - Y_test) ** 2
        )

    print(
        f"Fold {fold+1} | "
        f"Test Corr: {corr_score:.4f} | "
        f"Test MSE: {mse_score:.4f}"
    )

    fold_results.append((corr_score, mse_score))

    actual.append(ground_truth)
    predictions.append(refined_full)