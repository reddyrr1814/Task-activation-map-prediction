import os
import pickle
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.model_selection import KFold
from sklearn.svm import SVR
# Your array
array_336 = np.array([
    '100206', '100610', '102513', '104416', '105620', '107018', '107725', '108222',
    '109830', '110007', '110613', '111009', '112112', '112314', '112516', '112920',
    '114217', '114318', '114621', '114823', '115017', '115219', '115825', '116221',
    '116726', '117930', '118023', '118124', '118225', '119126', '119732', '120717',
    '121416', '121921', '122822', '123521', '123824', '124624', '127327', '128026',
    '128935', '129129', '129331', '129634', '129937', '130417', '130619', '130821',
    '131419', '131823', '132017', '134021', '134223', '134425', '134728', '134829',
    '135730', '136732', '137229', '138837', '139839', '140319', '141119', '144125',
    '144731', '145127', '146533', '146937', '148133', '148436', '149236', '149842',
    '150019', '150928', '151425', '151829', '153227', '153631', '154229', '154532',
    '155938', '156031', '156435', '156536', '157942', '158338', '158843', '159744',
    '159946', '160729', '160931', '162935', '164636', '165638', '166640', '167238',
    '168240', '168745', '169040', '169747', '169949', '170631', '171330', '171532',
    '172433', '173233', '173637', '173738', '173839', '174437', '174841', '175237',
    '175338', '175742', '176037', '176239', '176441', '177241', '178243', '178647',
    '179245', '180735', '181636', '182436', '183337', '185341', '185947', '186444',
    '187345', '188448', '188549', '188751', '191942', '192035', '192136', '194746',
    '195445', '195950', '196346', '198249', '198653', '200008', '200210', '200311',
    '200917', '201515', '202113', '202719', '203923', '204319', '204420', '204622',
    '206222', '207123', '207426', '208125', '209127', '209228', '209329', '212015',
    '212823', '213421', '214524', '220721', '223929', '227432', '228434', '236130',
    '237334', '248339', '257542', '257845', '263436', '268749', '270332', '275645',
    '283543', '286650', '295146', '297655', '299154', '300618', '304727', '305830',
    '308129', '309636', '311320', '316835', '317332', '318637', '320826', '321323',
    '322224', '330324', '333330', '336841', '341834', '346137', '346945', '348545',
    '353740', '358144', '361234', '378857', '379657', '381038', '381543', '387959',
    '389357', '391748', '393247', '393550', '395251', '395756', '406432', '406836',
    '424939', '429040', '432332', '449753', '453441', '456346', '459453', '467351',
    '481951', '492754', '495255', '506234', '513736', '517239', '520228', '523032',
    '524135', '525541', '529549', '529953', '536647', '548250', '553344', '555348',
    '555651', '557857', '561444', '562345', '571144', '572045', '576255', '579867',
    '580650', '580751', '581450', '585256', '587664', '588565', '597869', '599065',
    '604537', '609143', '611938', '614439', '615744', '616645', '617748', '618952',
    '626648', '627852', '628248', '633847', '645450', '647858', '654350', '656253',
    '656657', '657659', '663755', '664757', '667056', '668361', '671855', '677766',
    '679770', '680250', '686969', '693764', '700634', '707749', '720337', '724446',
    '727553', '731140', '735148', '737960', '744553', '749058', '751550', '753150',
    '767464', '769064', '773257', '792867', '793465', '800941', '803240', '810843',
    '812746', '818859', '820745', '835657', '841349', '843151', '844961', '849264',
    '852455', '856463', '856968', '867468', '870861', '872562', '873968', '878776',
    '880157', '882161', '891667', '894067', '894774', '910443', '917558', '919966',
    '923755', '926862', '927359', '942658', '947668', '952863', '955465', '966975',
    '972566', '990366', '992673', '993675', '996782'
])

# Elements to remove
elements_to_remove = ['150019', '160931', '173233', '346137', '579867'] #no rs-fMRI data vailable for these files

# Remove elements
filtered_array = array_336[~np.isin(array_336, elements_to_remove)]

# Display the result
print(filtered_array)
print(filtered_array.shape)
# ============================================================
# DEVICE
# ============================================================

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# ============================================================
# 1. MULTIHEAD ATTENTION BLOCK
# ============================================================

class MultiHeadSelfAttention1D(nn.Module):
    def __init__(self,embed_dim=64,num_heads=8):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=embed_dim,num_heads=num_heads,batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
    def forward(self, x):
        # x shape:
        # (B, C, T)
        x_perm = x.permute(0, 2, 1)
        attn_out, _ = self.attn(x_perm,x_perm,x_perm)
        out = self.norm(x_perm + attn_out)
        return out.permute(0, 2, 1)
# ============================================================
# 2. RESIDUAL BLOCK
# ============================================================
class ResidualBlock(nn.Module):
    def __init__(self,in_channels,out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels,out_channels,kernel_size=3,padding=1),
            nn.GroupNorm(8, out_channels),
            nn.ReLU(),
            nn.Conv1d(out_channels,out_channels,kernel_size=3,padding=1),
            nn.GroupNorm(8, out_channels),)
        self.shortcut = (nn.Conv1d(in_channels,out_channels,kernel_size=1)
            if in_channels != out_channels
            else nn.Identity())
    def forward(self, x):
        return F.relu(
            self.net(x) + self.shortcut(x)
        )
# ============================================================
# 3. UNET1D WITH:
#    - LINEAR PROJECTION (1200 -> 500)
#    - CHANNEL PROJECTION (1 -> 64)
#    - 8-HEAD SELF ATTENTION
# ============================================================
class UNet1D(nn.Module):
    def __init__(self,
                 bottleneck_dim=50,
                 base=64):

        super().__init__()
        # ====================================================
        # LINEAR PROJECTION
        # 1200 -> 500
        # ====================================================
        self.input_projection = nn.Linear(1200,500)
        # ====================================================
        # CHANNEL PROJECTION
        # 1 -> 64
        # ====================================================
        self.channel_projection = nn.Conv1d(1,64,kernel_size=1)
        # ====================================================
        # MULTIHEAD ATTENTION
        # ====================================================
        self.attention = MultiHeadSelfAttention1D(embed_dim=64,num_heads=8)
        # ====================================================
        # ENCODER
        # ====================================================
        self.d1 = ResidualBlock(64,base)
        self.d2 = ResidualBlock(base,base * 2)
        self.d3 = ResidualBlock(base * 2,base * 4)
        # ====================================================
        # BOTTLENECK
        # ====================================================
        self.bottleneck = nn.Sequential(
            nn.Conv1d(base * 4,bottleneck_dim,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.Conv1d(bottleneck_dim,bottleneck_dim,kernel_size=3,padding=1)
        )
        # ====================================================
        # DECODER
        # ====================================================
        self.u3 = ResidualBlock(bottleneck_dim,base * 4)
        self.u2 = ResidualBlock(base * 4,base * 2)
        self.u1 = ResidualBlock(base * 2,base)
        self.final = nn.Conv1d(base,1,kernel_size=3,padding=1)
    def forward(self, x):
        # ====================================================
        # INPUT SHAPE:
        # (B,1,1200)
        # ====================================================
        # ====================================================
        # LINEAR PROJECTION
        # ====================================================
        x = x.squeeze(1)
        x = self.input_projection(x)
        x = x.unsqueeze(1)
        # ===================================================
        # CHANNEL PROJECTION
        # ====================================================
        x = self.channel_projection(x)
        # ====================================================
        # ATTENTION
        # ====================================================
        x = self.attention(x)
        # ====================================================
        # ENCODER
        # ====================================================
        d1 = self.d1(x)
        d2 = self.d2(d1)
        d3 = self.d3(d2)
        # ====================================================
        # BOTTLENECK
        # ====================================================
        latent = self.bottleneck(d3)
        # ====================================================
        # DECODER
        # ====================================================
        u3 = self.u3(latent)
        u2 = self.u2(u3 + d3)
        u1 = self.u1(u2 + d2)
        out = self.final(u1)
        return out, latent
# ============================================================
# 4. DIFFUSION FEATURE EXTRACTOR
# ============================================================
class DiffusionFeatureExtractor:
    def __init__(self,T=200,lr=1e-4,bottleneck_dim=50):
        self.T = T
        self.model = UNet1D(
            bottleneck_dim=bottleneck_dim
        ).to(device)
        self.opt = torch.optim.Adam(
            self.model.parameters(),
            lr=lr
        )
        self.betas = torch.linspace(
            1e-4,
            0.02,
            T
        ).to(device)
        self.alphas = 1 - self.betas
        self.alpha_hat = torch.cumprod(
            self.alphas,
            axis=0
        )
    def q_sample(self, x0, t, noise):
        sqrt_alpha = self.alpha_hat[t].sqrt().view(-1,1,1)
        sqrt_oma = (1 - self.alpha_hat[t]).sqrt().view(-1,1,1)
        return sqrt_alpha * x0 + sqrt_oma * noise
    def train_model(self, X, epochs=5):
        X = torch.tensor(X,dtype=torch.float32).unsqueeze(1).to(device)
        loader = torch.utils.data.DataLoader(X,batch_size=64,shuffle=True)
        self.model.train()
        for ep in range(epochs):
            total_loss = 0
            for xb in loader:
                B = xb.size(0)
                t = torch.randint(0,self.T,(B,),device=device)
                noise = torch.randn_like(xb)
                noisy = self.q_sample(
                    xb,
                    t,
                    noise
                )
                pred_noise, _ = self.model(noisy)
                # ====================================================
                # MATCH SHAPES
                # projected signal length = 500
                # ====================================================
                noise = F.interpolate(noise,size=pred_noise.shape[-1],mode='linear')
                loss = F.mse_loss(pred_noise,noise)
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
                total_loss += loss.item()
            print(
                f"Epoch {ep+1}/{epochs} "
                f"Loss: {total_loss/len(loader):.6f}"
            )
    def encode(self, X):
        X = torch.tensor(X,dtype=torch.float32).unsqueeze(1).to(device)
        feats = []
        self.model.eval()
        with torch.no_grad():
            for i in range(0, X.shape[0], 256):
                xb = X[i:i+256]
                _, latent = self.model(xb)
                latent = latent.mean(dim=2)
                latent = latent.cpu().numpy()
                feats.append(latent)
        return np.vstack(feats)
# ============================================================
# 5. DATA LOADING
# ============================================================
base_path_fmri = r'F:\fMRI_DATA\FMRI'
base_path_actmap = (
    r'F:\task_contrasts\RELATIONAL'
    r'\RELATIONAL_COPE_1_mapped_data'
)
items = filtered_array
def load_data(base, item, classnum):
    p = os.path.join(
        base,
        item,
        f"class_{classnum}.0.pkl"
    )
    if os.path.exists(p):
        return pickle.load(open(p, "rb"))
    return None
# ============================================================
# 6. PROCESS ONE PARCEL
# ============================================================
def process_class(class_num):
    print("\n================================")
    print("Processing Parcel:", class_num)
    print("================================")
    X_subjects = []
    Y_subjects = []
    for sid in items:

        X = load_data(
            base_path_fmri,
            sid,
            class_num
        )
        Y = load_data(
            base_path_actmap,
            sid,
            class_num - 1
        )

        if X is not None and Y is not None:

            X_subjects.append(X)
            Y_subjects.append(Y)

    if len(X_subjects) == 0:
        return []

    X_subjects = np.stack(X_subjects)

    Y_subjects = np.stack(Y_subjects)

    print("Loaded Shape:", X_subjects.shape)

    n_subjects = X_subjects.shape[0]
    n_grayordinates = Y_subjects.shape[1]
    n_timepoints = X_subjects.shape[2]
    kf = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )
    fold_corrs = []
    # ========================================================
    # K-FOLD
    # ========================================================
    for fold, (train_idx, test_idx) in enumerate(kf.split(X_subjects)):
        print(f"\nFold {fold+1}")
        X_train_raw = X_subjects[train_idx]
        X_test_raw = X_subjects[test_idx]
        Y_train = Y_subjects[train_idx]
        Y_test = Y_subjects[test_idx]
        extractor = DiffusionFeatureExtractor(
            bottleneck_dim=50
        )
        X_train_flat = X_train_raw.reshape(
            -1,
            n_timepoints
        )
        extractor.train_model(
            X_train_flat,
            epochs=5
        )
        # ====================================================
        # ENCODE TRAIN
        # ====================================================
        Z_train_flat = extractor.encode(
            X_train_flat
        )
        Z_train = Z_train_flat.reshape(
            X_train_raw.shape[0],
            X_train_raw.shape[1],
            -1
        )
        # ====================================================
        # ENCODE TEST
        # ====================================================
        X_test_flat = X_test_raw.reshape(
            -1,
            n_timepoints
        )
        Z_test_flat = extractor.encode(
            X_test_flat
        )
        Z_test = Z_test_flat.reshape(
            X_test_raw.shape[0],
            X_test_raw.shape[1],
            -1
        )
        # ====================================================
        # REGRESSION
        # ====================================================
        correlations = []
        for g in range(n_grayordinates):
            X_T = Z_train[:, g, :]
            X_TE = Z_test[:, g, :]
            Y_T = Y_train[:, g]
            Y_TE = Y_test[:, g]
            reg = SVR(kernel='rbf',C=1.0,epsilon=0.1)
            reg.fit(X_T, Y_T)
            pred = reg.predict(X_TE)
            if (
                np.std(pred) > 1e-8
                and np.std(Y_TE) > 1e-8
            ):
                corr = np.corrcoef(
                    pred,
                    Y_TE
                )[0,1]
            else:
                corr = 0
            correlations.append(corr)
        mean_corr = np.mean(correlations)
        print(
            f"Fold {fold+1} "
            f"Mean Correlation: {mean_corr:.4f}"
        )
        fold_corrs.append(mean_corr)
    return fold_corrs
# ============================================================
# 7. MAIN LOOP
# ============================================================
all_results = []
for class_num in range(1, 361):
    fold_results = process_class(class_num)
    all_results.append(fold_results)
# ============================================================
# 8. FINAL RESULTS
# ============================================================
all_results = np.array(all_results)
print("\n================================")
print("FINAL RESULTS")
print("================================")
print("Results Shape:", all_results.shape)
print(
    "Overall Mean Correlation:",
    np.mean(all_results)
)