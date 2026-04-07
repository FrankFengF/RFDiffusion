import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import os

# ====== 1. 路径 ======
path = "/n/holylabs/LABS/junweil_lab/Lab/Users/frankf/RFantibody/scripts/examples/example_outputs/20260401_234311/ab_des_pair_2106111.pt"

# ====== 2. 读取数据 ======
print("Loading embedding...")
data = torch.load(path, map_location="cpu")

print("Type:", type(data))
print("Original shape:", data.shape)

# ====== 3. 去掉 batch 维度 ======
emb = data.squeeze(0)  # (L, L, D)
print("After squeeze:", emb.shape)

L, _, D = emb.shape
print(f"Sequence length: {L}, Embedding dim: {D}")

# ====== 4. Pair → Contact Map ======
print("\nGenerating contact map...")
contact_map = emb.mean(dim=-1)  # (L, L)

# ====== 5. 可视化 Contact Map ======
plt.figure(figsize=(6, 5))
plt.imshow(contact_map)
plt.colorbar()
plt.title("Pairwise Contact Map")
plt.xlabel("Residue Index")
plt.ylabel("Residue Index")
plt.tight_layout()
plt.savefig("contact_map.png", dpi=300)
print("Saved: contact_map.png")

# ====== 6. Residue-level embedding ======
print("\nComputing residue-level embedding...")
residue_emb = emb.mean(dim=1)  # (L, D)

# ====== 7. Global embedding ======
print("Computing global embedding...")
global_emb = emb.mean(dim=(0, 1))  # (D,)

# ====== 8. PCA 可视化（residue-level） ======
print("\nRunning PCA...")
pca = PCA(n_components=2)
residue_np = residue_emb.numpy()

reduced = pca.fit_transform(residue_np)

plt.figure(figsize=(6, 5))
plt.scatter(reduced[:, 0], reduced[:, 1], s=10)
plt.title("Residue Embedding PCA")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.tight_layout()
plt.savefig("residue_pca.png", dpi=300)
print("Saved: residue_pca.png")

# ====== 9. 保存数据 ======
print("\nSaving outputs...")

os.makedirs("outputs", exist_ok=True)

np.save("outputs/contact_map.npy", contact_map.numpy())
np.save("outputs/residue_embedding.npy", residue_emb.numpy())
np.save("outputs/global_embedding.npy", global_emb.numpy())

print("Saved:")
print(" - outputs/contact_map.npy")
print(" - outputs/residue_embedding.npy")
print(" - outputs/global_embedding.npy")

# ====== 10. 打印 summary ======
print("\n===== SUMMARY =====")
print("Contact map shape:", contact_map.shape)
print("Residue embedding shape:", residue_emb.shape)
print("Global embedding shape:", global_emb.shape)

print("\nDone 🚀")