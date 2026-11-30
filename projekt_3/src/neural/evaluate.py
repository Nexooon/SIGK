import argparse
import os

import cv2
import flip_evaluator as flip
import lpips
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.spatial.distance import directed_hausdorff
from skimage.metrics import structural_similarity as ssim

from neural.dataset import PhongDataset
from neural.models import ConditionalGenerator


def select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def format_flip_map(error_map: np.ndarray) -> np.ndarray:
    """Konwertuje mapę błędu FLIP (2D lub 3D) na obraz RGB uint8."""
    arr = np.asarray(error_map)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]

    if arr.ndim == 2:
        cmap = plt.get_cmap("magma")
        rgb = (cmap(np.clip(arr, 0.0, 1.0))[:, :, :3] * 255.0).astype(np.uint8)
        return rgb

    if arr.max() <= 1.0:
        return np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return np.clip(arr, 0, 255).astype(np.uint8)


def compute_canny_hausdorff(ref_rgb: np.ndarray, pred_rgb: np.ndarray, low: int, high: int):
    """Wyznacza krawędzie Canny'ego (OpenCV) i symetryczną odległość Hausdorffa."""
    ref_gray = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY)
    pred_gray = cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2GRAY)

    ref_edges = cv2.Canny(ref_gray, low, high)
    pred_edges = cv2.Canny(pred_gray, low, high)

    pts_ref = np.argwhere(ref_edges > 0)
    pts_pred = np.argwhere(pred_edges > 0)

    empty_flag = False
    if len(pts_ref) == 0 and len(pts_pred) == 0:
        dist = 0.0
        empty_flag = True
    elif len(pts_ref) == 0 or len(pts_pred) == 0:
        # Maksymalna przekątna obrazu 128x128 jako kara za całkowity brak krawędzi
        dist = float(np.hypot(ref_rgb.shape[0], ref_rgb.shape[1]))
        empty_flag = True
    else:
        d_ab = directed_hausdorff(pts_ref, pts_pred)[0]
        d_ba = directed_hausdorff(pts_pred, pts_ref)[0]
        dist = float(max(d_ab, d_ba))

    return dist, ref_edges, pred_edges, empty_flag


def save_visual_panel(records: list, save_path: str, title: str):
    n = len(records)
    fig, axes = plt.subplots(n, 5, figsize=(13, 2.5 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = [
        "Referencja (Phong)",
        "Neural Renderer (cGAN)",
        "Mapa błędu FLIP",
        "Krawędzie Canny (Ref)",
        "Krawędzie Canny (Gen)",
    ]
    for col_idx, col_title in enumerate(col_titles):
        axes[0, col_idx].set_title(col_title, fontsize=11, fontweight="bold")

    for row_idx, rec in enumerate(records):
        axes[row_idx, 0].imshow(rec["ref_rgb"])
        axes[row_idx, 1].imshow(rec["pred_rgb"])
        axes[row_idx, 2].imshow(rec["flip_map"])
        axes[row_idx, 3].imshow(rec["ref_edges"], cmap="gray")
        axes[row_idx, 4].imshow(rec["pred_edges"], cmap="gray")

        label = (
            f"{rec['filename']}\n"
            f"FLIP: {rec['flip']:.4f} | LPIPS: {rec['lpips']:.4f}\n"
            f"SSIM: {rec['ssim']:.4f} | Hausd.: {rec['hausdorff']:.2f}"
        )
        axes[row_idx, 0].set_ylabel(label, fontsize=8, rotation=0, labelpad=70, va="center")

        for c in range(5):
            axes[row_idx, c].set_xticks([])
            axes[row_idx, c].set_yticks([])

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0.08, 0.0, 1.0, 0.98])
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_metrics_plots(df: pd.DataFrame, save_path: str):
    """Generuje rozkłady 4 metryk oraz wykresy korelacji."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))

    metrics_cfg = [
        ("flip", "FLIP (mniej = lepiej)", "#d95f02"),
        ("lpips", "LPIPS (mniej = lepiej)", "#7570b3"),
        ("ssim", "SSIM (więcej = lepiej)", "#1b9e77"),
        ("hausdorff", "Odległość Hausdorffa [px] (mniej = lepiej)", "#e7298a"),
    ]

    for ax, (col, label, color) in zip(axes.flat[:4], metrics_cfg):
        vals = df[col].values
        ax.hist(vals, bins=30, color=color, alpha=0.8, edgecolor="black", linewidth=0.5)
        ax.axvline(vals.mean(), color="black", linestyle="--", linewidth=1.5, label=f"Średnia: {vals.mean():.4f}")
        ax.axvline(np.median(vals), color="navy", linestyle=":", linewidth=1.5, label=f"Mediana: {np.median(vals):.4f}")
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_ylabel("Liczba obrazów")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

    # Wykres 5: FLIP vs SSIM
    axes[1, 1].scatter(df["flip"], df["ssim"], alpha=0.45, s=16, color="#2b8cbe")
    axes[1, 1].set_title("FLIP vs SSIM", fontsize=11, fontweight="bold")
    axes[1, 1].set_xlabel("FLIP (błąd percepcyjny)")
    axes[1, 1].set_ylabel("SSIM")
    axes[1, 1].grid(alpha=0.25)

    # Wykres 6: FLIP vs Hausdorff
    axes[1, 2].scatter(df["flip"], df["hausdorff"], alpha=0.45, s=16, color="#e34a33")
    axes[1, 2].set_title("FLIP vs Odległość Hausdorffa", fontsize=11, fontweight="bold")
    axes[1, 2].set_xlabel("FLIP (błąd percepcyjny)")
    axes[1, 2].set_ylabel("Hausdorff [px]")
    axes[1, 2].grid(alpha=0.25)

    fig.suptitle(f"Analiza metryk na zbiorze testowym (N = {len(df)})", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_training_curves(history_csv: str, save_path: str):
    """Rysuje krzywe uczenia z pliku history.csv."""
    if not history_csv or not os.path.exists(history_csv):
        return

    df = pd.read_csv(history_csv)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    axes[0].plot(df["epoch"], df["g_fg_l1"], label="Train FG L1", linewidth=1.5)
    axes[0].plot(df["epoch"], df["val_fg_l1"], label="Val FG L1", linewidth=1.5)
    axes[0].set_title("Błąd L1 na obszarze kuli (FG)", fontweight="bold")
    axes[0].set_xlabel("Epoka")
    axes[0].set_ylabel("L1")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(df["epoch"], df["g_lpips"], color="#7570b3", label="Train LPIPS", linewidth=1.5)
    axes[1].set_title("Strata percepcyjna LPIPS", fontweight="bold")
    axes[1].set_xlabel("Epoka")
    axes[1].set_ylabel("LPIPS")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(df["epoch"], df["d_loss"], color="#d95f02", label="D loss (Hinge)", linewidth=1.5)
    axes[2].set_title("Strata dyskryminatora", fontweight="bold")
    axes[2].set_xlabel("Epoka")
    axes[2].set_ylabel("Loss")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Zapisano wykres krzywych uczenia: {save_path}")


def evaluate(args):
    device = select_device()
    os.makedirs(args.output_dir, exist_ok=True)
    pred_dir = os.path.join(args.output_dir, "predictions")
    os.makedirs(pred_dir, exist_ok=True)

    # 1. Wczytanie checkpointu
    ckpt = torch.load(args.checkpoint_path, map_location=device, weights_only=False)
    feature_mode = ckpt.get("feature_mode", "relative")
    cond_dim = ckpt["cond_dim"]
    z_dim = ckpt.get("z_dim", 16)

    G = ConditionalGenerator(cond_dim=cond_dim, z_dim=z_dim).to(device)
    G.load_state_dict(ckpt["generator_state_dict"])
    G.eval()

    print(
        f"Ewaluacja modelu: {args.checkpoint_path} "
        f"(epoka {ckpt.get('epoch', '?')}, tryb cech: {feature_mode}, urządzenie: {device})"
    )

    # 2. Zbiór testowy (600 obrazów, 20% z 3000)
    test_ds = PhongDataset(args.dataset_dir, split="test", feature_mode=feature_mode)
    print(f"Liczba obrazów w zbiorze testowym: {len(test_ds)}")

    # 3. Model LPIPS
    lpips_fn = lpips.LPIPS(net=args.lpips_net).to(device)
    lpips_fn.eval()

    rows = []
    empty_edge_count = 0

    for idx in range(len(test_ds)):
        cond, ref_tensor, filename = test_ds[idx]
        cond_b = cond.unsqueeze(0).to(device)
        ref_b = ref_tensor.unsqueeze(0).to(device)

        with torch.no_grad():
            pred_b = G(cond_b)
            lpips_val = float(lpips_fn(pred_b, ref_b).item())

        pred_rgb = ((pred_b[0].detach().cpu().numpy().transpose(1, 2, 0) + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        pred_path = os.path.join(pred_dir, filename)
        Image.fromarray(pred_rgb).save(pred_path)

        ref_path = os.path.join(args.dataset_dir, "images", filename)
        ref_rgb = np.asarray(Image.open(ref_path).convert("RGB"), dtype=np.uint8)

        # FLIP
        _, mean_flip, _ = flip.evaluate(ref_path, pred_path, "LDR")
        flip_val = float(mean_flip)

        # SSIM
        ssim_val = float(ssim(ref_rgb, pred_rgb, channel_axis=-1, data_range=255))

        # Odległość Hausdorffa na krawędziach Canny'ego
        hausdorff_val, _, _, is_empty = compute_canny_hausdorff(
            ref_rgb, pred_rgb, args.canny_low, args.canny_high
        )
        if is_empty:
            empty_edge_count += 1

        fg_pixels = int(np.sum(np.any(ref_rgb > 5, axis=-1)))
        rows.append({
            "idx": idx,
            "filename": filename,
            "flip": flip_val,
            "lpips": lpips_val,
            "ssim": ssim_val,
            "hausdorff": hausdorff_val,
            "fg_pixels": fg_pixels,
        })

        if (idx + 1) % 100 == 0 or (idx + 1) == len(test_ds):
            print(f"Przetworzono {idx + 1}/{len(test_ds)} obrazów testowych...")

    df = pd.DataFrame(rows)
    csv_path = os.path.join(args.output_dir, "per_image_metrics.csv")
    df.to_csv(csv_path, index=False)

    # 4. Podsumowanie i tabela
    mean_flip = df["flip"].mean()
    mean_lpips = df["lpips"].mean()
    mean_ssim = df["ssim"].mean()
    mean_haus = df["hausdorff"].mean()

    md_table = (
        "| Metoda | FLIP | LPIPS | SSIM | Hausdorff |\n"
        "| :--- | :---: | :---: | :---: | :---: |\n"
        f"| {args.method_name} | {mean_flip:.4f} | {mean_lpips:.4f} | {mean_ssim:.4f} | {mean_haus:.4f} |\n"
    )

    table_path = os.path.join(args.output_dir, "results_table.md")
    with open(table_path, "w", encoding="utf-8") as f:
        f.write(md_table)

    print("\n=== WYNIKI NA ZBIORZE TESTOWYM (N = {}) ===".format(len(df)))
    print(md_table)
    print(
        f"Odchylenia standardowe -> FLIP: ±{df['flip'].std():.4f} | "
        f"LPIPS: ±{df['lpips'].std():.4f} | SSIM: ±{df['ssim'].std():.4f} | "
        f"Hausdorff: ±{df['hausdorff'].std():.4f}"
    )
    print(
        f"Mediany               -> FLIP: {df['flip'].median():.4f} | "
        f"LPIPS: {df['lpips'].median():.4f} | SSIM: {df['ssim'].median():.4f} | "
        f"Hausdorff: {df['hausdorff'].median():.4f}"
    )
    if empty_edge_count > 0:
        print(f"Uwaga: dla {empty_edge_count} obrazów detektor Canny'ego zwrócił pustą mapę krawędzi.")

    # 5. Plansze porównawcze: typowe przykłady i najtrudniejsze przypadki wg FLIP
    df_sorted = df.sort_values("flip").reset_index(drop=True)
    typical_positions = np.linspace(0, len(df_sorted) - 1, 6, dtype=int).tolist()
    worst_positions = list(range(len(df_sorted) - 6, len(df_sorted)))

    def build_panel_records(pos_list):
        recs = []
        for pos in pos_list:
            row = df_sorted.iloc[pos]
            fname = row["filename"]
            ref_path = os.path.join(args.dataset_dir, "images", fname)
            pred_path = os.path.join(pred_dir, fname)

            ref_rgb = np.asarray(Image.open(ref_path).convert("RGB"), dtype=np.uint8)
            pred_rgb = np.asarray(Image.open(pred_path).convert("RGB"), dtype=np.uint8)
            flip_map_raw, _, _ = flip.evaluate(ref_path, pred_path, "LDR")
            _, ref_edges, pred_edges, _ = compute_canny_hausdorff(
                ref_rgb, pred_rgb, args.canny_low, args.canny_high
            )
            recs.append({
                "filename": fname,
                "ref_rgb": ref_rgb,
                "pred_rgb": pred_rgb,
                "flip_map": format_flip_map(flip_map_raw),
                "ref_edges": ref_edges,
                "pred_edges": pred_edges,
                "flip": row["flip"],
                "lpips": row["lpips"],
                "ssim": row["ssim"],
                "hausdorff": row["hausdorff"],
            })
        return recs

    save_visual_panel(
        build_panel_records(typical_positions),
        os.path.join(args.output_dir, "visual_comparison_spectrum.png"),
        "Przekrój wyników na zbiorze testowym (od najlepszego do najsłabszego wg FLIP)",
    )
    save_visual_panel(
        build_panel_records(worst_positions),
        os.path.join(args.output_dir, "visual_comparison_worst.png"),
        "6 najtrudniejszych przypadków na zbiorze testowym (wg FLIP)",
    )
    save_metrics_plots(df, os.path.join(args.output_dir, "metrics_analysis.png"))
    save_training_curves(args.history_csv, os.path.join(args.output_dir, "training_curves.png"))

    print(f"\nWszystkie pliki ewaluacji zapisano w: {args.output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", type=str, default="../dataset_v2")
    parser.add_argument("--checkpoint_path", type=str, default="../checkpoints/cgan_relative_v3/best_generator.pt")
    parser.add_argument("--history_csv", type=str, default="../checkpoints/cgan_relative_v3/history.csv")
    parser.add_argument("--output_dir", type=str, default="../eval_results")
    parser.add_argument("--method_name", type=str, default="neural_renderer")
    parser.add_argument("--lpips_net", type=str, default="alex", choices=["alex", "vgg"])
    parser.add_argument("--canny_low", type=int, default=30)
    parser.add_argument("--canny_high", type=int, default=100)
    evaluate(parser.parse_args())
