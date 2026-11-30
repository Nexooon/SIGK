import argparse
import csv
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from neural.dataset import PhongDataset
from neural.features import get_feature_dim
from neural.models import ConditionalDiscriminator, ConditionalGenerator


def select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def masked_l1_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    fg_weight: float = 2.5,
    ring_weight: float = 2.0,
    bg_weight: float = 1.0,
    grad_weight: float = 1.5,
):
    """Ważona strata: osobno środek kuli (FG), pierścień wokół krawędzi (RING), tło (BG) i ostrość krawędzi."""
    fg_mask = (target > -0.98).any(dim=1, keepdim=True).float()
    # Dylatacja maski o ~7 px tworzy pierścień bezpośrednio wokół konturu kuli
    dilated = F.max_pool2d(fg_mask, kernel_size=15, stride=1, padding=7)
    ring_mask = (dilated - fg_mask).clamp(0.0, 1.0)
    bg_mask = (1.0 - dilated).clamp(0.0, 1.0)

    fg_m = fg_mask.expand_as(target)
    ring_m = ring_mask.expand_as(target)
    bg_m = bg_mask.expand_as(target)

    diff = (pred - target).abs()
    fg_loss = (diff * fg_m).sum() / fg_m.sum().clamp_min(1.0)
    ring_loss = (diff * ring_m).sum() / ring_m.sum().clamp_min(1.0)
    bg_loss = (diff * bg_m).sum() / bg_m.sum().clamp_min(1.0)

    # Strata gradientowa wyostrzająca kontur kuli i granicę cienia
    dx_pred = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dx_targ = target[:, :, :, 1:] - target[:, :, :, :-1]
    dy_pred = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dy_targ = target[:, :, 1:, :] - target[:, :, :-1, :]
    grad_loss = (dx_pred - dx_targ).abs().mean() + (dy_pred - dy_targ).abs().mean()

    total = fg_weight * fg_loss + ring_weight * ring_loss + bg_weight * bg_loss + grad_weight * grad_loss
    return total, fg_loss, (ring_loss + bg_loss) * 0.5


def save_comparison_grid(real_batch: torch.Tensor, fake_batch: torch.Tensor, save_path: str, max_items: int = 8):
    """Zapisuje porównanie: górny rząd referencja (Phong), dolny rząd cGAN."""
    n = min(max_items, real_batch.size(0))
    real_np = ((real_batch[:n].detach().cpu().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    fake_np = ((fake_batch[:n].detach().cpu().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)

    top_row = np.concatenate([img.transpose(1, 2, 0) for img in real_np], axis=1)
    bot_row = np.concatenate([img.transpose(1, 2, 0) for img in fake_np], axis=1)
    sep = np.full((2, top_row.shape[1], 3), 128, dtype=np.uint8)
    grid = np.concatenate([top_row, sep, bot_row], axis=0)
    Image.fromarray(grid).save(save_path)


def train(args):
    device = select_device()
    print(f"Urządzenie treningowe: {device} | tryb cech: {args.feature_mode}")

    os.makedirs(args.save_dir, exist_ok=True)

    train_ds = PhongDataset(args.dataset_dir, split="train", feature_mode=args.feature_mode)
    val_ds = PhongDataset(args.dataset_dir, split="val", feature_mode=args.feature_mode)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    cond_dim = get_feature_dim(args.feature_mode)
    G = ConditionalGenerator(cond_dim=cond_dim, z_dim=args.z_dim).to(device)
    D = ConditionalDiscriminator(cond_dim=cond_dim).to(device)

    opt_G = torch.optim.Adam(G.parameters(), lr=args.lr_g, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(D.parameters(), lr=args.lr_d, betas=(0.5, 0.999))

    sched_G = torch.optim.lr_scheduler.CosineAnnealingLR(opt_G, T_max=args.epochs, eta_min=1e-5)
    sched_D = torch.optim.lr_scheduler.CosineAnnealingLR(opt_D, T_max=args.epochs, eta_min=1e-5)

    lpips_fn = None
    if args.lambda_lpips > 0:
        try:
            import lpips
            lpips_fn = lpips.LPIPS(net="alex").to(device)
            lpips_fn.eval()
            for p in lpips_fn.parameters():
                p.requires_grad = False
            print("Włączono stratę percepcyjną LPIPS.")
        except ImportError:
            print("Uwaga: brak pakietu 'lpips' — trening bez straty LPIPS.")

    fixed_cond, fixed_real, _ = next(iter(val_loader))
    fixed_cond = fixed_cond.to(device)
    fixed_real = fixed_real.to(device)

    history_path = os.path.join(args.save_dir, "history.csv")
    with open(history_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch", "d_loss", "g_adv", "g_fg_l1", "g_bg_l1", "g_lpips", "val_fg_l1", "val_bg_l1"])

    best_val_score = float("inf")

    for epoch in range(1, args.epochs + 1):
        G.train()
        D.train()

        use_adv = epoch > args.warmup_epochs
        sum_d, sum_g_adv, sum_fg, sum_bg, sum_lpips = 0.0, 0.0, 0.0, 0.0, 0.0
        steps = 0

        for cond, real_imgs, _ in train_loader:
            cond = cond.to(device)
            real_imgs = real_imgs.to(device)
            bsz = cond.size(0)

            z = torch.randn(bsz, args.z_dim, device=device)
            fake_imgs = G(cond, z)

            # --- Krok Dyskryminatora ---
            d_loss_val = 0.0
            if use_adv:
                opt_D.zero_grad()
                real_scores = D(real_imgs, cond)
                fake_scores = D(fake_imgs.detach(), cond)
                d_loss = F.relu(1.0 - real_scores).mean() + F.relu(1.0 + fake_scores).mean()
                d_loss.backward()
                opt_D.step()
                d_loss_val = d_loss.item()

            # --- Krok Generatora ---
            opt_G.zero_grad()
            m_l1, fg_l1, bg_l1 = masked_l1_loss(fake_imgs, real_imgs)
            g_loss = args.lambda_l1 * m_l1

            g_adv_val = 0.0
            if use_adv:
                g_adv = -D(fake_imgs, cond).mean()
                g_loss = g_loss + args.lambda_adv * g_adv
                g_adv_val = g_adv.item()

            g_lpips_val = 0.0
            if lpips_fn is not None:
                g_lpips = lpips_fn(fake_imgs, real_imgs).mean()
                g_loss = g_loss + args.lambda_lpips * g_lpips
                g_lpips_val = g_lpips.item()

            g_loss.backward()
            opt_G.step()

            sum_d += d_loss_val
            sum_g_adv += g_adv_val
            sum_fg += fg_l1.item()
            sum_bg += bg_l1.item()
            sum_lpips += g_lpips_val
            steps += 1

        # --- Walidacja ---
        G.eval()
        val_fg_sum, val_bg_sum, val_total_sum = 0.0, 0.0, 0.0
        val_batches = 0
        with torch.no_grad():
            for cond, real_imgs, _ in val_loader:
                cond = cond.to(device)
                real_imgs = real_imgs.to(device)
                preds = G(cond)
                v_total, v_fg, v_bg = masked_l1_loss(preds, real_imgs)
                val_total_sum += v_total.item()
                val_fg_sum += v_fg.item()
                val_bg_sum += v_bg.item()
                val_batches += 1

        avg_d = sum_d / steps
        avg_g_adv = sum_g_adv / steps
        avg_fg = sum_fg / steps
        avg_bg = sum_bg / steps
        avg_lpips = sum_lpips / steps
        val_fg = val_fg_sum / max(val_batches, 1)
        val_bg = val_bg_sum / max(val_batches, 1)
        val_score = val_total_sum / max(val_batches, 1)

        print(
            f"Epoka [{epoch:03d}/{args.epochs}] "
            f"D: {avg_d:.4f} | G_adv: {avg_g_adv:.4f} | "
            f"FG_L1: {avg_fg:.4f} | BG_L1: {avg_bg:.4f} | "
            f"Val_FG: {val_fg:.4f} | Val_BG: {val_bg:.4f}"
        )

        with open(history_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([epoch, avg_d, avg_g_adv, avg_fg, avg_bg, avg_lpips, val_fg, val_bg])

        if val_score < best_val_score:
            best_val_score = val_score
            torch.save(
                {
                    "epoch": epoch,
                    "val_score": val_score,
                    "feature_mode": args.feature_mode,
                    "cond_dim": cond_dim,
                    "z_dim": args.z_dim,
                    "generator_state_dict": G.state_dict(),
                },
                os.path.join(args.save_dir, "best_generator.pt"),
            )

        if epoch == 1 or epoch % args.sample_every == 0 or epoch == args.epochs:
            with torch.no_grad():
                val_preds = G(fixed_cond)
            save_comparison_grid(
                fixed_real,
                val_preds,
                os.path.join(args.save_dir, f"samples_epoch_{epoch:03d}.png"),
            )

        sched_G.step()
        sched_D.step()

    print(f"Trening zakończony. Najlepsze Val_score: {best_val_score:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", type=str, default="../dataset")
    parser.add_argument("--save_dir", type=str, default="../checkpoints/cgan_relative_v2")
    parser.add_argument("--feature_mode", type=str, default="relative", choices=["raw", "relative"])
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--z_dim", type=int, default=16)
    parser.add_argument("--lr_g", type=float, default=2e-4)
    parser.add_argument("--lr_d", type=float, default=2e-4)
    parser.add_argument("--lambda_adv", type=float, default=0.4)
    parser.add_argument("--lambda_l1", type=float, default=20.0)
    parser.add_argument("--lambda_lpips", type=float, default=5.0)
    parser.add_argument("--sample_every", type=int, default=10)
    train(parser.parse_args())
