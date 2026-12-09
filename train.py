import argparse
import os
import shutil

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from efficientdet.dataset import CocoDataset, collater, get_transforms
from efficientdet.model import EFFICIENTDET_CONFIGS, EfficientDet, save_checkpoint
from efficientdet.loss import FocalLoss
from efficientdet.utils import get_device


def get_args():
    parser = argparse.ArgumentParser(
        "EfficientDet: Scalable and Efficient Object Detection implementation in PyTorch")
    parser.add_argument("--compound_coef", type=int, default=0, help="EfficientDet-D<n>, 0-7")
    parser.add_argument("--image_size", type=int, default=None,
                        help="input size; defaults to the standard size for --compound_coef")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--alpha", type=float, default=0.25)
    parser.add_argument("--gamma", type=float, default=1.5)
    parser.add_argument("--num_epochs", type=int, default=500)
    parser.add_argument("--val_interval", type=int, default=1, help="validate every N epochs")
    parser.add_argument("--es_min_delta", type=float, default=0.0)
    parser.add_argument("--es_patience", type=int, default=0,
                        help="stop after this many epochs without improvement; 0 disables early stopping")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--data_path", type=str, default="data/COCO")
    parser.add_argument("--train_set", type=str, default="train2017")
    parser.add_argument("--val_set", type=str, default="val2017")
    parser.add_argument("--log_path", type=str, default="tensorboard/efficientdet_coco")
    parser.add_argument("--saved_path", type=str, default="trained_models")
    parser.add_argument("--device", type=str, default=None, help="cuda, mps or cpu (default: auto)")
    parser.add_argument("--resume", type=str, default=None, help="path to a *_last.pth checkpoint")
    parser.add_argument("--no_pretrained_backbone", action="store_true",
                        help="don't load ImageNet weights for the EfficientNet backbone")
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args()


def make_summary_writer(log_path, fresh):
    """TensorBoard writer, or None when the tensorboard package isn't installed."""
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        print("TensorBoard not installed; skipping TensorBoard logging.")
        return None
    if fresh and os.path.isdir(log_path):
        shutil.rmtree(log_path)
    os.makedirs(log_path, exist_ok=True)
    return SummaryWriter(log_path)


@torch.no_grad()
def validation_loss(model, loader, criterion, device):
    model.eval()
    cls_losses, reg_losses = [], []
    for batch in loader:
        images = batch["img"].to(device)
        annotations = batch["annot"].to(device)
        classification, regression, anchors = model(images)
        cls_loss, reg_loss = criterion(classification, regression, anchors, annotations)
        cls_losses.append(cls_loss.item())
        reg_losses.append(reg_loss.item())
    cls_loss, reg_loss = float(np.mean(cls_losses)), float(np.mean(reg_losses))
    return cls_loss, reg_loss, cls_loss + reg_loss


def train(opt):
    torch.manual_seed(opt.seed)
    np.random.seed(opt.seed)

    device = get_device(opt.device)
    image_size = opt.image_size or EFFICIENTDET_CONFIGS[opt.compound_coef][4]
    print(f"Device: {device}, EfficientDet-D{opt.compound_coef}, image size {image_size}")

    train_set = CocoDataset(opt.data_path, opt.train_set, transform=get_transforms(image_size, train=True))
    val_set = CocoDataset(opt.data_path, opt.val_set, transform=get_transforms(image_size, train=False))

    loader_kwargs = dict(batch_size=opt.batch_size, collate_fn=collater, num_workers=opt.num_workers,
                         pin_memory=device.type == "cuda", persistent_workers=opt.num_workers > 0)
    train_loader = DataLoader(train_set, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_set, shuffle=False, **loader_kwargs)

    model = EfficientDet(num_classes=train_set.num_classes(), compound_coef=opt.compound_coef,
                         pretrained_backbone=not opt.no_pretrained_backbone).to(device)
    criterion = FocalLoss(alpha=opt.alpha, gamma=opt.gamma).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=opt.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.1, patience=3)

    start_epoch, best_loss, best_epoch = 0, float("inf"), 0
    if opt.resume:
        checkpoint = torch.load(opt.resume, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = checkpoint["epoch"] + 1
        best_loss, best_epoch = checkpoint["best_loss"], checkpoint["best_epoch"]
        print(f"Resumed from {opt.resume} at epoch {start_epoch + 1}")

    os.makedirs(opt.saved_path, exist_ok=True)
    best_path = os.path.join(opt.saved_path, f"efficientdet_d{opt.compound_coef}_coco.pth")
    last_path = os.path.join(opt.saved_path, f"efficientdet_d{opt.compound_coef}_coco_last.pth")
    writer = make_summary_writer(opt.log_path, fresh=not opt.resume)
    class_names = [train_set.labels[i] for i in range(train_set.num_classes())]
    num_iters = len(train_loader)

    for epoch in range(start_epoch, opt.num_epochs):
        model.train()
        epoch_loss, epoch_cls_loss, epoch_reg_loss = [], [], []

        progress_bar = tqdm(train_loader)
        for it, batch in enumerate(progress_bar):
            images = batch["img"].to(device, non_blocking=True)
            annotations = batch["annot"].to(device, non_blocking=True)

            classification, regression, anchors = model(images)
            cls_loss, reg_loss = criterion(classification, regression, anchors, annotations)
            loss = cls_loss + reg_loss

            if not torch.isfinite(loss):
                print(f"Skipping batch {it + 1}: non-finite loss")
                continue

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            optimizer.step()

            epoch_loss.append(loss.item())
            epoch_cls_loss.append(cls_loss.item())
            epoch_reg_loss.append(reg_loss.item())
            progress_bar.set_description(
                f"Epoch: {epoch + 1}/{opt.num_epochs}. Iteration: {it + 1}/{num_iters}. "
                f"Cls loss: {cls_loss.item():.5f}. Reg loss: {reg_loss.item():.5f}. "
                f"Batch loss: {loss.item():.5f}. Avg loss: {np.mean(epoch_loss):.5f}")
            if writer:
                step = epoch * num_iters + it
                writer.add_scalar("Train/Total_loss", loss.item(), step)
                writer.add_scalar("Train/Classification_loss", cls_loss.item(), step)
                writer.add_scalar("Train/Regression_loss", reg_loss.item(), step)

        if epoch_loss:
            train_loss = float(np.mean(epoch_loss))
            print(f"Training - Classification Loss: {np.mean(epoch_cls_loss):.5f}, "
                  f"Regression Loss: {np.mean(epoch_reg_loss):.5f}, Total Loss: {train_loss:.5f}")
            scheduler.step(train_loss)
            if writer:
                writer.add_scalar("Train/Learning_rate", optimizer.param_groups[0]["lr"], epoch)

        stop = False
        if (epoch + 1) % opt.val_interval == 0 or epoch + 1 == opt.num_epochs:
            val_cls_loss, val_reg_loss, val_loss = validation_loss(model, val_loader, criterion, device)
            print(f"Validation - Classification Loss: {val_cls_loss:.5f}, "
                  f"Regression Loss: {val_reg_loss:.5f}, Total Loss: {val_loss:.5f}")
            if writer:
                writer.add_scalar("Val/Total_loss", val_loss, epoch)
                writer.add_scalar("Val/Classification_loss", val_cls_loss, epoch)
                writer.add_scalar("Val/Regression_loss", val_reg_loss, epoch)

            if val_loss + opt.es_min_delta < best_loss:
                best_loss, best_epoch = val_loss, epoch
                save_checkpoint(model, best_path, image_size=image_size, class_names=class_names,
                                epoch=epoch, val_loss=val_loss)
                print(f"Best model saved to {best_path}")
            elif opt.es_patience > 0 and epoch - best_epoch > opt.es_patience:
                print(f"Early stopping. Best loss: {best_loss:.5f} at epoch {best_epoch + 1}")
                stop = True

        save_checkpoint(model, last_path, image_size=image_size, class_names=class_names, epoch=epoch,
                        optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                        best_loss=best_loss, best_epoch=best_epoch)
        if stop:
            break

    if writer:
        writer.close()
    print(f"Training completed. Best validation loss: {best_loss:.5f} at epoch {best_epoch + 1}")


if __name__ == "__main__":
    train(get_args())
