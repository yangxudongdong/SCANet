"""Train the available SCANet variants on paired images.

The default hyperparameters follow the manuscript; the model implementation and
image pairing still need verification against the authors' original release.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

from sourcejii.SCANet import SCANet
from sourcejii.SCANet2 import SCANet2
from metrics import calculate_psnr, calculate_ssim

EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}


def images(folder):
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError(f'Image directory does not exist: {folder}')
    result = {}
    for path in sorted(folder.rglob('*')):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            key = str(path.relative_to(folder).with_suffix('')).casefold()
            if key in result:
                raise ValueError(f'Duplicate image stem: {path.stem} in {folder}')
            result[key] = path
    if not result:
        raise ValueError(f'No images found in {folder}')
    return result


class PairedImages(Dataset):
    def __init__(self, input_dir, target_dir, size, training):
        inputs, targets = images(input_dir), images(target_dir)
        missing = inputs.keys() - targets.keys()
        extra = targets.keys() - inputs.keys()
        if missing or extra:
            raise ValueError(f'Pair mismatch: {len(missing)} inputs without target, '
                             f'{len(extra)} targets without input. Examples: '
                             f'{sorted(missing)[:5]} / {sorted(extra)[:5]}')
        self.pairs = [(inputs[k], targets[k]) for k in sorted(inputs)]
        self.size, self.training = size, training

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        inp, target = self.pairs[index]
        with Image.open(inp) as f:
            x = f.convert('RGB')
        with Image.open(target) as f:
            y = f.convert('RGB')
        if x.size != y.size:
            raise ValueError(f'Dimension mismatch: {inp} {x.size}; {target} {y.size}')
        if self.training:
            x = TF.resize(x, [self.size, self.size], antialias=True)
            y = TF.resize(y, [self.size, self.size], antialias=True)
        return TF.to_tensor(x), TF.to_tensor(y)


class HybridLoss(torch.nn.Module):
    def __init__(self):
        super().__init__()
        k = torch.tensor([.05, .25, .4, .25, .05])
        self.register_buffer('kernel', torch.outer(k, k)[None, None].repeat(3, 1, 1, 1))

    def laplacian(self, x):
        def blur(t):
            return F.conv2d(F.pad(t, (2, 2, 2, 2), mode='replicate'), self.kernel, groups=3)
        filtered = blur(x)
        up = torch.zeros_like(filtered)
        up[:, :, ::2, ::2] = filtered[:, :, ::2, ::2] * 4
        return x - blur(up)

    def forward(self, x, y):
        charbonnier = lambda d: torch.sqrt(d.square() + 1e-6).mean()
        return charbonnier(x-y) + .03 * charbonnier(self.laplacian(x)-self.laplacian(y)) + .02 * F.l1_loss(x, y)


def validate(model, loader, device):
    model.eval()
    psnrs, ssims = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            h, w = x.shape[-2:]
            ph, pw = (-h) % 8, (-w) % 8
            x = F.pad(x, (0, pw, 0, ph), mode='replicate')
            prediction = model(x)[..., :h, :w].clamp(0, 1).cpu()[0].permute(1, 2, 0).numpy() * 255
            target = y[0].permute(1, 2, 0).numpy() * 255
            if min(h, w) < 11:
                raise ValueError('Validation images must be at least 11x11 for SSIM')
            psnrs.append(calculate_psnr(prediction, target))
            ssims.append(calculate_ssim(prediction, target))
    return float(np.mean(psnrs)), float(np.mean(ssims))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-input', required=True)
    p.add_argument('--train-target', required=True)
    p.add_argument('--val-input')
    p.add_argument('--val-target')
    p.add_argument('--output', default='runs/scanet')
    p.add_argument('--model', choices=['scanet', 'scanet2'], default='scanet')
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--size', type=int, default=128)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--min-lr', type=float, default=1e-7)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--log-every', type=int, default=50, help='Print progress every N batches')
    p.add_argument('--resume')
    args = p.parse_args()
    if bool(args.val_input) != bool(args.val_target):
        p.error('Specify both --val-input and --val-target')
    if args.size < 8 or args.size % 8 or args.epochs < 1 or args.batch_size < 1 or args.workers < 0 or args.log_every < 1:
        p.error('size must be a multiple of 8; epochs, batch size and log-every must be positive')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for training')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    train = PairedImages(args.train_input, args.train_target, args.size, True)
    val = PairedImages(args.val_input, args.val_target, args.size, False) if args.val_input else None
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(val, batch_size=1, num_workers=args.workers) if val else None
    device = torch.device('cuda:0')
    model = (SCANet() if args.model == 'scanet' else SCANet2()).to(device)
    criterion = HybridLoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(.9, .999), eps=1e-8)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_lr)
    start, best = 0, float('-inf')
    if args.resume:
        with open(args.resume, 'rb') as f:
            ckpt = torch.load(f, map_location='cpu')
        saved_model = {'rtlformer': 'scanet', 'rtl2': 'scanet2'}.get(ckpt['model_name'], ckpt['model_name'])
        if saved_model != args.model or ckpt['total_epochs'] != args.epochs:
            raise ValueError('Resume requires the same --model and --epochs as the saved run')
        model.load_state_dict(ckpt['model']); optimizer.load_state_dict(ckpt['optimizer']); scheduler.load_state_dict(ckpt['scheduler'])
        start, best = ckpt['epoch'], ckpt['best_psnr']
        random.setstate(ckpt['python_rng']); np.random.set_state(ckpt['numpy_rng']); torch.set_rng_state(ckpt['torch_rng']); torch.cuda.set_rng_state_all(ckpt['cuda_rng'])
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    print(f'Training pairs: {len(train)}; validation pairs: {len(val) if val else 0}; device: {torch.cuda.get_device_name(0)}', flush=True)
    for epoch in range(start, args.epochs):
        model.train(); total = 0.0; seen = 0; started = time.monotonic()
        for batch, (x, y) in enumerate(loader, 1):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite loss; stopping before saving checkpoint')
            loss.backward(); optimizer.step(); total += loss.item() * x.size(0); seen += x.size(0)
            if batch == 1 or batch % args.log_every == 0 or batch == len(loader):
                elapsed = time.monotonic() - started
                remaining = elapsed / batch * (len(loader) - batch)
                print(f'Epoch {epoch+1}/{args.epochs} | batch {batch}/{len(loader)} '
                      f'({100*batch/len(loader):.1f}%) | loss {total/seen:.6f} '
                      f'| elapsed {elapsed/60:.1f} min | ETA {remaining/60:.1f} min', flush=True)
        scheduler.step()
        record = {'epoch': epoch+1, 'loss': total/len(train), 'lr': optimizer.param_groups[0]['lr']}
        improved = False
        if val_loader:
            psnr, ssim = validate(model, val_loader, device)
            record.update(psnr=psnr, ssim=ssim)
            improved = psnr > best
            best = max(best, psnr)
        print(json.dumps(record), flush=True)
        with (output / 'history.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(record) + '\n')
        ckpt = {'epoch': epoch+1, 'model_name': args.model, 'total_epochs': args.epochs, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'best_psnr': best, 'args': vars(args), 'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(), 'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all()}
        with (output / 'latest.pth').open('wb') as f:
            torch.save(ckpt, f)
        if improved:
            with (output / 'best.pth').open('wb') as f:
                torch.save(ckpt, f)


if __name__ == '__main__':
    main()
