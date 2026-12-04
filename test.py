"""Evaluate SCANet on paired images, or NIQE on unpaired images."""
import argparse
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from thop import profile
from torchvision.transforms.functional import to_tensor
from metrics import calculate_psnr, calculate_ssim
from train import SCANet, PairedImages, images

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--target', type=Path)
    parser.add_argument('--unpaired', action='store_true', help='Report NIQE instead of PSNR/SSIM')
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('results/scanet'), help='Directory for restored PNG images')
    parser.add_argument('--limit', type=int, default=0, help='Number of images; 0 evaluates all')
    args = parser.parse_args()
    if args.limit < 0:
        parser.error('--limit must be nonnegative')
    if not args.unpaired and args.target is None:
        parser.error('--target is required for paired evaluation')
    output_root = args.output.resolve()
    for source in (args.input, args.target):
        if source is not None and (output_root == source.resolve() or output_root.is_relative_to(source.resolve())):
            parser.error('--output must be outside the input and target directories')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    model = SCANet().cuda().eval()
    with args.weights.open('rb') as f:
        state = torch.load(f, map_location='cpu')
    model.load_state_dict(state.get('model', state))
    params = sum(p.numel() for p in model.parameters()) / 1e6
    sample = torch.zeros((1, 3, 256, 256), device='cuda')
    with torch.no_grad():
        for _ in range(3): model(sample)
        torch.cuda.synchronize(); start = time.perf_counter()
        for _ in range(10): model(sample)
        torch.cuda.synchronize(); seconds = (time.perf_counter() - start) / 10
        macs, _ = profile(model, inputs=(sample,), verbose=False)
    # THOP counts supported module MACs. One multiply and one add = two FLOPs.
    flops = 2 * macs / 1e9
    if args.unpaired:
        from basicsr.metrics import calculate_niqe
        paths = list(images(args.input).values())
        pairs = [(p, None) for p in paths]
    else:
        pairs = PairedImages(args.input, args.target, 128, False).pairs
    if args.limit:
        pairs = pairs[:args.limit]
    if not pairs:
        raise ValueError('No matching evaluation images')
    output_paths = [output_root / p.relative_to(args.input).with_suffix('.png') for p, _ in pairs]
    if len(set(output_paths)) != len(output_paths):
        raise ValueError('Input filenames would produce duplicate output paths')
    existing = next((p for p in output_paths if p.exists()), None)
    if existing:
        raise FileExistsError(f'Output already exists: {existing}; choose a different --output directory')
    scores = []
    with torch.no_grad():
        for (input_path, target_path), output_path in zip(pairs, output_paths):
            with Image.open(input_path) as f: inp = f.convert('RGB')
            x = to_tensor(inp).unsqueeze(0).cuda()
            h, w = x.shape[-2:]
            x = F.pad(x, (0, (-w) % 8, 0, (-h) % 8), mode='replicate')
            result = model(x)[0, :, :h, :w].clamp(0, 1).cpu().permute(1, 2, 0).numpy() * 255
            if target_path is None:
                if min(h, w) < 192: raise ValueError('NIQE requires images of at least 192x192')
                scores.append(calculate_niqe(result[..., ::-1], crop_border=0))
            else:
                with Image.open(target_path) as f: target = np.array(f.convert('RGB'), dtype=np.float32)
                if result.shape != target.shape: raise ValueError(f'Image dimensions differ: {input_path}, {target_path}')
                scores.append((calculate_psnr(result, target), calculate_ssim(result, target)))
            output_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.rint(result).astype(np.uint8)).save(output_path)
    if args.unpaired:
        print(f"{'NIQE':>10} {'SSEQ':>10} {'Inference time (s)':>20} {'FLOPs (G)*':>12} {'Params (M)':>12}")
        print(f"{np.mean(scores):>10.4f} {'N/A':>10} {seconds:>20.4f} {flops:>12.3f} {params:>12.3f}")
    else:
        psnr, ssim = np.mean(scores, axis=0)
        print(f"{'PSNR (dB)':>10} {'SSIM':>10} {'Inference time (s)':>20} {'FLOPs (G)*':>12} {'Params (M)':>12}")
        print(f"{psnr:>10.4f} {ssim:>10.4f} {seconds:>20.4f} {flops:>12.3f} {params:>12.3f}")
    print(f'Saved {len(output_paths)} images to {output_root}')


if __name__ == '__main__':
    main()
