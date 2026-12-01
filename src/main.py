"""Inspect NIfTI inputs and run the HW1 threshold, lung or skeleton pipelines."""
import argparse
import hashlib
import json
import logging
from pathlib import Path

import nibabel as nib
import numpy as np

from bone_segmentation import segment_skeleton, segmentation_by_th
from lung_segmentation import NO_CLEANUP, LungCleanup, segment_lungs
from nifti_tools import load_volume


def inspect_file(path):
    """Return JSON-compatible shape, geometry, values, and file integrity data.

    Input: one NIfTI path. Output: dict; no file mutation. Method: scaled 3D
    read plus streaming SHA-256. Raises on corrupt/nonfinite/non-3D volumes.
    """
    image, values = load_volume(path)
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return {
        'path': str(path), 'bytes': path.stat().st_size, 'sha256': digest,
        'shape': list(image.shape), 'voxel_spacing': list(map(float, image.header.get_zooms())),
        'spatial_unit': image.header.get_xyzt_units()[0],
        'orientation': list(nib.aff2axcodes(image.affine)),
        'affine': image.affine.tolist(), 'stored_dtype': str(image.get_data_dtype()),
        'scaled_range': [float(values.min()), float(values.max())],
        'scaled_percentiles': np.percentile(values, [1, 50, 99]).tolist(),
    }


def setup_logging(verbose, log_file):
    """Console shows INFO only when verbose (WARNING otherwise); a log file always gets INFO."""
    console = logging.StreamHandler()
    console.setLevel(logging.INFO if verbose else logging.WARNING)
    handlers = [console]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding='utf-8'))
    logging.basicConfig(level=logging.INFO, handlers=handlers,
                        format='%(asctime)s %(levelname)s %(name)s: %(message)s')


def main():
    """Parse inspect/threshold commands, write results, and fail visibly on errors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-v', '--verbose', action='store_true', help='Show INFO logs on the console')
    parser.add_argument('--log-file', type=Path, help='Also append INFO logs to this file')
    commands = parser.add_subparsers(dest='command', required=True)
    inspect = commands.add_parser('inspect', help='Inventory NIfTI geometry and scaled values')
    inspect.add_argument('path', type=Path)
    inspect.add_argument('--output', type=Path, required=True)
    threshold = commands.add_parser('threshold', help='Run the starter threshold implementation')
    threshold.add_argument('path', type=Path)
    threshold.add_argument('--i-min', type=int, required=True)
    threshold.add_argument('--i-max', type=int, default=1300)
    threshold.add_argument('--output-dir', type=Path, required=True)
    lungs = commands.add_parser('lungs', help='Run segment_lungs')
    lungs.add_argument('path', type=Path)
    lungs.add_argument('--output-dir', type=Path, required=True)
    lungs.add_argument('--raw', action='store_true', help='Save the plain lobe union, no cleanup')
    skeleton = commands.add_parser('skeleton', help='Run segment_skeleton (threshold sweep + post-processing)')
    skeleton.add_argument('path', type=Path)
    skeleton.add_argument('--output-dir', type=Path, required=True)
    skeleton.add_argument('--which-minimum', type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    setup_logging(args.verbose, args.log_file)
    if args.command == 'inspect':
        if args.output.exists():
            raise FileExistsError(f"Output already exists: {args.output}")
        files = ([args.path] if args.path.is_file() else
                 sorted(p for p in args.path.rglob('*') if p.name.endswith(('.nii', '.nii.gz'))))
        if not files:
            raise FileNotFoundError(f"No NIfTI files found under {args.path}")
        records = []
        for path in files:
            records.append(inspect_file(path))
            print(f"Inspected {path.name}", flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(records, indent=2), encoding='utf-8')
        print(f"Saved {len(records)} records to {args.output}")
    elif args.command == 'lungs':
        cleanup = NO_CLEANUP if args.raw else LungCleanup()
        if segment_lungs(args.path, output_dir=args.output_dir, cleanup=cleanup) != 1:
            raise SystemExit(1)
        print(f"Saved lung mask to {args.output_dir}")
    elif args.command == 'skeleton':
        i_min = segment_skeleton(args.path, output_dir=args.output_dir, which_minimum=args.which_minimum)
        if i_min == -1:
            raise SystemExit(1)
        print(f"Saved skeleton mask (i_min {i_min}) to {args.output_dir}")
    else:
        if segmentation_by_th(args.path, args.i_min, args.i_max, output_dir=args.output_dir) != 1:
            raise SystemExit(1)
        print(f"Saved threshold mask to {args.output_dir}")


if __name__ == '__main__':
    main()
