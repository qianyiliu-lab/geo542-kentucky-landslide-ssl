"""Copy three frozen protocol inputs into an isolated optional SSL output tree."""
import argparse
import hashlib
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.kentucky_spatial_v2_data import load_spatial_v2_config

FILES = [
    'stage0_protocol/normalization_stats_10m_14numerical_aspect_cyclic.json',
    'stage0_protocol/frozen_transductive_indices/ssl_transductive_unlabeled_index_50000.csv',
    'stage0_protocol/frozen_transductive_indices/fixed_spatial_monitor_index_50000.csv',
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path,
                        default=ROOT/'Conditioning factor preparation/config/geo542_spatial_v2.yaml')
    parser.add_argument('--source', type=Path, default=ROOT/'data/source_outputs')
    args = parser.parse_args()
    cfg = load_spatial_v2_config(args.config)
    source, target = args.source.resolve(), cfg.paths.outputs.resolve()
    if target == source or source in target.parents or target in source.parents:
        raise ValueError('Optional SSL output must be separate from archived inputs.')
    for relative in FILES:
        original, destination = source/relative, target/relative
        if destination.exists() and sha(destination) != sha(original):
            raise ValueError(f'Refusing to replace different frozen input: {relative}')
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copy2(original, destination)
        if sha(destination) != sha(original):
            raise ValueError(f'Copied checksum mismatch: {relative}')
        print(relative)


if __name__ == '__main__':
    main()
