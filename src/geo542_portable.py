"""Path adapters for archived inference; never used to train or relabel results."""
from pathlib import Path
import re

from src.geo542_single_view import (
    DEFAULT_CONFIG, PROJECT, assert_selection_lock, digest, load_config, read_json,
)


def load_reference_inference_config(reference_run, portable_config=DEFAULT_CONFIG):
    """Verify captured provenance and bind only filesystem paths for inference.

    config_sha256 remains the digest of the exact archived original config.
    The three substituted runtime paths are recorded separately. This function
    must not be used to create new training jobs under the historical identity.
    """
    root = Path(reference_run).resolve()
    original_path = root / 'provenance/geo542_single_view_random_20261025.json'
    contract_path = root / 'provenance/original_map_inference_contract.json'
    original = read_json(original_path)
    portable = read_json(portable_config)
    storage_keys = {'source_outputs', 'source_encoders', 'output_root'}
    scientific_original = {k: v for k, v in original.items() if k not in storage_keys}
    scientific_portable = {k: v for k, v in portable.items() if k not in storage_keys}
    if scientific_original != scientific_portable:
        raise ValueError('Reference inference requires the unchanged original scientific configuration.')
    cfg = load_config(original_path)
    resolved = load_config(portable_config)
    cfg.update(output_root=str(root), source_outputs=resolved['source_outputs'],
               source_encoders=resolved['source_encoders'])
    lock = assert_selection_lock(cfg)
    contract = read_json(contract_path)
    if contract['selection_lock'] != lock:
        raise ValueError('Original map contract and selection lock disagree.')
    records = contract['checkpoints']
    if len(records) != 35:
        raise ValueError('Expected 30 CNN and 5 logistic reference models.')
    seen = set()
    counts = {'scratch': 0, 'vicreg': 0, 'logistic': 0}
    for record in records:
        family, job = record['family'], record['job_id']
        if family not in counts or not re.fullmatch(r'[A-Za-z0-9_.+-]+', job):
            raise ValueError('Invalid reference model identity.')
        if (family, job) in seen:
            raise ValueError('Duplicate reference model identity.')
        seen.add((family, job))
        counts[family] += 1
        if family == 'logistic':
            if not re.fullmatch(r'fold_[0-4]', job):
                raise ValueError('Unexpected logistic fold.')
            path = root / 'logistic' / (job + '.joblib')
        else:
            path = root / 'cnn/jobs' / job / 'best.pt'
        if digest(path) != record['sha256']:
            raise ValueError(f'Reference checkpoint checksum mismatch: {family}/{job}')
    if counts != {'scratch': 15, 'vicreg': 15, 'logistic': 5}:
        raise ValueError('Reference model group sizes differ from the original map contract.')
    norm = root / 'inputs/normalization_stats_10m_14numerical_aspect_cyclic.json'
    if digest(norm) != contract['normalization_sha256']:
        raise ValueError('Reference normalization checksum mismatch.')
    cfg['_reference_provenance'] = {
        'mode': 'archived_original_models_inference_only',
        'original_config_sha256': digest(original_path),
        'original_map_contract_sha256': digest(contract_path),
        'verified_checkpoint_count': 35,
        'runtime_paths': {key: cfg[key] for key in sorted(storage_keys)},
        'historical_training_identity_preserved': True,
    }
    return cfg
