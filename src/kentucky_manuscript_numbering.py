"""Resolve approved publication names without renumbering scientific caches."""
import json
from pathlib import Path


def publication_manifest(output):
    path = Path(output) / 'publication_numbering.json'
    if not path.exists():
        return None
    manifest = json.loads(path.read_text(encoding='utf-8'))
    numbers = [int(row['figure_number']) for row in manifest['catalog']]
    if numbers != list(range(1, len(numbers)+1)):
        raise ValueError('Publication figure numbers must be unique and consecutive')
    return manifest


def publication_stem(stem):
    """Map only an exact legacy stem in the versioned manuscript directory."""
    stem = Path(stem)
    if stem.parent.name != 'manuscript_main':
        return stem
    figures_root = next((p for p in stem.parents if p.name == 'figures'), None)
    if figures_root is None:
        return stem
    output = figures_root.parent / 'outputs' / stem.parent.relative_to(figures_root)
    manifest = publication_manifest(output)
    if manifest is None:
        return stem
    if stem.name in manifest.get('retired_stems', {}):
        replacements = ', '.join(manifest['retired_stems'][stem.name])
        raise ValueError(f'This publication figure was split into {replacements}. '
                         'Use the approved model-comparison export; do not overwrite it with the legacy difference-only figure.')
    return stem.with_name(manifest['legacy_stems_to_current'].get(stem.name, stem.name))
