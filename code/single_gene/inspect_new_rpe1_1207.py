"""Download pinned public RPE1 source and inspect metadata, never RNA values.

No download unless --download. HDF5 X/raw/layers are inspected only for structure.
Run against a server root: --project-root /cluster3/labData/rchen/ePerturb.
This does not assign splits or automatically accept any cell as a singlet.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import urllib.request

RECORD = '15215414'
FILES = {
    'rpe1_e150_maxol_crispri_scanpy_from_cellranger_aggr_singlets_and_multiplets_5umi_cellranger_guide_calls.h5ad':
        (2691186598, 'bca7e1472a2575bc2780a44a41a62f81'),
    'rpe1_e150_maxol_crispri_full_design_matrix_guide_identity.csv':
        (24672232, 'c043fdddee4da32eeb0b38a1682fbed3'),
    'rpe1_e150_maxol_exp_norm_crispri_aggr_total_guide_umis.h5':
        (1183488, '4624442fdbf9c82bf94a6e164f002645'),
}


def digest(path):
    h = hashlib.md5()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def structural(node, depth=0):
    import h5py
    if isinstance(node, h5py.Dataset):
        return {'kind': 'Dataset', 'shape': list(node.shape), 'dtype': str(node.dtype)}
    result = {'kind': 'Group', 'keys': list(node.keys())}
    if depth < 2:
        result['children'] = {k: structural(node[k], depth + 1) for k in node}
    return result


def inspect_h5(path):
    import h5py
    result = {}
    with h5py.File(path, 'r') as f:
        result['root_keys'] = list(f.keys())
        # No dataset read is performed here, including X/data/indices/indptr.
        for key in ['X', 'raw', 'layers', 'obs', 'var']:
            if key in f:
                result[key] = structural(f[key])
        for key in ['obs', 'var']:
            if key in f:
                # Only index and categorical annotation values are read.
                group = f[key]
                fields = {}
                for name in group:
                    n = group[name]
                    if isinstance(n, h5py.Group) and 'categories' in n:
                        values = n['categories'].asstr()[:].tolist() if n['categories'].dtype.kind in 'OSU' else n['categories'][:].tolist()
                        fields[name] = {'category_count': len(values), 'categories_preview': values[:100]}
                result[key + '_categories'] = fields
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', required=True)
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    root = Path(args.project_root).resolve(strict=True)
    destination = root / 'data' / 'raw' / 'gene1207_new' / 'southard_rpe1_E150'
    destination.mkdir(parents=True, exist_ok=True)
    destination = destination.resolve()
    if root not in destination.parents:
        raise RuntimeError('Destination escapes project root')
    report = {'record': RECORD, 'license': 'cc-by-4.0', 'rna_values_read': False,
              'metadata_only': True, 'cells_accepted': False, 'files': {}}
    for name, (size, expected_md5) in FILES.items():
        target = destination / name
        if target.is_symlink():
            raise RuntimeError('Refuse source symlink')
        if not target.exists() and args.download:
            url = 'https://zenodo.org/api/records/' + RECORD + '/files/' + name + '/content'
            partial = destination / (name + '.part')
            if partial.is_symlink():
                raise RuntimeError('Refuse partial symlink')
            with urllib.request.urlopen(url, timeout=120) as response, partial.open('wb') as out:
                for block in iter(lambda: response.read(8 * 1024 * 1024), b''):
                    out.write(block)
            if partial.stat().st_size != size or digest(partial) != expected_md5:
                raise RuntimeError('Pinned source checksum/size failed: ' + name)
            os.replace(partial, target)
        if not target.exists():
            report['files'][name] = {'status': 'not_downloaded', 'expected_bytes': size, 'expected_md5': expected_md5}
            continue
        if target.stat().st_size != size or digest(target) != expected_md5:
            raise RuntimeError('Existing source checksum/size failed: ' + name)
        entry = {'status': 'verified', 'bytes': size, 'md5': expected_md5}
        if target.suffix in ['.h5ad', '.h5']:
            entry['structure'] = inspect_h5(target)
        elif target.suffix == '.csv':
            import csv
            with target.open(newline='', encoding='utf-8-sig') as f:
                reader = csv.reader(f)
                entry['columns'] = next(reader)
                entry['first_three_metadata_rows'] = [row for _, row in zip(range(3), reader)]
        report['files'][name] = entry
    report['acceptance_requirements'] = [
        'Validate author singlet/doublet annotations and guide-to-canonical-target mapping before accepting cells.',
        'Exclude droplets labelled multiplet/doublet and any cells with multiple distinct non-control targets.',
        'One target annotation alone does not prove one cell per droplet; ambiguous singlet status remains excluded or pending.',
        'Do not read X/raw/layers RNA until new source role isolation and parent-approved frozen protocol are established.',
        'Historical expression and GRN resource source audit remains incomplete; no hit in limited text search is not proof of independence.'
    ]
    output = destination / 'metadata_audit_1207.json'
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'report': str(output), 'rna_values_read': False, 'cells_accepted': False}))


if __name__ == '__main__':
    main()
