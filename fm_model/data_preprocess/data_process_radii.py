"""Build HDF5 datasets with spec-z for training and photo-z for testing.

The reverse of data_process.py:
  * train / validation: DESI spec-z (``Z_desi``) galaxies in COSMOS113, after
    dropping STAR/QSO targets and stamps at the image edge, split randomly
    (VAL_FRACTION held out for validation).
  * test: LoVoCCS photo-z (``Z_lovoccs``) over the four SuperBIT cluster fields,
    every row kept (repeat observations of one object share a group_id).

Abell1689 also has DESI spec-z but lacks the ``VIGNET_*_im``/``_wt`` stamps, so
it is left out to keep the 9-channel image schema. Output goes to
<data-dir>/radii_model/ by default. The file layout, normalization (fit on the
training split only) and attributes match data_process.py, so the training
code reads these files the same way.
"""

import argparse
import os

import h5py
import numpy as np

import data_process as dp

SPEC_FIELD = 'COSMOS113'
SPEC_Z, SPEC_ZERR = 'Z_desi', 'ZERR_desi'

PHOT_FIELDS = ['Abell2384a', 'Abell2384b', 'Abell3571', 'Abell3827']
PHOT_Z, PHOT_ZERR = 'Z_lovoccs', 'ZERR_lovoccs'

VAL_FRACTION = 0.15
SEED = dp.SEED


def write_rows(dest, cat, local, field, a):
    """Copy the selected catalog rows and their stamps into dest[a:a+len]."""
    b = a + len(local)
    dest['features'][a:b] = cat['features'][local]
    for name in dp.Z_DATASETS:
        dest[name][a:b] = cat[name][local]
    dest['ra'][a:b] = cat['ra'][local]
    dest['dec'][a:b] = cat['dec'][local]
    dest['field'][a:b] = [field] * len(local)
    dp.write_images(dest, field, cat['rows'][local], a)
    return b


def build_spec_train_validation(save_dir):
    """Write train.hdf5 and validation.hdf5 from COSMOS113 spec-z galaxies."""
    extra = ['SPECTYPE', 'at_edge', 'ZWARN']
    cat = dp.read_catalog(SPEC_FIELD, SPEC_Z, SPEC_ZERR, extra_cols=extra)
    n_all = len(cat['rows'])

    spectype = np.char.strip(cat['SPECTYPE'].astype(str))
    at_edge = cat['at_edge'].astype(bool)
    keep = ~np.isin(spectype, list(dp.DROP_SPECTYPE)) & ~at_edge

    print(f'  {SPEC_FIELD}: {n_all} rows with {SPEC_Z}')
    for label in sorted(dp.DROP_SPECTYPE):
        print(f'    dropping {int((spectype == label).sum())} {label}')
    print(f'    dropping {int(at_edge.sum())} at_edge')
    print(f'    keeping {int(keep.sum())}')

    good = np.flatnonzero(keep)
    ### One pointing, no repeat observations: every row is its own group
    group_id = np.arange(len(good), dtype=np.int32)
    n_val = int(round(VAL_FRACTION * len(good)))
    is_train, is_val = dp.split_by_group(group_id, n_val, SEED)
    print(f'  random split: {is_train.sum()} train / {is_val.sum()} validation')

    paths = {}
    for split, sel in (('train', is_train), ('validation', is_val)):
        local = good[sel]
        path = os.path.join(save_dir, split + '.hdf5')
        paths[split] = path

        dest = dp.create_file(path, len(local))
        write_rows(dest, cat, local, SPEC_FIELD, 0)
        dest['group_id'][:] = group_id[sel]
        dest.create_dataset(
            'spectype', data=spectype[local].tolist(), dtype=h5py.string_dtype()
        )
        dest.create_dataset('at_edge', data=at_edge[local])
        dest.create_dataset('zwarn', data=cat['ZWARN'][local].astype(np.int64))

        dest.attrs['split'] = split
        dest.attrs['redshift_column'] = SPEC_Z
        dest.attrs['source_fields'] = [SPEC_FIELD]
        dest.attrs['dropped_spectype'] = sorted(dp.DROP_SPECTYPE)
        dest.attrs['val_fraction'] = VAL_FRACTION
        dest.close()
        print(f'  wrote {path} ({len(local)} rows)')

    return paths['train'], paths['validation']


def build_phot_test(save_dir):
    """Write test.hdf5 from the four LoVoCCS photo-z fields."""
    cats = {f: dp.read_catalog(f, PHOT_Z, PHOT_ZERR) for f in PHOT_FIELDS}
    for f in PHOT_FIELDS:
        print(f'  {f}: {len(cats[f]["rows"])} rows with {PHOT_Z}')

    ra = np.concatenate([cats[f]['ra'] for f in PHOT_FIELDS])
    dec = np.concatenate([cats[f]['dec'] for f in PHOT_FIELDS])
    group_id = dp.group_repeated_objects(ra, dec)
    n = len(group_id)
    print(f'  {n} rows -> {len(np.unique(group_id))} unique objects '
          f'({n - len(np.unique(group_id))} repeat observations, all kept)')

    path = os.path.join(save_dir, 'test.hdf5')
    dest = dp.create_file(path, n)
    cursor = 0
    for f in PHOT_FIELDS:
        local = np.arange(len(cats[f]['rows']))
        cursor = write_rows(dest, cats[f], local, f, cursor)
    dest['group_id'][:] = group_id

    dest.attrs['split'] = 'test'
    dest.attrs['redshift_column'] = PHOT_Z
    dest.attrs['source_fields'] = PHOT_FIELDS
    dest.close()
    print(f'  wrote {path} ({n} rows)')
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--data-dir', default=dp.DATA_DIR,
                        help='folder holding the *_colors_mags.fits catalogs')
    parser.add_argument('--save-dir', default=None,
                        help='output folder (default: <data-dir>/radii_model)')
    args = parser.parse_args()

    ### data_process's helpers read the catalogs from dp.DATA_DIR
    dp.DATA_DIR = args.data_dir
    save_dir = args.save_dir or os.path.join(args.data_dir, 'radii_model/')
    print(f'Data dir: {dp.DATA_DIR}')
    print(f'Save dir: {save_dir}\n')
    os.makedirs(save_dir, exist_ok=True)

    print('Building train/validation from DESI spec-z...')
    train_path, val_path = build_spec_train_validation(save_dir)

    print('\nBuilding test from LoVoCCS photo-z...')
    test_path = build_phot_test(save_dir)

    ### Normalization is fit on the training split alone, then applied everywhere
    print('\nFitting normalization on the training split...')
    img_median, img_scale = dp.channel_stats(train_path, n_sample=1000, seed=SEED)
    with h5py.File(train_path, 'r') as f:
        train_feats = dp.transform_features(f['features'][:])
    feat_mean = train_feats.mean(axis=0)
    feat_std = train_feats.std(axis=0)
    feat_std[feat_std <= 0] = 1.0

    for name, med, sc in zip(dp.IMAGE_CHANNELS, img_median, img_scale):
        print(f'  {name:<16} median={med:>10.4g}  scale={sc:>10.4g}')

    for path in (train_path, val_path, test_path):
        dp.apply_normalization(path, img_median, img_scale, feat_mean, feat_std)

    for path in (train_path, val_path, test_path):
        dp.summarize(path)

    print(f'\nSuccessfully saved data to {save_dir}')
