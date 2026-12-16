"""Mask-aware radial profiles of the SuperBIT vignettes, for the radii model.

Reads train/validation/test.hdf5 written by data_process_radii.py and writes
small companion files holding no images, only the profile inputs and labels:
  profiles_{train,validation,test}.hdf5   one row per galaxy
  profiles_{train,validation}_aug.hdf5    N_AUG noise-augmented copies per galaxy
That keeps everything the model needs to a few tens of MB.

Each stamp is split into N_RINGS rings of equal width out to R_MAX pixels,
centred on the stamp centre (pixel 25, 25; the SExtractor centroids sit within
~0.5 px of it). Pixels flagged by the SExtractor mask (neighbours, -1e30) are
left out, so each ring's statistics come only from the pixels that remain.
The mask is identical in every band.

Inputs (108):
  sb_{band}_rNN     mean surface brightness of the ring's unmasked pixels, as an
                    asinh magnitude per pixel ("luptitude", handles negative flux)
  cum_{band}_rNN    asinh magnitude of the flux inside the ring's outer radius,
                    masked pixels filled by their ring's mean (curve of growth)
  frac_rNN          fraction of the ring's pixels that are unmasked
  color_ub_rNN, color_bg_rNN   sb_u - sb_b and sb_b - sb_g
for bands u, b, g and rings 00-11.

Galaxies are dropped (in every split) when they lack what the inputs need: a
ring with no unmasked pixels. Weight maps are used only for augmentation; a
stamp without one is kept, and its augmentation noise uses the band's typical
per-pixel noise. The test split is never augmented.

Every input is z-scored with a mean and standard deviation fit on the
(un-augmented) training split and rounded to SIG_FIGS significant figures; the
rounded values are applied to every split and written to normalization.json,
so new data can be transformed by hand with exactly the same numbers.
z-scores are clipped to +-Z_CLIP.

Noise augmentation: each augmented copy redraws every unmasked pixel from a
Gaussian centred on its measured value with standard deviation equal to the
pixel's noise, sigma = 1/sqrt(weight) (the weight maps are inverse variance),
then recomputes the profiles. Pixels with weight 0 use the band's median
sigma. AUG_SCALE sets the range of a per-copy multiplier on sigma; (1, 1)
means exactly the pixel noise.
"""

import argparse
import json
import os

import h5py
import numpy as np

### Geometry
STAMP = 51
CENTER = (STAMP - 1) / 2
R_MAX = 25.0
N_RINGS = 12

### Photometry: m = ZP - 2.5 log10(flux) for every band (checked against the
### catalog: m_x + 2.5 log10(FLUX_AUTO_x) = 30.0000 exactly)
ZP = 30.0
BANDS = ['u', 'b', 'g']                     # output order, blue to red
COLORS = [('u', 'b'), ('b', 'g')]
BAND_STATS = ['sb', 'cum']

### Normalization
SIG_FIGS = 4
Z_CLIP = 10.0

### Noise augmentation
N_AUG = 16
AUG_SCALE = (1.0, 1.0)      # pixel ~ N(value, sigma): exactly the pixel noise
AUG_SEED = 1234

CHUNK = 512
SPLITS = ['train', 'validation', 'test']


def ring_index():
    """Ring number for every pixel (-1 outside R_MAX); the edge r = R_MAX is kept."""
    yy, xx = np.mgrid[:STAMP, :STAMP]
    r = np.hypot(yy - CENTER, xx - CENTER)
    edges = np.linspace(0.0, R_MAX, N_RINGS + 1)
    idx = np.digitize(r, edges) - 1
    idx[r == R_MAX] = N_RINGS - 1
    idx[r > R_MAX] = -1
    return idx, edges


RIDX, EDGES = ring_index()
### (N_RINGS, STAMP*STAMP) one-hot matrix: ring sums become one matmul
RING_MAT = np.stack([(RIDX == k).ravel() for k in range(N_RINGS)]).astype(np.float64)
N_PIX = RING_MAT.sum(axis=1)                # pixels per ring
N_CUM = np.cumsum(N_PIX)                    # pixels inside each outer edge


def input_names():
    rings = [f'r{k:02d}' for k in range(N_RINGS)]
    names = []
    for stat in BAND_STATS:
        for band in BANDS:
            names += [f'{stat}_{band}_{r}' for r in rings]
    names += [f'frac_{r}' for r in rings]
    for a, b in COLORS:
        names += [f'color_{a}{b}_{r}' for r in rings]
    return names


def round_sig(x, sig=SIG_FIGS):
    """Round each value to `sig` significant figures."""
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x)
    nz = x != 0
    mag = np.floor(np.log10(np.abs(x[nz])))
    out[nz] = np.round(x[nz] / 10 ** mag, sig - 1) * 10 ** mag
    return out


def luptitude(flux, softening):
    """Asinh magnitude (Lupton et al. 1999); equals ZP - 2.5 log10(flux) when flux >> softening."""
    return ZP - 2.5 / np.log(10) * (np.arcsinh(flux / (2 * softening)) + np.log(softening))


def band_channels(channels):
    """Indices of each band's raw image and weight map channel."""
    img = {b: channels.index(f'VIGNET_{b}') for b in BANDS}
    wt = {b: channels.index(f'VIGNET_{b}_wt') for b in BANDS}
    return img, wt


def pixel_sigma(path):
    """Median per-pixel noise (1/sqrt(weight)) per band over a split, rounded.

    Sets the asinh softening, so it must be one fixed number per band.
    """
    with h5py.File(path, 'r') as f:
        _, wt = band_channels(list(f.attrs['image_channels']))
        n = f['images'].shape[0]
        vals = {b: [] for b in BANDS}
        for lo in range(0, n, CHUNK):
            block = f['images'][lo:lo + CHUNK]
            for b in BANDS:
                w = block[..., wt[b]]
                vals[b].append(1 / np.sqrt(w[w > 0]))
    return {b: float(round_sig(np.median(np.concatenate(vals[b])), 3)) for b in BANDS}


def profiles_for_block(block, mask, img, wt, sigma, rng=None, scales=None):
    """Raw profile inputs for a block of stamps, shape (n, n_inputs).

    With rng and scales (one per stamp), first adds Gaussian noise of standard
    deviation scale / sqrt(weight) to every unmasked pixel.
    """
    n = block.shape[0]
    valid = mask.reshape(n, -1).astype(np.float64)
    n_valid = valid @ RING_MAT.T                             # (n, N_RINGS)

    out = {}
    for b in BANDS:
        x = block[..., img[b]].reshape(n, -1).astype(np.float64)
        if rng is not None:
            w = block[..., wt[b]].reshape(n, -1).astype(np.float64)
            ### Pixels without a weight get the band's typical noise
            pix_sigma = np.where(w > 0, 1.0 / np.sqrt(np.where(w > 0, w, 1.0)), sigma[b])
            x = x + rng.standard_normal(x.shape) * pix_sigma * scales[:, None]

        with np.errstate(invalid='ignore', divide='ignore'):
            mean = ((x * valid) @ RING_MAT.T) / n_valid      # NaN for empty rings
        cum_flux = np.cumsum(mean * N_PIX, axis=1)           # masked px filled by ring mean

        ### Softening = noise of the quantity for a typical pixel, so the asinh
        ### turns over where the signal sinks into the noise
        out[('sb', b)] = luptitude(mean, sigma[b] / np.sqrt(N_PIX))
        out[('cum', b)] = luptitude(cum_flux, sigma[b] * np.sqrt(N_CUM))

    cols = [out[(stat, b)] for stat in BAND_STATS for b in BANDS]
    cols.append(n_valid / N_PIX)
    cols += [out[('sb', a)] - out[('sb', c)] for a, c in COLORS]
    return np.concatenate(cols, axis=1).astype(np.float32)


def usable_rows(path):
    """Rows with no empty ring, plus counts of dropped rows and missing weight maps."""
    with h5py.File(path, 'r') as f:
        _, wt = band_channels(list(f.attrs['image_channels']))
        mask_channels = list(f.attrs['image_mask_channels'])
        n = f['images'].shape[0]
        covered, full_rings = [], []
        for lo in range(0, n, CHUNK):
            block = f['images'][lo:lo + CHUNK]
            mask = f['image_mask'][lo:lo + CHUNK][..., mask_channels.index('VIGNET_b')]
            covered.append(np.stack([(block[..., wt[b]] > 0).any(axis=(1, 2)) for b in BANDS], 1))
            n_valid = mask.reshape(len(mask), -1).astype(np.float64) @ RING_MAT.T
            full_rings.append((n_valid > 0).all(axis=1))
    covered = np.concatenate(covered)
    full_rings = np.concatenate(full_rings)
    ### The inputs need only pixels and the mask, so a missing weight map is
    ### reported but not dropped (augmentation falls back to the band's typical noise)
    keep = full_rings
    counts = {f'no {b} weight map (kept)': int((~covered[:, i]).sum()) for i, b in enumerate(BANDS)}
    counts['empty ring (dropped)'] = int((~full_rings).sum())
    return np.flatnonzero(keep), counts


def compute_split(path, rows, sigma, n_copies=0, rng=None):
    """Profiles for the given rows; with n_copies, that many noisy copies of each row."""
    with h5py.File(path, 'r') as f:
        channels = list(f.attrs['image_channels'])
        mask_channels = list(f.attrs['image_mask_channels'])
        img, wt = band_channels(channels)
        out, scales_out = [], []
        for lo in range(0, len(rows), CHUNK):
            idx = rows[lo:lo + CHUNK]
            block = f['images'][idx]
            mask = f['image_mask'][idx][..., mask_channels.index('VIGNET_b')]
            if n_copies == 0:
                out.append(profiles_for_block(block, mask, img, wt, sigma))
                continue
            ### copy-major within the chunk: rows repeat as [r0..rk, r0..rk, ...]
            for _ in range(n_copies):
                scales = rng.uniform(*AUG_SCALE, size=len(idx))
                out.append(profiles_for_block(block, mask, img, wt, sigma, rng, scales))
                scales_out.append(scales)
    profiles = np.concatenate(out)
    if n_copies == 0:
        return profiles, None, None
    ### Rebuild which source row and scale each augmented row came from
    src, scl = [], []
    k = 0
    for lo in range(0, len(rows), CHUNK):
        idx = np.arange(lo, min(lo + CHUNK, len(rows)))
        for _ in range(n_copies):
            src.append(idx)
            scl.append(scales_out[k])
            k += 1
    return profiles, np.concatenate(src), np.concatenate(scl)


def zscore(x, mean, std):
    z = (x - mean) / std
    z = np.where(np.isfinite(z), z, 0.0)
    return np.clip(z, -Z_CLIP, Z_CLIP).astype(np.float32)


LABELS = ['z', 'z_err', 'z_lovoccs', 'z_lovoccs_err', 'z_desi', 'z_desi_err',
          'ra', 'dec', 'field', 'group_id', 'spectype', 'at_edge', 'zwarn']


def write_file(src, dest, rows, raw, prof_mean, prof_std, sigma, aug_source=None, aug_scale=None):
    """Write one profile file. rows index the source split; aug_source indexes rows."""
    with h5py.File(src, 'r') as s, h5py.File(dest, 'w') as d:
        label_rows = rows if aug_source is None else rows[aug_source]
        d.create_dataset('profiles', data=raw)
        d.create_dataset('profiles_norm', data=zscore(raw, prof_mean, prof_std))
        d.create_dataset('source_row', data=label_rows.astype(np.int64))
        for k in LABELS:
            if k in s:
                d.create_dataset(k, data=s[k][:][label_rows])
        if aug_source is not None:
            d.create_dataset('clean_index', data=aug_source.astype(np.int64))
            d.create_dataset('noise_scale', data=aug_scale.astype(np.float32))
            d.attrs['n_aug'] = N_AUG
            d.attrs['aug_scale_range'] = AUG_SCALE
            d.attrs['augmentation'] = ('unmasked pixel ~ N(value, noise_scale / sqrt(weight)); '
                                       'weight-0 pixels use the band median sigma; '
                                       'clean_index = row in the un-augmented file')

        d.attrs['profile_names'] = input_names()
        d.attrs['profile_mean'] = prof_mean
        d.attrs['profile_std'] = prof_std
        d.attrs['ring_edges_px'] = EDGES
        d.attrs['bands'] = BANDS
        d.attrs['zero_point'] = ZP
        d.attrs['pixel_sigma'] = [sigma[b] for b in BANDS]
        d.attrs['z_clip'] = Z_CLIP
        d.attrs['source_file'] = os.path.basename(src)
        for k in ('split', 'redshift_column', 'source_fields'):
            d.attrs[k] = s.attrs[k]


def summarize(path):
    with h5py.File(path, 'r') as f:
        raw = f['profiles'][:]
        zn = f['profiles_norm'][:]
        print(f'  {os.path.basename(path)}: {raw.shape[0]} rows x {raw.shape[1]} inputs, '
              f'z = {f.attrs["redshift_column"]}, missing={int(np.isnan(raw).sum())}, '
              f'mean |mean|={np.abs(zn.mean(0)).mean():.3f}, median std={np.median(zn.std(0)):.3f}, '
              f'clipped={int((np.abs(zn) >= Z_CLIP).sum())}, '
              f'{os.path.getsize(path) / 1e6:.1f} MB')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        '--data-dir',
        default='/home/erichabjan/research/galaxy_clusters/data/ml_redshift_data/radii_model/',
        help='folder with train/validation/test.hdf5 from data_process_radii.py',
    )
    parser.add_argument('--save-dir', default=None, help='output folder (default: --data-dir)')
    parser.add_argument('--n-aug', type=int, default=N_AUG, help='noisy copies per train/val galaxy')
    args = parser.parse_args()
    N_AUG = args.n_aug
    save_dir = args.save_dir or args.data_dir
    os.makedirs(save_dir, exist_ok=True)
    src = {s: os.path.join(args.data_dir, s + '.hdf5') for s in SPLITS}

    print(f'Rings: {N_RINGS} of width {R_MAX / N_RINGS:.3f} px out to r = {R_MAX} px, '
          f'pixels per ring {N_PIX.astype(int).tolist()}')
    print(f'Inputs: {len(input_names())}')

    sigma = pixel_sigma(src['train'])
    print(f'Per-pixel noise (train median 1/sqrt(wt)): {sigma}\n')

    rows, raw = {}, {}
    for s in SPLITS:
        rows[s], counts = usable_rows(src[s])
        with h5py.File(src[s], 'r') as f:
            n_all = f['images'].shape[0]
        print(f'{s}: keeping {len(rows[s])}/{n_all}; '
              + ', '.join(f'{k}: {v}' for k, v in counts.items() if v))
        raw[s], _, _ = compute_split(src[s], rows[s], sigma)

    ### Normalization from the clean training split, rounded, then applied everywhere
    prof_mean = round_sig(np.mean(raw['train'], axis=0))
    prof_std = round_sig(np.std(raw['train'], axis=0))
    prof_std[prof_std == 0] = 1.0

    norm = {
        'description': 'z = (x - mean) / std, with means and stds fit on the un-augmented '
                       'train split and rounded; clipped to +-z_clip.',
        'z_clip': Z_CLIP,
        'ring_edges_px': EDGES.tolist(),
        'center_px': [CENTER, CENTER],
        'zero_point': ZP,
        'pixel_sigma': sigma,
        'asinh_softening': 'sb: pixel_sigma / sqrt(pixels in ring); '
                           'cum: pixel_sigma * sqrt(pixels inside outer edge)',
        'profiles': {nm: {'mean': float(m), 'std': float(sd)}
                     for nm, m, sd in zip(input_names(), prof_mean, prof_std)},
    }
    norm_path = os.path.join(save_dir, 'normalization.json')
    with open(norm_path, 'w') as fh:
        json.dump(norm, fh, indent=1)
    print(f'\nWrote {norm_path}')

    print('\nWriting profile files...')
    for s in SPLITS:
        dest = os.path.join(save_dir, f'profiles_{s}.hdf5')
        write_file(src[s], dest, rows[s], raw[s], prof_mean, prof_std, sigma)
        summarize(dest)

    rng = np.random.default_rng(AUG_SEED)
    for s in ('train', 'validation'):
        aug, aug_src, aug_scale = compute_split(src[s], rows[s], sigma, N_AUG, rng)
        dest = os.path.join(save_dir, f'profiles_{s}_aug.hdf5')
        write_file(src[s], dest, rows[s], aug, prof_mean, prof_std, sigma, aug_src, aug_scale)
        summarize(dest)

    print(f'\nSuccessfully saved profiles to {save_dir}')
