"""Sample a trained redshift flow model on the train, validation and test splits.

Rebuilds the model from the config written by train_redshift_flow.py, loads a
checkpoint, reloads the same inputs the run was trained on (profiles, images
and/or catalog features, through the same loader), and solves the flow ODE for
every galaxy to draw a posterior over its redshift. Only the clean rows of
each split are sampled unless --include-aug is given.

For each split three files are written to OUT_ROOT/{run}/:
    {run}_{split}_samples.npy       (n, n_samples) float32, redshift draws
    {run}_{split}_z_true.npy        (n,)           float32, the label
    {run}_{split}_predictions.npz   everything above plus summary statistics,
                                    the label uncertainty, and provenance
                                    (source_row = row in {split}.hdf5)
plus {run}_infer_metrics.pkl with the metrics of every split.

Point estimates are posterior medians, as in training. In the radii model the
labels are DESI spec-z for train/validation and LoVoCCS photo-z for test; every
row of each split is kept in the metrics.

    python3 model_infer.py --run-name profiles_baseline
    python3 model_infer.py --run-name profiles_baseline --checkpoint best_nmad --splits test
"""

import argparse
import glob
import os
import pickle
import re
import sys

import numpy as np
import jax
from flax import serialization

### The model and training code live in ../training
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(os.path.dirname(HERE), 'training'))
from training_structure import (  # noqa: E402
    make_batch,
    make_sampler,
    n_rows,
    photoz_metrics,
)
from train_redshift_flow import load_splits  # noqa: E402
from redshfit_flow_model import RedshiftFlowModel  # noqa: E402


RADII_DIR = '/home/erichabjan/research/galaxy_clusters/data/ml_redshift_data/radii_model/'
MODEL_DIR = os.path.join(RADII_DIR, 'model_files')
OUT_ROOT = os.path.join(RADII_DIR, 'inference_results')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-name', required=True,
                   help='run to load from --model-dir, as passed to train_redshift_flow.py')
    p.add_argument('--checkpoint', choices=['best', 'best_nmad', 'last'], default='best',
                   help='best = lowest validation loss (the selected model), '
                        'best_nmad = lowest validation NMAD, last = final training step')
    p.add_argument('--splits', nargs='+', default=['train', 'validation', 'test'],
                   choices=['train', 'validation', 'test'])
    p.add_argument('--include-aug', action='store_true',
                   help='also sample the noise-augmented train/validation rows '
                        '(as separate train_aug / validation_aug outputs)')
    p.add_argument('--posterior-samples', type=int, default=200, help='redshift draws per galaxy')
    p.add_argument('--ode-steps', type=int, default=100, help='Heun steps for the flow ODE solve')
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--model-dir', default=MODEL_DIR)
    p.add_argument('--out-root', default=OUT_ROOT,
                   help='results go to <out-root>/<run-name>/')
    return p.parse_args()


def load_config(model_dir, run_name):
    path = os.path.join(model_dir, f'{run_name}_config.pkl')
    if not os.path.exists(path):
        raise FileNotFoundError(f'no config at {path}; run train_redshift_flow.py '
                                f'--run-name {run_name} first')
    with open(path, 'rb') as f:
        return pickle.load(f)


def checkpoint_paths(model_dir, run_name, which):
    """(state path, meta path) for the requested checkpoint."""
    if which in ('best', 'best_nmad'):
        tag = '_best' if which == 'best' else '_best_nmad'
        return (os.path.join(model_dir, f'{run_name}{tag}_state.msgpack'),
                os.path.join(model_dir, f'{run_name}{tag}_meta.pkl'))
    ### last: the terminal checkpoint with the highest step
    found = glob.glob(os.path.join(model_dir, f'{run_name}_state_step*.msgpack'))
    if not found:
        raise FileNotFoundError(f'no {run_name}_state_step*.msgpack in {model_dir}')
    path = max(found, key=lambda p: int(re.search(r'_step(\d+)\.msgpack$', p).group(1)))
    return path, path.replace('_state_step', '_meta_step').replace('.msgpack', '.pkl')


def load_params(model_dir, run_name, which):
    """Params from a serialized TrainState, without rebuilding the optimizer."""
    state_path, meta_path = checkpoint_paths(model_dir, run_name, which)
    if not os.path.exists(state_path):
        raise FileNotFoundError(f'no checkpoint at {state_path}')
    with open(state_path, 'rb') as f:
        restored = serialization.msgpack_restore(f.read())
    if 'params' not in restored:
        raise KeyError(f'{state_path} has no "params" entry; keys are {sorted(restored)}')
    step = None
    if os.path.exists(meta_path):
        with open(meta_path, 'rb') as f:
            step = pickle.load(f).get('step')
    return restored['params'], state_path, step


def draw_samples(sampler, params, data, batch_size, key, include_mask):
    """Full posterior for every row of a split, in file order: (n, n_samples) float32."""
    n = n_rows(data)
    out = []
    for i in range(0, n, batch_size):
        bidx = np.arange(i, min(i + batch_size, n))
        images, features, profiles, _, _ = make_batch(data, bidx, include_mask=include_mask)
        key, subkey = jax.random.split(key)
        draws = np.asarray(sampler(params, images, features, profiles, subkey))  # (S, B, 1)
        out.append(draws[:, :, 0].T.astype(np.float32))                          # (B, S)
    return np.concatenate(out, axis=0)


def coverage(samples, z_true, level):
    """Fraction of galaxies whose label falls in the central `level` posterior interval."""
    lo = np.percentile(samples, 50 * (1 - level), axis=1)
    hi = np.percentile(samples, 50 * (1 + level), axis=1)
    return float(np.mean((z_true >= lo) & (z_true <= hi)))


def split_metrics(samples, z_true):
    median = np.median(samples, axis=1)
    q16, q84 = np.percentile(samples, [16, 84], axis=1)
    m = photoz_metrics(median, z_true, q16, q84)
    m['coverage_95'] = coverage(samples, z_true, 0.95)
    m['mean_posterior_sigma'] = float(samples.std(axis=1).mean())
    m['n'] = int(len(z_true))
    return m


def print_metrics(label, m):
    print(f'  {label:<22} n={m["n"]:<5} nmad {m["nmad"]:.4f}  '
          f'outliers {100 * m["outlier_frac"]:.1f}%  bias {m["bias"]:+.4f}  '
          f'rmse {m["rmse"]:.4f}  sigma {m["mean_posterior_sigma"]:.4f}  '
          f'coverage 68% {100 * m["coverage68"]:.1f}  95% {100 * m["coverage_95"]:.1f}')


def main():
    args = parse_args()
    out_dir = os.path.join(args.out_root, args.run_name)
    os.makedirs(out_dir, exist_ok=True)

    config = load_config(args.model_dir, args.run_name)
    params, params_path, step = load_params(args.model_dir, args.run_name, args.checkpoint)
    model = RedshiftFlowModel(**config['model_kwargs'])
    include_mask = config['include_mask']
    n_params = sum(x.size for x in jax.tree_util.tree_leaves(params))

    print(f'run          : {args.run_name}')
    print(f'checkpoint   : {args.checkpoint} (step {step}) -> {params_path}')
    print(f'branches     : {config["branches"]}  inputs: {config["inputs"]}')
    print(f'parameters   : {n_params:,}')
    print(f'z_mean/z_std : {model.z_mean:.4f} / {model.z_std:.4f}')
    print(f'sampling     : {args.posterior_samples} draws, {args.ode_steps} ODE steps')
    print(f'output       : {out_dir}')

    ### Reload exactly what the run was trained on, but clean rows only
    load_args = argparse.Namespace(**config['args'])
    load_args.train_set = 'clean'
    load_args.val_set = 'clean'
    load_args.no_test_monitor = 'test' not in args.splits
    data = load_splits(load_args)
    jobs = [(s, data[s]) for s in args.splits]
    if args.include_aug:
        for s in ('train', 'validation'):
            if s not in args.splits:
                continue
            aug_args = argparse.Namespace(**vars(load_args))
            aug_args.no_test_monitor = True
            if s == 'train':
                aug_args.train_set = 'aug'
            else:
                aug_args.val_set = 'aug'
            jobs.append((f'{s}_aug', load_splits(aug_args)[s]))

    sampler = make_sampler(model, n_steps=args.ode_steps, n_samples=args.posterior_samples)

    summary = dict(run_name=args.run_name, checkpoint=args.checkpoint, step=step)
    for name, d in jobs:
        samples = draw_samples(sampler, params, d, args.batch_size,
                               jax.random.PRNGKey(args.seed), include_mask)
        z_true = np.asarray(d['z']).reshape(-1)
        z_err = np.asarray(d['z_err']).reshape(-1)
        z_source = str(d['metadata']['redshift_column'])

        print(f'\n{name}: {samples.shape[0]} galaxies x {samples.shape[1]} draws against {z_source}')
        metrics = split_metrics(samples, z_true)
        print_metrics('all', metrics)
        summary[name] = metrics

        median = np.median(samples, axis=1)
        q16, q84 = np.percentile(samples, [16, 84], axis=1)
        base = os.path.join(out_dir, f'{args.run_name}_{name}')
        np.save(f'{base}_samples.npy', samples)
        np.save(f'{base}_z_true.npy', z_true.astype(np.float32))
        extras = {k: d[k] for k in ('clean_index', 'noise_scale') if k in d}
        np.savez(
            f'{base}_predictions.npz',
            samples=samples,
            z_true=z_true.astype(np.float32),
            z_err=z_err.astype(np.float32),
            z_source=z_source,
            z_pred_mean=samples.mean(axis=1).astype(np.float32),
            z_pred_median=median.astype(np.float32),
            z_pred_sigma=samples.std(axis=1).astype(np.float32),
            z_pred_p16=q16.astype(np.float32),
            z_pred_p84=q84.astype(np.float32),
            source_row=d['source_row'],
            ra=d['ra'],
            dec=d['dec'],
            field=d['field'],
            group_id=d['group_id'],
            split=name,
            run_name=args.run_name,
            checkpoint=args.checkpoint,
            checkpoint_step=-1 if step is None else int(step),
            branches=np.array(config['branches']),
            **extras,
        )
        print(f'  wrote {base}_samples.npy, _z_true.npy, _predictions.npz')

    with open(os.path.join(out_dir, f'{args.run_name}_infer_metrics.pkl'), 'wb') as f:
        pickle.dump(summary, f)
    print(f'\nSaved results for {len(jobs)} split(s) to {out_dir}')


if __name__ == '__main__':
    main()
