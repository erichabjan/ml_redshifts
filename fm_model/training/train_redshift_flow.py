"""Train the flow-matching redshift model.

Default (radii model): radial profiles only, trained on the clean + noise-
augmented spec-z training profiles, early-stopped on the clean validation
loss. The image and catalog branches still work, alone or combined with the
profiles, on the same galaxies (the images/catalog come from the matching
{split}.hdf5 rows), so models can be compared on equal footing.

The test split (LoVoCCS photo-z in radii_model/) is loaded for monitoring
only: logged, never used for gradients, early stopping or model selection.

    python3 train_redshift_flow.py --run-name profiles_baseline
    python3 train_redshift_flow.py --run-name profiles_small \\
        --profile-conv-features 16 32 --profile-mlp-features 64 \\
        --embed-dim 32 --velocity-width 48 --velocity-depth 2
    python3 train_redshift_flow.py --run-name cnn_catalog --branches images features
    python3 train_redshift_flow.py --run-name profiles_plus_catalog --branches profiles features

Run on this machine through ./train.sh, which starts a screen session.
"""

import argparse
import os
import pickle
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from training_structure import (  # noqa: E402
    LOSS_WEIGHTINGS,
    MLP_FEATURES,
    WANDB_DIR,
    WEIGHT_FLOOR,
    attach_source_inputs,
    concat_splits,
    describe_inputs,
    preload_hdf5_to_memory,
    preload_profiles,
    train_model,
)
from redshfit_flow_model import RedshiftFlowModel  # noqa: E402


DATA_DIR = '/home/erichabjan/research/galaxy_clusters/data/ml_redshift_data/radii_model/'
SAVE_DIR = '/home/erichabjan/research/galaxy_clusters/data/ml_redshift_data/radii_model/model_files/'
BRANCHES = ('profiles', 'images', 'features')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-name', default='radii_flow',
                   help='prefix for every file written to --save-dir')
    p.add_argument('--data-dir', default=DATA_DIR)
    p.add_argument('--save-dir', default=SAVE_DIR)

    ### Inputs
    p.add_argument('--branches', nargs='+', default=['profiles'], choices=BRANCHES,
                   help='encoder branches to use')
    p.add_argument('--train-set', default='clean+aug', choices=['clean', 'aug', 'clean+aug'],
                   help='training rows: clean galaxies, their noise-augmented profile copies, '
                        'or both. Augmented rows point back at their source galaxy, so the '
                        'image/catalog branches see that galaxy\'s (unaugmented) stamp/features')
    p.add_argument('--val-set', default='clean', choices=['clean', 'aug'],
                   help='validation rows used for the early-stopping loss')
    p.add_argument('--features', nargs='+', default=list(MLP_FEATURES),
                   help='catalog columns for the features branch')
    p.add_argument('--no-mask', action='store_true',
                   help='images branch: do not append the 3 pixel-mask channels')
    p.add_argument('--raw-inputs', action='store_true',
                   help='load unnormalized inputs instead of the z-scored ones')
    p.add_argument('--no-augment', action='store_true',
                   help='disable on-the-fly augmentation (dihedral stamps, profile noise)')
    p.add_argument('--profile-noise', type=float, default=0.0,
                   help='std of Gaussian noise added to the z-scored profile inputs '
                        'during training, on top of the precomputed augmented copies')
    p.add_argument('--no-test-monitor', action='store_true',
                   help='do not load the test split at all')

    ### Architecture: profile branch
    p.add_argument('--profile-conv-features', nargs='+', type=int, default=[32, 64],
                   help='channels of each conv stage along radius (each stage halves the rings)')
    p.add_argument('--profile-kernel-size', type=int, default=3)
    p.add_argument('--profile-mlp-features', nargs='*', type=int, default=[128],
                   help='hidden layers of the MLP after the radial convs (may be empty)')
    ### Architecture: image and catalog branches
    p.add_argument('--cnn-features', nargs='+', type=int, default=[24, 48, 96])
    p.add_argument('--mlp-features', nargs='*', type=int, default=[64, 64])
    ### Architecture: shared
    p.add_argument('--embed-dim', type=int, default=128,
                   help='width of each branch embedding and of the fused condition')
    p.add_argument('--velocity-width', type=int, default=112)
    p.add_argument('--velocity-depth', type=int, default=3)
    p.add_argument('--time-embed-dim', type=int, default=64)
    p.add_argument('--dropout-rate', type=float, default=0.15, help='dropout in the encoder MLPs')
    p.add_argument('--spatial-dropout-rate', type=float, default=0.1,
                   help='channel dropout inside the conv stacks')
    p.add_argument('--head-dropout-rate', type=float, default=0.1,
                   help='dropout in the flow-matching head')

    ### Optimization
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--num-train-steps', type=int, default=20_000)
    p.add_argument('--learning-rate', type=float, default=1e-3)
    p.add_argument('--warmup-steps', type=int, default=500)
    p.add_argument('--grad-clipping', type=float, default=1.0)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--loss-weighting', default='neglog10', choices=LOSS_WEIGHTINGS,
                   help='per-galaxy loss weight from z_err: -log10(z_err), '
                        '1/(z_err^2 + floor^2), or uniform')
    p.add_argument('--weight-floor', type=float, default=WEIGHT_FLOOR,
                   help='floor for --loss-weighting inverse_variance')
    p.add_argument('--seed', type=int, default=42)

    ### Evaluation and early stopping
    p.add_argument('--eval-every', type=int, default=250,
                   help='steps between validation-loss evaluations')
    p.add_argument('--eval-repeats', type=int, default=8,
                   help='Monte Carlo draws averaged into each validation loss')
    p.add_argument('--patience', type=int, default=20,
                   help='validation evals without improvement before stopping; 0 disables')
    p.add_argument('--min-delta', type=float, default=0.0,
                   help='improvement in validation loss needed to reset patience')
    p.add_argument('--sample-every', type=int, default=1000,
                   help='steps between ODE sampling for photo-z metrics')
    p.add_argument('--log-every', type=int, default=100)
    p.add_argument('--ode-steps', type=int, default=50)
    p.add_argument('--posterior-samples', type=int, default=32)

    ### Bookkeeping
    p.add_argument('--wandb-project', default='superbit-redshift-flow')
    p.add_argument('--wandb-mode', default='online', choices=['online', 'offline', 'disabled'])
    p.add_argument('--wandb-dir', default=WANDB_DIR, help='parent of the wandb/ run folder')
    p.add_argument('--notes', default='')
    p.add_argument('--max-runtime-hours', type=float, default=24.0)

    args = p.parse_args()
    args.branches = list(dict.fromkeys(args.branches))
    return args


def load_splits(args):
    """Load train/validation/test for the requested branches."""
    use_profiles = 'profiles' in args.branches
    use_images = 'images' in args.branches
    use_features = 'features' in args.branches
    normalized = not args.raw_inputs
    include_mask = not args.no_mask
    path = lambda name: os.path.join(args.data_dir, name)

    splits = ['train', 'validation'] + ([] if args.no_test_monitor else ['test'])

    def source(split):
        return preload_hdf5_to_memory(path(f'{split}.hdf5'), feature_names=args.features,
                                      normalized=normalized, include_mask=include_mask)

    ### Every configuration indexes galaxies through the profile files, so all
    ### branches see exactly the same rows (profile building dropped a few
    ### galaxies with an empty ring) and augmented rows can be used with any branch
    prof = {s: preload_profiles(path(f'profiles_{s}.hdf5'), normalized=normalized) for s in splits}
    aug = {}
    if args.train_set != 'clean':
        aug['train'] = preload_profiles(path('profiles_train_aug.hdf5'), normalized=normalized)
    if args.val_set == 'aug':
        aug['validation'] = preload_profiles(path('profiles_validation_aug.hdf5'), normalized=normalized)

    data = {}
    for s in splits:
        if s == 'train' and args.train_set == 'aug':
            d = concat_splits(aug['train'])
            ### standardize with the clean split all the same
            d['z_mean'], d['z_std'] = prof['train']['z_mean'], prof['train']['z_std']
        elif s == 'train' and args.train_set == 'clean+aug':
            d = concat_splits(prof['train'], aug['train'])
        elif s == 'validation' and args.val_set == 'aug':
            d = concat_splits(aug['validation'])
        else:
            d = prof[s]
        if use_images or use_features:
            d = attach_source_inputs(d, source(s), use_images, use_features)
        if not use_profiles:
            d['profiles'] = None
        data[s] = d
    return data


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    include_mask = not args.no_mask

    data = load_splits(args)
    train_data, val_data = data['train'], data['validation']
    test_data = data.get('test')

    ### The flow runs on (z - z_mean) / z_std from the clean training split
    model_kwargs = dict(
        cnn_features=tuple(args.cnn_features),
        profile_conv_features=tuple(args.profile_conv_features),
        profile_kernel_size=args.profile_kernel_size,
        profile_mlp_features=tuple(args.profile_mlp_features),
        mlp_features=tuple(args.mlp_features),
        embed_dim=args.embed_dim,
        velocity_width=args.velocity_width,
        velocity_depth=args.velocity_depth,
        time_embed_dim=args.time_embed_dim,
        dropout_rate=args.dropout_rate,
        spatial_dropout_rate=args.spatial_dropout_rate,
        head_dropout_rate=args.head_dropout_rate,
        z_mean=train_data['z_mean'],
        z_std=train_data['z_std'],
    )
    model = RedshiftFlowModel(**model_kwargs)

    (state, train_loss, val_loss, test_loss,
     metrics_history, test_metrics_history) = train_model(
        train_data, val_data, model,
        test_data=test_data,
        batch_size=args.batch_size,
        num_train_steps=args.num_train_steps,
        eval_every=args.eval_every,
        sample_every=args.sample_every,
        log_every=args.log_every,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        grad_clipping=args.grad_clipping,
        weight_decay=args.weight_decay,
        include_mask=include_mask,
        augment=not args.no_augment,
        profile_noise=args.profile_noise,
        loss_weighting=args.loss_weighting,
        weight_floor=args.weight_floor,
        n_eval_repeats=args.eval_repeats,
        n_ode_steps=args.ode_steps,
        n_posterior_samples=args.posterior_samples,
        early_stopping_patience=args.patience if args.patience > 0 else None,
        early_stopping_min_delta=args.min_delta,
        seed=args.seed,
        wandb_project=args.wandb_project,
        wandb_mode=args.wandb_mode,
        wandb_dir=args.wandb_dir,
        wandb_notes=args.notes,
        cfg_dict=vars(args),
        checkpoint_dir=args.save_dir,
        checkpoint_prefix=args.run_name,
        max_runtime_hours=args.max_runtime_hours,
    )

    ### Best-validation-loss weights, plus everything needed to rebuild the model
    out = lambda suffix: os.path.join(args.save_dir, f'{args.run_name}_{suffix}')
    with open(out('params.pkl'), 'wb') as f:
        pickle.dump(state.params, f)
    with open(out('config.pkl'), 'wb') as f:
        pickle.dump(dict(
            model_kwargs=model_kwargs,
            branches=args.branches,
            inputs=describe_inputs(train_data, include_mask),
            profile_names=train_data.get('profile_names'),
            feature_names=train_data['feature_names'],
            image_channels=train_data['image_channels'],
            mask_channels=train_data['mask_channels'],
            include_mask=include_mask,
            normalized=not args.raw_inputs,
            args=vars(args),
        ), f)
    np.save(out('train_loss.npy'), train_loss)
    np.save(out('val_loss.npy'), val_loss)
    np.save(out('test_loss.npy'), test_loss)
    with open(out('metrics.pkl'), 'wb') as f:
        pickle.dump(metrics_history, f)
    with open(out('test_metrics.pkl'), 'wb') as f:
        pickle.dump(test_metrics_history, f)

    print(f'\nSaved best-validation-loss weights and results to {args.save_dir} '
          f'under "{args.run_name}"')


if __name__ == '__main__':
    main()
