"""Data loading, losses, steps and the training loop for the redshift flow model.

Three input branches, any combination of which can be used (see
redshfit_flow_model.py):
  profiles  (n, 12, 9)        mask-aware radial profiles, profiles_*.hdf5
                              (radii model; data_preprocess/radial_profiles.py)
  images    (n, 51, 51, 9+3)  postage stamps (+ mask planes), {split}.hdf5
  features  (n, F)            catalog columns, {split}.hdf5

Every batch is the tuple (images, features, profiles, z, z_err), with None for
unused branches.

The loss is a flow-matching MSE in standardized redshift space, weighted per
galaxy by the quality of its redshift label (``loss_weights``). Training stops
early when the validation loss stops improving; the best-validation-loss
parameters are what ``train_model`` returns.
"""

from typing import Any, Dict, Iterator, Optional, Sequence, Tuple
import os
import pickle
import time

import h5py
import numpy as np

import jax
import jax.numpy as jnp
import optax
from flax import serialization
from flax.training import train_state

import wandb

from redshfit_flow_model import profiles_to_radial


### wandb writes its run data to <WANDB_DIR>/wandb/, so this is the parent of
### the wandb folder itself, not the folder.
WANDB_DIR = '/home/erichabjan/research/galaxy_clusters/sandbox_notebooks/ml_redshift_logs'
WANDB_ENTITY = 'erichabjan-northeastern-university'

### Catalog columns fed to the MLP branch.
###
### The HDF5 files carry 14 columns, but only these six are independent. The
### other eight are exact analytic functions of them, verified numerically on
### the source catalogs:
###   R_{b,g,u}_prepsf == 0.600000 * R_{b,g,u}
###   m_x              == 30 - 2.5*log10(FLUX_AUTO_x)   (zero point 30)
###   color_bg         == m_b - m_g,   color_ub == m_u - m_b
MLP_FEATURES: Tuple[str, ...] = ("m_b", "m_g", "m_u", "R_b", "R_g", "R_u")

### Loss weighting (see loss_weights)
LOSS_WEIGHTINGS = ("neglog10", "inverse_variance", "none")
WEIGHT_FLOOR = 0.01          # inverse_variance: added in quadrature to z_err
NEGLOG10_MIN = 0.1           # neglog10: weights never drop below this


def _decode(values) -> np.ndarray:
    return np.array([s.decode() if isinstance(s, bytes) else s for s in values])


### ------------------------------------------------------------- loading


def preload_hdf5_to_memory(
    file_path: str,
    feature_names: Sequence[str] = MLP_FEATURES,
    normalized: bool = True,
    include_mask: bool = True,
) -> Dict[str, Any]:
    """Load one image/catalog split ({split}.hdf5, from data_process*.py) into memory.

    Returns, for n galaxies:
      images      (n, 51, 51, 9) float32  the nine VIGNET channels, in the
                                          order given by metadata["image_channels"]
      image_mask  (n, 51, 51, 3) float32  1.0 = good pixel, 0.0 = masked, for
                                          the three raw VIGNETs
      features    (n, F)         float32  the requested catalog columns
      profiles    None                    (see preload_profiles)
      z, z_err    (n, 1)         float32  training target and its uncertainty
      z_lovoccs / z_desi and their _err   both estimates, NaN where unavailable
      ra, dec, field, group_id            provenance
      z_mean, z_std              float    for the model's standardized space
      metadata                   dict     the file attributes

    normalized=True loads images_norm / features_norm (fit on the training
    split); normalized=False loads the raw values.
    """
    print(f"\nPreloading {file_path} into memory...")
    start = time.time()

    with h5py.File(file_path, "r") as f:
        metadata = {k: f.attrs[k] for k in f.attrs.keys()}

        image_key = "images_norm" if normalized else "images"
        feature_key = "features_norm" if normalized else "features"

        images = np.asarray(f[image_key][:], dtype=np.float32)
        n_samples = images.shape[0]

        stored = [str(c) for c in metadata["feature_names"]]
        missing = [c for c in feature_names if c not in stored]
        if missing:
            raise KeyError(f"{file_path} has no catalog columns {missing}; available: {stored}")
        cols = [stored.index(c) for c in feature_names]
        features = np.asarray(f[feature_key][:, cols], dtype=np.float32)

        if include_mask and "image_mask" in f:
            image_mask = np.asarray(f["image_mask"][:], dtype=np.float32)
            mask_channels = [str(c) for c in metadata.get("image_mask_channels", [])]
        else:
            image_mask = None
            mask_channels = []

        def column(name):
            return np.asarray(f[name][:], dtype=np.float32).reshape(n_samples, 1)

        z = column("z")
        z_err = column("z_err")
        redshifts = {name: column(name)
                     for name in ("z_lovoccs", "z_lovoccs_err", "z_desi", "z_desi_err")
                     if name in f}

        out = dict(
            images=images,
            image_mask=image_mask,
            features=features,
            profiles=None,
            z=z,
            z_err=z_err,
            ra=np.asarray(f["ra"][:], dtype=np.float64),
            dec=np.asarray(f["dec"][:], dtype=np.float64),
            field=_decode(f["field"][:]),
            group_id=np.asarray(f["group_id"][:], dtype=np.int32),
            feature_names=list(feature_names),
            image_channels=[str(c) for c in metadata["image_channels"]],
            mask_channels=mask_channels,
            z_mean=float(z.mean()),
            z_std=float(z.std()),
            metadata=metadata,
        )
        out.update(redshifts)
        for name in ("spectype", "at_edge", "zwarn"):
            if name in f:
                out[name] = _decode(f[name][:])

    print(f"✓ Loaded {n_samples} galaxies in {time.time() - start:.2f}s")
    print(f"  images   {images.shape} from '{image_key}'")
    if image_mask is not None:
        print(f"  mask     {image_mask.shape} for {mask_channels}, "
              f"{100 * (1.0 - float(image_mask.mean())):.2f}% masked")
    print(f"  features {features.shape} from '{feature_key}': {list(feature_names)}")
    print(f"  z        {metadata['redshift_column']} min={float(z.min()):.4f} "
          f"mean={float(z.mean()):.4f} max={float(z.max()):.4f}")
    return out


def preload_profiles(file_path: str, normalized: bool = True) -> Dict[str, Any]:
    """Load one profiles_*.hdf5 file (radial_profiles.py) into memory.

    Returns, for n rows:
      profiles     (n, 12, 9) float32  rings x quantities, see profiles_to_radial
      profile_quantities                the 9 quantity names, in channel order
      images, image_mask, features      None (attach with attach_source_inputs)
      z, z_err     (n, 1) float32
      source_row   (n,) int            row in the matching {split}.hdf5
      clean_index, noise_scale          augmented files only
      field, group_id, ra, dec          provenance
      z_mean, z_std, metadata
    """
    print(f"\nPreloading {file_path} into memory...")
    with h5py.File(file_path, "r") as f:
        metadata = {k: f.attrs[k] for k in f.attrs.keys()}
        key = "profiles_norm" if normalized else "profiles"
        flat = np.asarray(f[key][:], dtype=np.float32)
        names = [str(n) for n in metadata["profile_names"]]
        n_rings = len(metadata["ring_edges_px"]) - 1
        profiles, quantities = profiles_to_radial(flat, names, n_rings=n_rings)
        n = flat.shape[0]

        def column(name):
            return np.asarray(f[name][:], dtype=np.float32).reshape(n, 1)

        z = column("z")
        out = dict(
            profiles=np.ascontiguousarray(profiles),
            profile_quantities=quantities,
            profile_names=names,
            images=None,
            image_mask=None,
            features=None,
            z=z,
            z_err=column("z_err"),
            source_row=np.asarray(f["source_row"][:], dtype=np.int64),
            field=_decode(f["field"][:]),
            group_id=np.asarray(f["group_id"][:], dtype=np.int32),
            ra=np.asarray(f["ra"][:], dtype=np.float64),
            dec=np.asarray(f["dec"][:], dtype=np.float64),
            feature_names=[],
            image_channels=[],
            mask_channels=[],
            z_mean=float(z.mean()),
            z_std=float(z.std()),
            metadata=metadata,
        )
        for name in ("z_lovoccs", "z_lovoccs_err", "z_desi", "z_desi_err"):
            if name in f:
                out[name] = column(name)
        for name in ("clean_index", "noise_scale"):
            if name in f:
                out[name] = f[name][:]

    print(f"✓ Loaded {n} rows: profiles {out['profiles'].shape} from '{key}' "
          f"({out['profiles'].nbytes / 1e6:.1f} MB), z = {metadata['redshift_column']} "
          f"[{float(z.min()):.4f}, {float(z.max()):.4f}]")
    return out


def concat_splits(primary: Dict[str, Any], *others: Dict[str, Any]) -> Dict[str, Any]:
    """Stack rows of several loaded files (e.g. clean + augmented training profiles).

    Per-row arrays are concatenated; everything else, including z_mean/z_std,
    comes from `primary`, so standardization stays tied to the clean split.
    Keys that are missing from any file (clean_index, noise_scale) are dropped.
    """
    n0 = len(primary["z"])
    out = dict(primary)
    for k, v in primary.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n0:
            if all(isinstance(o.get(k), np.ndarray) for o in others):
                out[k] = np.concatenate([v] + [o[k] for o in others])
            else:
                out.pop(k)
    out["n_sources"] = [n0] + [len(o["z"]) for o in others]
    return out


def attach_source_inputs(
    prof: Dict[str, Any],
    source: Dict[str, Any],
    use_images: bool,
    use_features: bool,
) -> Dict[str, Any]:
    """Give profile rows the images and/or catalog features of the galaxy they came from.

    Profile files keep `source_row`, the row of the matching {split}.hdf5, so
    an augmented copy points at the same stamp as its clean original. Rather
    than duplicating stamps per row, the source arrays are stored once and
    indexed through ``source_index`` when a batch is built.
    """
    out = dict(prof)
    out["source_index"] = prof["source_row"]
    if use_images:
        out["images"] = source["images"]
        out["image_mask"] = source["image_mask"]
        out["image_channels"] = source["image_channels"]
        out["mask_channels"] = source["mask_channels"]
    if use_features:
        out["features"] = source["features"]
        out["feature_names"] = source["feature_names"]
    return out


### ------------------------------------------------------------- batching


def n_rows(data: Dict[str, Any]) -> int:
    """Number of rows in a split, independent of which branches are used."""
    return data["z"].shape[0]


def random_dihedral(images: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply an independent random dihedral transform (rotation x flip) to each stamp.

    Exact for odd-sized stamps rotated about the centre pixel; the mask
    channels are transformed along with the vignettes.
    """
    out = np.empty_like(images)
    which = rng.integers(0, 8, size=len(images))
    for t in range(8):
        sel = which == t
        if not sel.any():
            continue
        k, flip = divmod(t, 2)
        block = np.rot90(images[sel], k=k, axes=(1, 2))
        if flip:
            block = block[:, :, ::-1, :]
        out[sel] = block
    return out


def make_batch(
    data: Dict[str, Any],
    bidx: np.ndarray,
    include_mask: bool = True,
    augment: bool = False,
    rng: Optional[np.random.Generator] = None,
    profile_noise: float = 0.0,
) -> Tuple[Any, ...]:
    """Assemble one batch as (images, features, profiles, z, z_err).

    Branches whose array is None in `data` come out as None, which the model's
    encode() skips. When `data` has a source_index (profile rows with attached
    images/features), images and features are looked up through it.

    augment: random dihedral transform of the stamps, and Gaussian noise of
    standard deviation `profile_noise` on the (z-scored) profile inputs. Both
    need an rng. Profiles need no rotation augmentation -- rings are already
    rotation-invariant.
    """
    if augment and rng is None:
        raise ValueError("augment=True requires an rng")
    sidx = data["source_index"][bidx] if data.get("source_index") is not None else bidx

    images = data.get("images")
    if images is not None:
        images = images[sidx]
        if include_mask and data.get("image_mask") is not None:
            images = np.concatenate([images, data["image_mask"][sidx]], axis=-1)
        if augment:
            images = random_dihedral(images, rng)
        images = jnp.asarray(images)

    features = data.get("features")
    if features is not None:
        features = jnp.asarray(features[sidx])

    profiles = data.get("profiles")
    if profiles is not None:
        profiles = profiles[bidx]
        if augment and profile_noise > 0:
            profiles = profiles + profile_noise * rng.standard_normal(profiles.shape).astype(np.float32)
        profiles = jnp.asarray(profiles)

    return (
        images,
        features,
        profiles,
        jnp.asarray(data["z"][bidx]),
        jnp.asarray(data["z_err"][bidx]),
    )


def data_loader(
    data: Dict[str, Any],
    batch_size: int,
    rng: np.random.Generator,
    shuffle: bool = True,
    include_mask: bool = True,
    drop_last: bool = False,
    augment: bool = False,
    profile_noise: float = 0.0,
) -> Iterator[Tuple[Any, ...]]:
    """Iterate once over a split, yielding (images, features, profiles, z, z_err).

    drop_last=True keeps every batch the same shape, so the jitted steps
    compile once. Use it for training; leave it False for evaluation so no
    galaxy is skipped.
    """
    n = n_rows(data)
    idx = np.arange(n)
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, n, batch_size):
        bidx = idx[i:i + batch_size]
        if len(bidx) == 0 or (drop_last and len(bidx) < batch_size):
            continue
        yield make_batch(data, bidx, include_mask=include_mask, augment=augment,
                         rng=rng, profile_noise=profile_noise)


def infinite_data_loader(data, batch_size, rng, shuffle=True, include_mask=True,
                         augment=False, profile_noise=0.0):
    """Endless reshuffled stream of fixed-shape training batches."""
    while True:
        yield from data_loader(data, batch_size=batch_size, rng=rng, shuffle=shuffle,
                               include_mask=include_mask, drop_last=True,
                               augment=augment, profile_noise=profile_noise)


### ------------------------------------------------------- loss weighting


def loss_weights(z_err, scheme: str = "neglog10", floor: float = WEIGHT_FLOOR,
                 neglog10_min: float = NEGLOG10_MIN, xp=jnp):
    """Unnormalized per-galaxy loss weight from the redshift uncertainty.

      neglog10          w = max(-log10(z_err), neglog10_min). Better redshifts
                        count more, gently: for the DESI spec-z (z_err 1e-6 to
                        3e-4) weights span 3.6-6.1, a factor 1.7, so no single
                        galaxy dominates. Photo-z errors (0.005-1) give 0.1-2.3.
      inverse_variance  w = 1 / (z_err^2 + floor^2). With the spec-z errors
                        and any floor >= 1e-3 this is uniform.
      none              w = 1

    xp is the array module (jnp inside jitted code, np for the normalization).
    """
    if scheme == "none":
        return xp.ones_like(z_err)
    if scheme == "inverse_variance":
        return 1.0 / (z_err ** 2 + floor ** 2)
    if scheme == "neglog10":
        return xp.maximum(-xp.log10(xp.maximum(z_err, 1e-12)), neglog10_min)
    raise ValueError(f"unknown loss weighting {scheme!r}; choose from {LOSS_WEIGHTINGS}")


### ---------------------------------------------------------- flow matching


def weighted_fm_loss(
    key,
    condition,       # (B, condition_dim)
    y,               # (B, 1) standardized redshift label
    weight,          # (B, 1) per-galaxy loss weight, normalized to mean ~1
    velocity_fn,     # velocity_fn(y_t, t, condition)
):
    """Uncertainty-weighted flow-matching MSE.

    Linear path from y0 ~ N(0, 1) at t = 0 to the label y at t = 1; the model
    regresses the path's velocity y - y0 and each galaxy's squared error is
    multiplied by its weight. Returns the weighted mean over the batch.
    """
    key_source, key_time = jax.random.split(key)
    y0 = jax.random.normal(key_source, y.shape)
    t = jax.random.uniform(key_time, (y.shape[0], 1), minval=1e-4, maxval=1.0 - 1e-4)
    y_t = (1.0 - t) * y0 + t * y
    target_velocity = y - y0

    per_object = jnp.mean((velocity_fn(y_t, t, condition) - target_velocity) ** 2, axis=-1)
    return jnp.mean(weight[:, 0] * per_object)


### -------------------------------------------------------- state and steps


def create_train_state(
    model,
    rng_key,
    example_batch,
    learning_rate: float = 1e-3,
    warmup_steps: int = 500,
    num_train_steps: int = 50_000,
    grad_clipping: float = 1.0,
    weight_decay: float = 1e-4,
):
    """Initialize params from one example batch and build the AdamW optimizer."""
    images_ex, features_ex, profiles_ex, z_ex, _ = example_batch
    B = z_ex.shape[0]
    params = model.init(
        rng_key, images_ex, features_ex,
        jnp.zeros((B, 1), dtype=jnp.float32), jnp.zeros((B, 1), dtype=jnp.float32),
        training=False, profiles=profiles_ex,
    )["params"]

    schedule = optax.warmup_cosine_decay_schedule(
        init_value=learning_rate / 100.0,
        peak_value=learning_rate,
        warmup_steps=warmup_steps,
        decay_steps=max(num_train_steps, warmup_steps + 1),
        end_value=learning_rate / 50.0,
    )
    tx = optax.chain(
        optax.clip_by_global_norm(grad_clipping),
        optax.adamw(schedule, weight_decay=weight_decay),
    )
    return train_state.TrainState.create(apply_fn=model.apply, params=params, tx=tx)


def _standardization(model):
    """Read the redshift standardization constants off the model."""
    return float(getattr(model, "z_mean", 0.0)), float(getattr(model, "z_std", 1.0))


def make_loss_fn(model, training: bool, weighting: str = "neglog10",
                 weight_norm: float = 1.0, weight_floor: float = WEIGHT_FLOOR):
    """Build the weighted flow-matching loss for one model, in standardized space.

    weight_norm is the mean unnormalized weight over the training split, so
    weights average ~1 there and the loss scale does not depend on the scheme.
    """
    z_mean, z_std = _standardization(model)

    def loss_fn(params, key, images, features, profiles, z, z_err):
        key_fm, key_drop_enc, key_drop_vel = jax.random.split(key, 3)
        rngs_enc = {"dropout": key_drop_enc} if training else None
        rngs_vel = {"dropout": key_drop_vel} if training else None

        y = (z - z_mean) / z_std
        weight = loss_weights(z_err, weighting, floor=weight_floor) / weight_norm

        condition = model.apply(
            {"params": params}, images, features, training, profiles,
            method="encode", rngs=rngs_enc,
        )

        def velocity_fn(y_t, t, cond):
            return model.apply({"params": params}, y_t, t, cond, training,
                               method="velocity", rngs=rngs_vel)

        return weighted_fm_loss(key_fm, condition, y, weight, velocity_fn)

    return loss_fn


def make_train_step(model, **loss_cfg):
    """Return a jitted training step for this model."""
    loss_fn = make_loss_fn(model, training=True, **loss_cfg)

    @jax.jit
    def train_step(state, images, features, profiles, z, z_err, key):
        loss, grads = jax.value_and_grad(loss_fn)(
            state.params, key, images, features, profiles, z, z_err)
        return state.apply_gradients(grads=grads), loss

    return train_step


def make_eval_step(model, n_repeats: int = 1, **loss_cfg):
    """Return a jitted evaluation step (no dropout, no gradient).

    The loss is a Monte Carlo estimate over the base draw y0 and flow time t;
    n_repeats averages that many independent draws, which matters for a small
    validation split used as the early-stopping signal.
    """
    loss_fn = make_loss_fn(model, training=False, **loss_cfg)

    @jax.jit
    def eval_step(params, images, features, profiles, z, z_err, key):
        keys = jax.random.split(key, n_repeats)
        losses = jax.vmap(lambda k: loss_fn(params, k, images, features, profiles, z, z_err))(keys)
        return jnp.mean(losses)

    return eval_step


### ------------------------------------------------- sampling and metrics


def make_sampler(model, n_steps: int = 50, n_samples: int = 32):
    """Return a jitted sampler that draws redshifts by solving the flow ODE.

    sample(params, images, features, profiles, key) -> (n_samples, B, 1)
    redshifts in physical units. The encoder runs once per batch and is reused
    across every ODE step and draw. Integration is Heun (second order).
    """
    z_mean, z_std = _standardization(model)
    dt = 1.0 / n_steps

    @jax.jit
    def sample(params, images, features, profiles, key):
        condition = model.apply({"params": params}, images, features, False, profiles,
                                method="encode")
        B = condition.shape[0]

        def velocity(y, t_scalar):
            t = jnp.full((B, 1), t_scalar, dtype=jnp.float32)
            return model.apply({"params": params}, y, t, condition, False, method="velocity")

        def one_draw(draw_key):
            y0 = jax.random.normal(draw_key, (B, 1))

            def step(y, i):
                t = i * dt
                v1 = velocity(y, t)
                v2 = velocity(y + dt * v1, t + dt)
                return y + 0.5 * dt * (v1 + v2), None

            y1, _ = jax.lax.scan(step, y0, jnp.arange(n_steps, dtype=jnp.float32))
            return y1

        draws = jax.vmap(one_draw)(jax.random.split(key, n_samples))
        return draws * z_std + z_mean

    return sample


def sample_dataset(
    sampler,
    params,
    data: Dict[str, Any],
    batch_size: int,
    key,
    include_mask: bool = True,
    return_draws: bool = False,
) -> Dict[str, np.ndarray]:
    """Run the sampler over a whole split in order, without augmentation.

    Returns a dict of (n,) arrays: mean, median, sigma, q16, q84 of the sampled
    redshifts per galaxy, plus draws (n_samples, n) when return_draws.
    """
    n = n_rows(data)
    out = {k: [] for k in ("mean", "median", "sigma", "q16", "q84", "draws")}
    for i in range(0, n, batch_size):
        bidx = np.arange(i, min(i + batch_size, n))
        images, features, profiles, _, _ = make_batch(data, bidx, include_mask=include_mask)
        key, subkey = jax.random.split(key)
        draws = np.asarray(sampler(params, images, features, profiles, subkey))[:, :, 0]  # (S, B)
        out["mean"].append(draws.mean(axis=0))
        out["median"].append(np.median(draws, axis=0))
        out["sigma"].append(draws.std(axis=0))
        q16, q84 = np.percentile(draws, [16, 84], axis=0)
        out["q16"].append(q16)
        out["q84"].append(q84)
        if return_draws:
            out["draws"].append(draws)
    res = {k: np.concatenate(v, axis=-1) for k, v in out.items() if v}
    return res


def photoz_metrics(z_pred: np.ndarray, z_true: np.ndarray,
                   q16: Optional[np.ndarray] = None,
                   q84: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Standard photometric-redshift quality metrics.

    dz = (z_pred - z_true) / (1 + z_true)
      bias        median dz
      nmad        1.4826 * median |dz - median dz|, the outlier-robust scatter
      outlier     fraction with |dz| > 0.15
      coverage68  fraction of true redshifts inside the 16-84% posterior
                  interval (0.68 if the posteriors are calibrated)
    """
    z_pred = np.asarray(z_pred).reshape(-1)
    z_true = np.asarray(z_true).reshape(-1)
    dz = (z_pred - z_true) / (1.0 + z_true)
    bias = float(np.median(dz))
    m = dict(
        bias=bias,
        nmad=float(1.4826 * np.median(np.abs(dz - bias))),
        outlier_frac=float(np.mean(np.abs(dz) > 0.15)),
        rmse=float(np.sqrt(np.mean((z_pred - z_true) ** 2))),
        mean_offset=float(np.mean(dz)),
    )
    if q16 is not None and q84 is not None:
        m["coverage68"] = float(np.mean((z_true >= np.asarray(q16).reshape(-1)) &
                                        (z_true <= np.asarray(q84).reshape(-1))))
    return m


### ------------------------------------------------------------- training


def describe_inputs(data: Dict[str, Any], include_mask: bool) -> Dict[str, Any]:
    """Shapes of whichever branches a split carries, for logging and saving."""
    info = {}
    if data.get("profiles") is not None:
        info["profiles"] = list(data["profiles"].shape[1:])
        info["profile_quantities"] = list(data["profile_quantities"])
    if data.get("images") is not None:
        c = data["images"].shape[-1]
        if include_mask and data.get("image_mask") is not None:
            c += data["image_mask"].shape[-1]
        info["image_channels"] = int(c)
    if data.get("features") is not None:
        info["features"] = list(data["feature_names"])
    return info


def train_model(
    train_data: Dict[str, Any],
    val_data: Dict[str, Any],
    model,
    test_data: Optional[Dict[str, Any]] = None,
    batch_size: int = 64,
    num_train_steps: int = 20_000,
    eval_every: int = 250,
    sample_every: int = 1000,
    log_every: int = 100,
    learning_rate: float = 1e-3,
    warmup_steps: int = 500,
    grad_clipping: float = 1.0,
    weight_decay: float = 1e-4,
    include_mask: bool = True,
    augment: bool = True,
    profile_noise: float = 0.0,
    loss_weighting: str = "neglog10",
    weight_floor: float = WEIGHT_FLOOR,
    n_eval_repeats: int = 8,
    n_ode_steps: int = 50,
    n_posterior_samples: int = 32,
    early_stopping_patience: Optional[int] = 20,
    early_stopping_min_delta: float = 0.0,
    seed: int = 42,
    wandb_project: str = "superbit-redshift-flow",
    wandb_mode: str = "online",
    wandb_dir: str = WANDB_DIR,
    wandb_notes: str = "",
    cfg_dict: Optional[dict] = None,
    checkpoint_dir: str = "./runtime_checkpoints",
    checkpoint_prefix: str = "redshift_flow",
    max_runtime_hours: float = 24.0,
    runtime_buffer_minutes: float = 10.0,
):
    """Train the redshift flow-matching model.

    Every eval_every steps the weighted flow-matching loss is computed on the
    whole validation split (averaged over n_eval_repeats Monte Carlo draws).
    That validation loss drives early stopping (patience counted in evals,
    improvement must beat the best by early_stopping_min_delta) and the
    "_best" checkpoint. Every sample_every steps the flow ODE is also solved
    over validation to log photo-z metrics; the best-NMAD parameters are saved
    separately as "_best_nmad" for comparison, but never drive stopping.

    test_data is monitoring only: logged, never used for gradients, stopping
    or checkpoint selection, never augmented.

    Returns (best_state, train_losses, val_losses, test_losses,
    metrics_history, test_metrics_history), where best_state holds the
    parameters with the lowest validation loss.
    """
    if loss_weighting not in LOSS_WEIGHTINGS:
        raise ValueError(f"loss_weighting must be one of {LOSS_WEIGHTINGS}")

    rng_key = jax.random.PRNGKey(seed)
    rng_key, init_key = jax.random.split(rng_key)
    train_rng = np.random.default_rng(seed)
    os.makedirs(checkpoint_dir, exist_ok=True)

    z_mean, z_std = _standardization(model)

    ### Normalize the weights by their training-split mean, once, so a batch's
    ### loss does not shift with which galaxies it happens to contain
    w_train = loss_weights(train_data["z_err"], loss_weighting, floor=weight_floor, xp=np)
    weight_norm = float(np.mean(w_train))
    w_rel = w_train / weight_norm
    n_eff = float(w_rel.sum() ** 2 / (w_rel ** 2).sum())
    loss_cfg = dict(weighting=loss_weighting, weight_norm=weight_norm, weight_floor=weight_floor)

    inputs = describe_inputs(train_data, include_mask)
    print(f"\nTraining on {n_rows(train_data)} rows, validating on {n_rows(val_data)}")
    if "n_sources" in train_data:
        print(f"  training rows per source file: {train_data['n_sources']}")
    print(f"  inputs: {inputs}")
    print(f"  z_mean={z_mean:.4f} z_std={z_std:.4f}; labels "
          f"[{float(train_data['z'].min()):.4f}, {float(train_data['z'].max()):.4f}]")
    print(f"  loss weighting '{loss_weighting}': relative weights "
          f"[{w_rel.min():.2f}, {w_rel.max():.2f}], effective n {n_eff:.0f} of {len(w_rel)}")
    print(f"  augmentation: dihedral={augment and train_data.get('images') is not None}, "
          f"profile input noise={profile_noise if augment else 0}")
    if test_data is not None:
        print(f"  monitoring {n_rows(test_data)} test galaxies "
              f"({test_data['metadata']['redshift_column']}) -- logged only")

    train_step = make_train_step(model, **loss_cfg)
    eval_step = make_eval_step(model, n_repeats=n_eval_repeats, **loss_cfg)
    sampler = make_sampler(model, n_steps=n_ode_steps, n_samples=n_posterior_samples)

    train_stream = infinite_data_loader(train_data, batch_size, rng=train_rng, shuffle=True,
                                        include_mask=include_mask, augment=augment,
                                        profile_noise=profile_noise)
    example_batch = next(data_loader(train_data, batch_size=min(batch_size, 4), rng=train_rng,
                                     shuffle=False, include_mask=include_mask))

    state = create_train_state(model, init_key, example_batch, learning_rate=learning_rate,
                               warmup_steps=warmup_steps, num_train_steps=num_train_steps,
                               grad_clipping=grad_clipping, weight_decay=weight_decay)
    n_params = sum(x.size for x in jax.tree_util.tree_leaves(state.params))
    print(f"  {n_params:,} parameters")
    for name, sub in state.params.items():
        print(f"    {name:<16} {sum(x.size for x in jax.tree_util.tree_leaves(sub)):>9,}")

    wandb_config = dict(
        learning_rate=float(learning_rate), warmup_steps=int(warmup_steps),
        grad_clipping=float(grad_clipping), weight_decay=float(weight_decay),
        batch_size=int(batch_size), num_train_steps=int(num_train_steps),
        include_mask=bool(include_mask), inputs=inputs,
        loss_weighting=loss_weighting, weight_floor=float(weight_floor),
        weight_norm=weight_norm, n_eff=n_eff, profile_noise=float(profile_noise),
        n_ode_steps=int(n_ode_steps), n_posterior_samples=int(n_posterior_samples),
        z_mean=z_mean, z_std=z_std, n_params=int(n_params), notes=wandb_notes,
    )
    if cfg_dict:
        wandb_config.update(cfg_dict)
    os.makedirs(wandb_dir, exist_ok=True)
    run = wandb.init(entity=WANDB_ENTITY, project=wandb_project, mode=wandb_mode,
                     dir=wandb_dir, config=wandb_config, name=checkpoint_prefix)
    print(f"  wandb ({wandb_mode}) run data -> {os.path.join(wandb_dir, 'wandb')}")

    train_losses, val_losses, test_losses = [], [], []
    metrics_history, test_metrics_history = [], []

    def save_checkpoint(st, step, reason, tag=""):
        """Full TrainState as flax bytes plus a pickled metadata blob.

        Running bests go to fixed filenames ("_best", "_best_nmad") that
        overwrite themselves; terminal checkpoints keep the step in the name.
        """
        name = f"{checkpoint_prefix}{tag}"
        suffix = "" if tag else f"_step{step}"
        state_path = os.path.join(checkpoint_dir, f"{name}_state{suffix}.msgpack")
        meta_path = os.path.join(checkpoint_dir, f"{name}_meta{suffix}.pkl")
        with open(state_path, "wb") as f:
            f.write(serialization.to_bytes(st))
        meta = dict(
            step=int(step), reason=str(reason),
            train_losses=np.asarray(train_losses, dtype=np.float32),
            val_losses=np.asarray(val_losses, dtype=np.float32),
            test_losses=np.asarray(test_losses, dtype=np.float32),
            metrics_history=metrics_history, test_metrics_history=test_metrics_history,
            z_mean=z_mean, z_std=z_std, inputs=inputs, include_mask=bool(include_mask),
            loss_weighting=loss_weighting, weight_norm=weight_norm, weight_floor=weight_floor,
            best_val_loss=float(best_val), best_val_step=int(best_step),
            wandb_run_id=None if run is None else run.id,
        )
        with open(meta_path, "wb") as f:
            pickle.dump(meta, f)
        print(f"  saved checkpoint ({reason}) -> {state_path}")

    def eval_loss(data, rng_seed):
        """Mean weighted flow-matching loss over a whole split, with fixed keys.

        Fixed keys per batch make the curve comparable from eval to eval.
        """
        total, count = 0.0, 0
        it = data_loader(data, batch_size=batch_size, rng=np.random.default_rng(rng_seed),
                         shuffle=False, include_mask=include_mask, augment=False)
        for k, batch in enumerate(it):
            nb = int(batch[3].shape[0])
            total += float(eval_step(state.params, *batch, jax.random.PRNGKey(1000 + k))) * nb
            count += nb
        return total / max(count, 1)

    def eval_metrics(data, step, offset):
        """Solve the flow ODE over a split and score the posterior medians."""
        s = sample_dataset(sampler, state.params, data, batch_size,
                           jax.random.PRNGKey(offset + step), include_mask=include_mask)
        m = photoz_metrics(s["median"], data["z"], s["q16"], s["q84"])
        m["posterior_sigma"] = float(np.mean(s["sigma"]))
        return m

    def log_metrics(step):
        m = eval_metrics(val_data, step, 2000)
        m["step"] = step
        metrics_history.append(m)
        print(f"Step {step} | val nmad {m['nmad']:.4f} outliers {100 * m['outlier_frac']:.1f}% "
              f"bias {m['bias']:+.4f} rmse {m['rmse']:.4f} "
              f"coverage68 {m['coverage68']:.2f} sigma {m['posterior_sigma']:.4f}")
        run.log({f"val_{k}": v for k, v in m.items() if k != "step"}, step=step)
        if test_data is not None:
            tm = eval_metrics(test_data, step, 3000)
            tm["step"] = step
            test_metrics_history.append(tm)
            print(f"Step {step} | TEST nmad {tm['nmad']:.4f} outliers "
                  f"{100 * tm['outlier_frac']:.1f}% bias {tm['bias']:+.4f} rmse {tm['rmse']:.4f}")
            run.log({f"test_{k}": v for k, v in tm.items() if k != "step"}, step=step)
        return m

    best_val, best_step, best_state = np.inf, -1, state
    best_nmad = np.inf
    evals_without_improvement = 0
    stop_reason = "finished_training"

    start_time = time.time()
    soft_limit_seconds = max_runtime_hours * 3600.0
    buffer_seconds = runtime_buffer_minutes * 60.0

    for step in range(1, num_train_steps + 1):
        batch = next(train_stream)
        rng_key, step_key = jax.random.split(rng_key)
        state, loss_train = train_step(state, *batch, step_key)
        loss_train = float(loss_train)
        train_losses.append(loss_train)

        if step % log_every == 0:
            recent = float(np.mean(train_losses[-log_every:]))
            run.log({"train_loss": recent}, step=step)
            print(f"Step {step} | train_loss (mean of last {log_every}) {recent:.5f} | "
                  f"elapsed {(time.time() - start_time) / 60:.1f} min")

        if step % eval_every == 0:
            loss_val = eval_loss(val_data, seed + 1)
            val_losses.append(loss_val)
            logged = {"val_loss": loss_val}
            msg = f"Step {step} | val_loss {loss_val:.5f}"
            if test_data is not None:
                loss_test = eval_loss(test_data, seed + 2)
                test_losses.append(loss_test)
                logged["test_loss"] = loss_test
                msg += f" | test_loss {loss_test:.5f}"

            if loss_val < best_val - early_stopping_min_delta:
                best_val, best_step, best_state = loss_val, step, state
                evals_without_improvement = 0
                msg += "  (best)"
                save_checkpoint(state, step, "best_val_loss", tag="_best")
            else:
                evals_without_improvement += 1
                msg += f"  ({evals_without_improvement} evals without improvement)"
            logged["best_val_loss"] = best_val
            print(msg)
            run.log(logged, step=step)

            if (early_stopping_patience is not None
                    and evals_without_improvement >= early_stopping_patience):
                print(f"\nEarly stopping at step {step}: validation loss has not improved "
                      f"in {evals_without_improvement} evals (best {best_val:.5f} at step {best_step})")
                stop_reason = "early_stopping"

        if step % sample_every == 0 and stop_reason == "finished_training":
            m = log_metrics(step)
            if m["nmad"] < best_nmad:
                best_nmad = m["nmad"]
                save_checkpoint(state, step, "best_val_nmad", tag="_best_nmad")

        if stop_reason != "finished_training":
            break
        if soft_limit_seconds - (time.time() - start_time) <= buffer_seconds:
            print(f"\nApproaching runtime limit at step {step}")
            stop_reason = "approaching_walltime"
            break

    save_checkpoint(state, step, stop_reason)

    ### Final metrics for the parameters that will be returned. Logged to the
    ### run summary (wandb ignores history entries at an earlier step) and
    ### appended to the histories with at_best_val_loss=True.
    state = best_state
    summary = dict(best_val_loss=best_val, best_val_step=best_step, stop_reason=stop_reason)
    if best_step > 0:
        m = eval_metrics(val_data, best_step, 2000)
        m.update(step=best_step, at_best_val_loss=True)
        metrics_history.append(m)
        summary.update({f"best_val_{k}": v for k, v in m.items() if k not in ("step", "at_best_val_loss")})
        print(f"\nBest validation loss {best_val:.5f} at step {best_step}: "
              f"val nmad {m['nmad']:.4f} outliers {100 * m['outlier_frac']:.1f}% "
              f"bias {m['bias']:+.4f} coverage68 {m['coverage68']:.2f}")
        if test_data is not None:
            tm = eval_metrics(test_data, best_step, 3000)
            tm.update(step=best_step, at_best_val_loss=True)
            test_metrics_history.append(tm)
            summary.update({f"best_test_{k}": v for k, v in tm.items() if k not in ("step", "at_best_val_loss")})
            print(f"  TEST (monitoring) nmad {tm['nmad']:.4f} outliers "
                  f"{100 * tm['outlier_frac']:.1f}% bias {tm['bias']:+.4f}")
    run.summary.update(summary)
    run.finish()
    return (best_state, np.asarray(train_losses), np.asarray(val_losses),
            np.asarray(test_losses), metrics_history, test_metrics_history)
