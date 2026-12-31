"""
JAX/flax.nnx implementation of DragonNet [1].

DragonNet adapts neural network design and training to improve treatment effect
estimation via propensity-score sufficiency and targeted regularization.

References:
    [1] C. Shi, D. Blei, V. Veitch (2019).
        Adapting Neural Networks for the Estimation of Treatment Effects.
        https://arxiv.org/pdf/1906.02120.pdf
"""

import json
import os

import numpy as np
import jax
import jax.numpy as jnp
from flax import nnx
import optax
from sklearn.model_selection import train_test_split

from causalml.inference.jax.utils import (
    dragonnet_loss_binarycross,
    make_tarreg_loss,
    validate_binary,
)
from causalml.inference.meta.utils import convert_pd_to_np
from causalml.inference._arg_order import shim_arg_order


class EpsilonLayer(nnx.Module):
    """Learned scalar epsilon broadcast to batch shape.

    A single trainable parameter that is broadcast to match the batch
    dimension, enabling targeted regularization in DragonNet.
    """

    def __init__(self, rngs: nnx.Rngs):
        """Initializes EpsilonLayer with a random scalar parameter.

        Matches TF's RandomNormal(stddev=0.05) initializer.

        Args:
            rngs: flax.nnx RNG container.
        """
        self.epsilon = nnx.Param(jax.random.normal(rngs.params(), shape=(1, 1)) * 0.05)

    def __call__(self, inputs):
        """Broadcasts epsilon to (batch, 1).

        Args:
            inputs: Array of shape (n, *) used only to determine batch size.

        Returns:
            Array of shape (n, 1) filled with the learned epsilon value.
        """
        return self.epsilon[...] * jnp.ones_like(inputs)[:, 0:1]


class DragonNetModule(nnx.Module):
    """flax.nnx DragonNet architecture.

    Three shared representation layers, a propensity head, two outcome heads
    (y0 and y1), and a learned epsilon scalar. Output is the concatenation
    [y0, y1, propensity, epsilon] with shape (n, 4).
    """

    def __init__(
        self, input_dim: int, neurons_per_layer: int, reg_l2: float, rngs: nnx.Rngs
    ):
        """Initializes all layers of DragonNet.

        Args:
            input_dim: Number of input features.
            neurons_per_layer: Width of shared representation layers.
            reg_l2: L2 regularization coefficient applied to outcome head kernels.
            rngs: flax.nnx RNG container.
        """
        half = neurons_per_layer // 2

        # Match TF initializers: RandomNormal for representation,
        # glorot_uniform (Keras default) for all other layers.
        repr_init = jax.nn.initializers.normal(stddev=0.05)
        default_init = jax.nn.initializers.glorot_uniform()

        # Shared representation
        self.repr1 = nnx.Linear(
            input_dim, neurons_per_layer, kernel_init=repr_init, rngs=rngs
        )
        self.repr2 = nnx.Linear(
            neurons_per_layer, neurons_per_layer, kernel_init=repr_init, rngs=rngs
        )
        self.repr3 = nnx.Linear(
            neurons_per_layer, neurons_per_layer, kernel_init=repr_init, rngs=rngs
        )

        # Propensity head
        self.t_head = nnx.Linear(
            neurons_per_layer, 1, kernel_init=default_init, rngs=rngs
        )

        # Outcome head y0
        self.y0_h1 = nnx.Linear(
            neurons_per_layer, half, kernel_init=default_init, rngs=rngs
        )
        self.y0_h2 = nnx.Linear(half, half, kernel_init=default_init, rngs=rngs)
        self.y0_out = nnx.Linear(half, 1, kernel_init=default_init, rngs=rngs)

        # Outcome head y1
        self.y1_h1 = nnx.Linear(
            neurons_per_layer, half, kernel_init=default_init, rngs=rngs
        )
        self.y1_h2 = nnx.Linear(half, half, kernel_init=default_init, rngs=rngs)
        self.y1_out = nnx.Linear(half, 1, kernel_init=default_init, rngs=rngs)

        # Epsilon
        self.epsilon_layer = EpsilonLayer(rngs=rngs)

        self.reg_l2 = reg_l2

    def __call__(self, x):
        """Forward pass returning (y0, y1, propensity, epsilon) concatenated.

        Args:
            x: Input array of shape (n, input_dim).

        Returns:
            Array of shape (n, 4): [y0, y1, propensity, epsilon].
        """
        # Shared representation
        z = jax.nn.elu(self.repr1(x))
        z = jax.nn.elu(self.repr2(z))
        z = jax.nn.elu(self.repr3(z))

        # Propensity
        t_pred = jax.nn.sigmoid(self.t_head(z))

        # Outcome y0
        y0 = jax.nn.elu(self.y0_h1(z))
        y0 = jax.nn.elu(self.y0_h2(y0))
        y0 = self.y0_out(y0)

        # Outcome y1
        y1 = jax.nn.elu(self.y1_h1(z))
        y1 = jax.nn.elu(self.y1_h2(y1))
        y1 = self.y1_out(y1)

        eps = self.epsilon_layer(t_pred)

        return jnp.concatenate([y0, y1, t_pred, eps], axis=1)

    def l2_penalty(self):
        """Computes L2 regularization over outcome-head kernels.

        Returns:
            Scalar L2 penalty value.
        """
        kernels = [
            self.y0_h1.kernel[...],
            self.y0_h2.kernel[...],
            self.y0_out.kernel[...],
            self.y1_h1.kernel[...],
            self.y1_h2.kernel[...],
            self.y1_out.kernel[...],
        ]
        return self.reg_l2 * sum(jnp.sum(k**2) for k in kernels)


def _make_train_step(loss_fn):
    """Returns a jit-compiled train step for a given loss function.

    Args:
        loss_fn: Callable(concat_true, concat_pred) -> scalar.

    Returns:
        Compiled train step function.
    """

    @nnx.jit
    def train_step(model, optimizer, X_batch, y_batch):
        def _loss(model):
            preds = model(X_batch)
            return loss_fn(y_batch, preds) + model.l2_penalty()

        loss_val, grads = nnx.value_and_grad(_loss)(model)
        optimizer.update(model, grads)
        return loss_val

    return train_step


def _make_val_step(loss_fn):
    """Returns a JIT-compiled validation loss function.

    Computes loss on the full validation set in one JIT call.
    Since IHDP is small (~150 samples), this avoids Python-loop overhead.
    """

    @nnx.jit
    def val_step(model, X_val, y_val):
        preds = model(X_val)
        return loss_fn(y_val, preds) + model.l2_penalty()

    return val_step


def _run_training_loop(
    model,
    optimizer,
    train_step_fn,
    val_step_fn,
    X_train,
    y_train,
    X_val,
    y_val,
    epochs,
    batch_size,
    early_stop_patience,
    verbose,
    phase_name,
    seed,
):
    """Generic training loop with early stopping.

    Args:
        model: DragonNetModule instance (mutated in-place).
        optimizer: optax optimizer wrapped with nnx.Optimizer.
        train_step_fn: Compiled train step function.
        val_step_fn: JIT-compiled validation loss function.
        X_train: Training features (JAX array).
        y_train: Training targets (JAX array).
        X_val: Validation features (JAX array).
        y_val: Validation targets (JAX array).
        epochs: Maximum number of epochs.
        batch_size: Mini-batch size.
        early_stop_patience: Stop if val_loss does not improve for this many epochs.
        verbose: Whether to print epoch summaries.
        phase_name: Label printed in verbose output.
        seed: Random seed for shuffling.

    Returns:
        None; model and optimizer are updated in-place.

    Raises:
        FloatingPointError: If the validation loss is not finite.
    """
    best_val_loss = float("inf")
    no_improve = 0
    n_train = X_train.shape[0]
    rng = np.random.default_rng(seed)

    # Clamp batch size to the number of training examples so that we never
    # silently run zero training steps on small datasets.
    effective_batch_size = min(batch_size, n_train)

    # Drop incomplete last batch to avoid JIT shape polymorphism.
    n_full = (n_train // effective_batch_size) * effective_batch_size

    for epoch in range(epochs):
        idx = rng.permutation(n_train)
        X_shuf, y_shuf = X_train[idx], y_train[idx]

        for start in range(0, n_full, effective_batch_size):
            xb = X_shuf[start : start + effective_batch_size]
            yb = y_shuf[start : start + effective_batch_size]
            train_step_fn(model, optimizer, xb, yb)

        val_loss = float(val_step_fn(model, X_val, y_val))
        if not np.isfinite(val_loss):
            raise FloatingPointError(
                f"DragonNet training diverged: non-finite validation loss at {phase_name} "
                f"epoch {epoch + 1}. Check the data for missing values, scale X and y, "
                "or use a lower learning rate."
            )

        if verbose:
            print(f"[{phase_name}] epoch {epoch + 1}/{epochs}  val_loss={val_loss:.6f}")

        if val_loss < best_val_loss - 1e-8:
            best_val_loss = val_loss
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= early_stop_patience:
            if verbose:
                print(f"[{phase_name}] early stopping at epoch {epoch + 1}")
            break


@shim_arg_order
class DragonNet:
    """JAX/flax.nnx DragonNet for treatment effect estimation.

    Ports the TF DragonNet to JAX using flax.nnx, exposing an identical
    sklearn-style API. Two-phase training: Adam warm-up followed by SGD
    with Nesterov momentum.

    Args:
        neurons_per_layer: Width of shared representation layers.
        targeted_reg: Whether to apply targeted regularization.
        ratio: Weight for the targeted regularization loss component.
        val_split: Fraction of training data reserved for validation.
        batch_size: Mini-batch size.
        epochs: Maximum SGD epochs.
        learning_rate: SGD learning rate.
        momentum: SGD Nesterov momentum.
        reg_l2: L2 regularization coefficient for outcome-head kernels.
        use_adam: Whether to run an Adam warm-up phase before SGD.
        adam_epochs: Maximum Adam epochs.
        adam_learning_rate: Adam learning rate.
        loss_func: Base loss function; defaults to dragonnet_loss_binarycross.
        verbose: Whether to print epoch summaries.
        seed: Random seed for parameter initialization and data shuffling.

    Note:
        Unlike the TensorFlow backend, this JAX implementation does not
        currently use ``ReduceLROnPlateau`` or ``TerminateOnNaN`` callbacks.
        ``fit`` raises a ``FloatingPointError`` if the validation loss is not
        finite, for example because ``y`` has large values and is not scaled.
    """

    def __init__(
        self,
        neurons_per_layer=200,
        targeted_reg=True,
        ratio=1.0,
        val_split=0.2,
        batch_size=64,
        epochs=100,
        learning_rate=1e-5,
        momentum=0.9,
        reg_l2=0.01,
        use_adam=True,
        adam_epochs=30,
        adam_learning_rate=1e-3,
        loss_func=dragonnet_loss_binarycross,
        verbose=True,
        seed=0,
    ):
        self.neurons_per_layer = neurons_per_layer
        self.targeted_reg = targeted_reg
        self.ratio = ratio
        self.val_split = val_split
        self.batch_size = batch_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.reg_l2 = reg_l2
        self.use_adam = use_adam
        self.adam_epochs = adam_epochs
        self.adam_learning_rate = adam_learning_rate
        self.loss_func = loss_func
        self.verbose = verbose
        self.seed = seed
        self._model = None

    def _build_model(self, input_dim):
        rngs = nnx.Rngs(self.seed)
        return DragonNetModule(
            input_dim=input_dim,
            neurons_per_layer=self.neurons_per_layer,
            reg_l2=self.reg_l2,
            rngs=rngs,
        )

    def fit(self, X, treatment, y, p=None):
        """Fits the DragonNet model.

        Args:
            X: Feature matrix of shape (n, p). Accepts np.ndarray or pd.DataFrame.
            treatment: Binary treatment vector of shape (n,).
            y: Outcome vector of shape (n,).
            p: Ignored (kept for API compatibility with meta-learners).

        Raises:
            ValueError: If treatment has values other than 0 and 1.
        """
        X, treatment, y = convert_pd_to_np(X, treatment, y)
        validate_binary(treatment, "treatment")
        targets = np.hstack((y.reshape(-1, 1), treatment.reshape(-1, 1))).astype(
            np.float32
        )
        X = X.astype(np.float32)

        X_train, X_val, y_train, y_val = train_test_split(
            X, targets, test_size=self.val_split, random_state=self.seed
        )

        # Pre-convert to JAX arrays once to avoid per-batch jnp.array() overhead.
        X_train = jnp.array(X_train)
        y_train = jnp.array(y_train)
        X_val = jnp.array(X_val)
        y_val = jnp.array(y_val)

        self._model = self._build_model(X.shape[1])

        loss_fn = (
            make_tarreg_loss(ratio=self.ratio, dragonnet_loss=self.loss_func)
            if self.targeted_reg
            else self.loss_func
        )
        train_step_fn = _make_train_step(loss_fn)
        val_step_fn = _make_val_step(loss_fn)  # compile once, reuse across phases

        if self.use_adam:
            adam_tx = optax.adam(self.adam_learning_rate)
            adam_opt = nnx.Optimizer(self._model, adam_tx, wrt=nnx.Param)
            _run_training_loop(
                model=self._model,
                optimizer=adam_opt,
                train_step_fn=train_step_fn,
                val_step_fn=val_step_fn,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                epochs=self.adam_epochs,
                batch_size=self.batch_size,
                early_stop_patience=2,
                verbose=self.verbose,
                phase_name="Adam",
                seed=self.seed,
            )

        sgd_tx = optax.sgd(self.learning_rate, momentum=self.momentum, nesterov=True)
        sgd_opt = nnx.Optimizer(self._model, sgd_tx, wrt=nnx.Param)
        _run_training_loop(
            model=self._model,
            optimizer=sgd_opt,
            train_step_fn=train_step_fn,
            val_step_fn=val_step_fn,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            epochs=self.epochs,
            batch_size=self.batch_size,
            early_stop_patience=40,
            verbose=self.verbose,
            phase_name="SGD",
            seed=self.seed,
        )

    def predict(self, X, treatment=None, y=None, p=None):
        """Runs forward pass on fitted DragonNet.

        Args:
            X: Feature matrix of shape (n, p).
            treatment: Ignored (API compatibility).
            y: Ignored (API compatibility).
            p: Ignored (API compatibility).

        Returns:
            np.ndarray of shape (n, 4): columns are (y0, y1, propensity, epsilon).
        """
        if self._model is None:
            raise RuntimeError("Call fit() before predict().")
        X = np.asarray(X, dtype=np.float32)
        return np.array(self._model(jnp.array(X)))

    def predict_propensity(self, X):
        """Predicts individual propensity scores.

        Args:
            X: Feature matrix of shape (n, p).

        Returns:
            np.ndarray of shape (n,) with propensity scores.
        """
        return self.predict(X)[:, 2]

    def predict_tau(self, X):
        """Predicts individual treatment effects (ITE).

        Args:
            X: Feature matrix of shape (n, p).

        Returns:
            np.ndarray of shape (n, 1) with treatment effect estimates.
        """
        preds = self.predict(X)
        return (preds[:, 1] - preds[:, 0]).reshape(-1, 1)

    def fit_predict(self, X, treatment, y, p=None, return_components=False):
        """Fits the model and returns treatment effect estimates.

        Args:
            X: Feature matrix of shape (n, p).
            treatment: Binary treatment vector of shape (n,).
            y: Outcome vector of shape (n,).
            p: Ignored (API compatibility).
            return_components: Whether to return all model outputs instead of the
                treatment effect.

        Returns:
            np.ndarray of shape (n, 1) with treatment effect estimates, or of shape
            (n, 4) with y0, y1, propensity and epsilon if return_components=True.
        """
        self.fit(X, treatment, y)
        if return_components:
            return self.predict(X)
        return self.predict_tau(X)

    def save(self, path):
        """Saves model parameters to an orbax checkpoint directory.

        Args:
            path: Directory path where the checkpoint will be written. An earlier
                checkpoint there is replaced, with all files in its directory.

        Raises:
            RuntimeError: if the model is not fitted.
            ValueError: if the directory has files but no checkpoint, because the
                files would be deleted.
        """
        import orbax.checkpoint as ocp

        if self._model is None:
            raise RuntimeError("Call fit() before save().")
        path = os.path.abspath(str(path))
        # force=True deletes the whole directory first, so allow it for checkpoints only.
        if (
            os.path.isdir(path)
            and os.listdir(path)
            and not os.path.exists(os.path.join(path, "_METADATA"))
        ):
            raise ValueError(
                f"{path!r} has files that are not a checkpoint and would be deleted. "
                "Please save to a new or empty directory."
            )
        state = nnx.state(self._model)
        checkpointer = ocp.StandardCheckpointer()
        checkpointer.save(path, state, force=True)
        checkpointer.wait_until_finished()

        # Persist architecture metadata so load() can reconstruct the model.
        config = {
            "input_dim": int(self._model.repr1.in_features),
            "neurons_per_layer": int(self.neurons_per_layer),
            "reg_l2": float(self.reg_l2),
        }
        with open(os.path.join(path, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

    def load(self, path, input_dim=None):
        """Restores model parameters from an orbax checkpoint.

        Args:
            path: Directory path of a previously saved checkpoint.
            input_dim: Deprecated. Architecture metadata is read from the
                checkpoint's config.json.
        """
        import orbax.checkpoint as ocp

        path = os.path.abspath(str(path))
        config_path = os.path.join(path, "config.json")
        if os.path.exists(config_path):
            with open(config_path, encoding="utf-8") as f:
                config = json.load(f)
        elif input_dim is not None:
            # Backward compatibility with old checkpoints that lack config.json.
            config = {
                "input_dim": input_dim,
                "neurons_per_layer": self.neurons_per_layer,
                "reg_l2": self.reg_l2,
            }
        else:
            raise ValueError(
                f"Checkpoint at {path!r} does not contain config.json and "
                "input_dim was not provided."
            )

        self.neurons_per_layer = config["neurons_per_layer"]
        self.reg_l2 = config["reg_l2"]
        self._model = self._build_model(config["input_dim"])
        state = nnx.state(self._model)
        checkpointer = ocp.StandardCheckpointer()
        restored = checkpointer.restore(path, state)
        nnx.update(self._model, restored)
