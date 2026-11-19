"""Train a Bitseq DB GFlowNet with gradient accumulation over transitions.

This variant avoids materializing model activations for the entire effective
batch at once. Instead, it slices transition data into minibatches along the
effective batch dimension (roughly num_envs * n // k), accumulates gradients,
and applies one optimizer step per training iteration.
"""

from __future__ import annotations

import argparse
import functools
import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import chex
import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from jax_tqdm import loop_tqdm
import numpy as np
import gfnx
from gfnx.networks.reward_models import EqxTransformerRewardModel

DNA_ALPHABET = ("A", "C", "G", "T")


def tokens_to_dna(tokens: jax.Array) -> list[str]:
    tokens_np = jax.device_get(tokens)
    seqs: list[str] = []
    for row in tokens_np:
        seq = []
        for t in row:
            t = int(t)

            if t == 4:   # EOS
                break

            seq.append(DNA_ALPHABET[t])

        seqs.append("".join(seq))
    return seqs


class SeiProxyRewardModule(gfnx.base.BaseRewardModule[gfnx.BitseqEnvState, gfnx.BitseqEnvParams]):
    """Reward from trained JAX SEI proxy checkpoint."""

    def __init__(
        self,
        proxy_dir: str = "/home/hmuhammad/flow/sei_proxy_jax_ckpt",
        reward_exponent: float = 1.0,
        min_reward: float = 1e-8,
    ):
        self.proxy_dir = Path(proxy_dir)
        self.reward_exponent = float(reward_exponent)
        self.min_reward = float(min_reward)

    def init(self, rng_key: chex.PRNGKey, dummy_state: gfnx.BitseqEnvState):
        meta_path = self.proxy_dir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Proxy metadata not found: {meta_path}")

        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        model_cfg = meta["model"]

        model = EqxTransformerRewardModel(
            encoder_params={
                "vocab_size": model_cfg["vocab_size"],
                "max_length": model_cfg["max_length"],
                "embedding_size": model_cfg["embedding_size"],
                "hidden_size": model_cfg["hidden_size"],
                "intermediate_size": model_cfg["intermediate_size"],
                "num_layers": model_cfg["num_layers"],
                "num_heads": model_cfg["num_heads"],
                "dropout_rate": model_cfg["dropout_rate"],
                "attention_dropout_rate": model_cfg["attention_dropout_rate"],
                "pad_id": model_cfg["pad_id"],
            },
            output_dim=model_cfg["output_dim"],
            offset=model_cfg.get("offset", 0.0),
            key=rng_key,
        )

        eqx_path = self.proxy_dir / "model.eqx"
        pkl_path = self.proxy_dir / "model.pkl"
        if eqx_path.exists():
            model = eqx.tree_deserialise_leaves(eqx_path, model)
        elif pkl_path.exists():
            with pkl_path.open("rb") as f:
                model = pickle.load(f)
        else:
            raise FileNotFoundError(
                f"Could not find proxy weights. Expected one of: {eqx_path} or {pkl_path}"
            )

        model_params, model_static = eqx.partition(model, eqx.is_array)
        self.model_static = model_static
        self.offset = getattr(model, "offset", 0.0)
        return {"model_params": model_params}

    def reward(self, state: gfnx.BitseqEnvState, env_params: gfnx.BitseqEnvParams) -> jax.Array:
        model = eqx.combine(env_params.reward_params["model_params"], self.model_static)
        pred = jax.vmap(lambda x: model(x, enable_dropout=False, key=None))(state.tokens).squeeze(-1)
        reward = jnp.clip(pred + self.offset, a_min=self.min_reward)
        if self.reward_exponent != 1.0:
            reward = jnp.exp(self.reward_exponent * reward)
           # reward = jnp.power(reward, self.reward_exponent)
        return reward

    def log_reward(self, state: gfnx.BitseqEnvState, env_params: gfnx.BitseqEnvParams) -> jax.Array:
        return jnp.log(self.reward(state, env_params))


class TransformerPolicy(eqx.Module):
    encoder: gfnx.networks.Encoder
    forward_pooler: eqx.nn.Linear
    backward_pooler: eqx.nn.Linear
    flow_pooler: eqx.nn.Linear
    train_backward_policy: bool
    n_fwd_actions: int
    n_bwd_actions: int
    env_max_length: int

    def __init__(
        self,
        *,
        n_fwd_actions: int,
        n_bwd_actions: int,
        env_max_length: int,
        train_backward_policy: bool,
        vocab_size: int,
        hidden_size: int,
        intermediate_size: int,
        embedding_size: int,
        num_layers: int,
        num_heads: int,
        dropout: float,
        attention_dropout: float,
        key: chex.PRNGKey,
    ):
        self.train_backward_policy = train_backward_policy
        self.n_fwd_actions = n_fwd_actions
        self.n_bwd_actions = n_bwd_actions
        self.env_max_length = env_max_length

        encoder_key, pooler_key = jax.random.split(key)
        self.encoder = gfnx.networks.Encoder(
            vocab_size=vocab_size,
            max_length=env_max_length + 1,
            pad_id=-1,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            embedding_size=embedding_size,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout_rate=dropout,
            attention_dropout_rate=attention_dropout,
            key=encoder_key,
        )
        self.forward_pooler = eqx.nn.Linear(
            in_features=hidden_size,
            out_features=self.n_fwd_actions // self.env_max_length,
            key=pooler_key,
        )
        self.backward_pooler = eqx.nn.Linear(
            in_features=hidden_size,
            out_features=self.n_bwd_actions // self.env_max_length,
            key=pooler_key,
        )
        self.flow_pooler = eqx.nn.Linear(in_features=hidden_size, out_features=1, key=pooler_key)

    def __call__(
        self,
        obs_ids: jax.Array,
        *,
        enable_dropout: bool = False,
        key: chex.PRNGKey | None = None,
    ):
        pos_ids = jnp.arange(obs_ids.shape[0])
        encoded = self.encoder(obs_ids, pos_ids, enable_dropout=enable_dropout, key=key)["layers_out"][-1]
        forward_logits = jnp.ravel(jax.vmap(self.forward_pooler)(encoded[1:]))
        log_flow = self.flow_pooler(encoded[0]).squeeze(-1)

        if self.train_backward_policy:
            backward_logits = jnp.ravel(jax.vmap(self.backward_pooler)(encoded[1:]))
        else:
            backward_logits = jnp.zeros((self.n_bwd_actions,), dtype=jnp.float32)

        return {"forward_logits": forward_logits, "log_flow": log_flow, "backward_logits": backward_logits}


class TrainState(NamedTuple):
    rng_key: chex.PRNGKey
    env: gfnx.BitseqEnvironment
    env_params: gfnx.BitseqEnvParams
    model: TransformerPolicy
    optimizer: optax.GradientTransformation
    opt_state: optax.OptState
    exploration_schedule: optax.Schedule
    num_envs: int
    effective_minibatch_size: int


@dataclass(frozen=True)
class HParams:
    promoter_bp: int = 1024
    k: int = 2
    proxy_dir: str = "/home/hmuhammad/flow/sei_proxy_jax_ckpt"
    reward_exponent: float = 1.0
    min_reward: float = 1e-8
    num_envs: int = 1
    num_train_steps: int = 5_000
    learning_rate: float = 2e-4
    weight_decay: float = 1e-6
    start_eps: float = 0.1
    end_eps: float = 0.01
    exploration_steps: int = 10_000
    train_backward: bool = False
    seed: int = 0
    effective_minibatch_size: int = 128
    hidden_size: int = 32
    embedding_size: int = 32
    intermediate_size: int = 32
    num_layers: int = 2
    num_heads: int = 4
    dropout: float = 0.1
    attention_dropout: float = 0.1


def make_env(hp: HParams) -> tuple[gfnx.BitseqEnvironment, gfnx.BitseqEnvParams]:
    n = hp.promoter_bp * hp.k
    reward_module = SeiProxyRewardModule(
        proxy_dir=hp.proxy_dir,
        reward_exponent=hp.reward_exponent,
        min_reward=hp.min_reward,
    )
    env = gfnx.BitseqEnvironment(reward_module, n=n, k=hp.k)
    env_params = env.init(jax.random.PRNGKey(hp.seed + 1))
    return env, env_params


@eqx.filter_jit
def train_step(step_idx: int, ts: TrainState) -> TrainState:
    rng_key, rollout_key, grad_loop_key = jax.random.split(ts.rng_key, 3)
    cur_eps = ts.exploration_schedule(step_idx)

    model_params, model_static = eqx.partition(ts.model, eqx.is_array)

    def fwd_policy_fn(rng_key: chex.PRNGKey, env_obs: gfnx.TObs, policy_params):
        rng_key, explore_key = jax.random.split(rng_key)
        policy = eqx.combine(policy_params, model_static)
        keys = jax.random.split(rng_key, env_obs.shape[0])
        outs = jax.vmap(lambda obs, k: policy(obs, enable_dropout=True, key=k), in_axes=(0, 0))(env_obs, keys)
        explore_mask = jax.random.bernoulli(explore_key, cur_eps, (env_obs.shape[0],))
        forward_logits = jnp.where(explore_mask[..., None], 0.0, outs["forward_logits"])
        return forward_logits, outs

    traj, log_info = gfnx.utils.forward_rollout(
        rng_key=rollout_key,
        num_envs=ts.num_envs,
        policy_fn=fwd_policy_fn,
        policy_params=model_params,
        env=ts.env,
        env_params=ts.env_params,
    )
    transitions = gfnx.utils.split_traj_to_transitions(traj)
    bwd_actions = ts.env.get_backward_action(
        transitions.state, transitions.action, transitions.next_state, ts.env_params
    )

    eff_batch = transitions.obs.shape[0]
    mb_size = ts.effective_minibatch_size
    num_mb = (eff_batch + mb_size - 1) // mb_size

    def slice_minibatch(data_tree, idx):
        start = idx * mb_size
        mb_indices = start + jnp.arange(mb_size)
        valid = mb_indices < eff_batch
        safe_indices = jnp.minimum(mb_indices, eff_batch - 1)
        batch_tree = jax.tree_util.tree_map(lambda x: x[safe_indices], data_tree)
        return batch_tree, valid

    def minibatch_loss_sum(model_p, mb_transitions, mb_bwd_actions, valid, mb_key):
        model = eqx.combine(model_p, model_static)
        mb_batch = mb_transitions.obs.shape[0]

        sample_keys = jax.random.split(mb_key, mb_batch)
        outs = jax.vmap(lambda x, k: model(x, enable_dropout=True, key=k), in_axes=(0, 0))(
            mb_transitions.obs,
            sample_keys,
        )
        fwd_logits = outs["forward_logits"]
        invalid = ts.env.get_invalid_mask(mb_transitions.state, ts.env_params)
        masked = gfnx.utils.mask_logits(fwd_logits, invalid)
        logp_all = jax.nn.log_softmax(masked, axis=-1)
        fwd_logp = jnp.take_along_axis(logp_all, mb_transitions.action[:, None], axis=-1).squeeze(-1)
        log_flow = outs["log_flow"]

        next_outs = jax.vmap(model, in_axes=(0,))(mb_transitions.next_obs)
        bwd_logits = next_outs["backward_logits"]
        bwd_invalid = ts.env.get_invalid_backward_mask(mb_transitions.next_state, ts.env_params)
        bwd_masked = gfnx.utils.mask_logits(bwd_logits, bwd_invalid)
        bwd_logp_all = jax.nn.log_softmax(bwd_masked, axis=-1)
        bwd_logp = jnp.take_along_axis(bwd_logp_all, mb_bwd_actions[:, None], axis=-1).squeeze(-1)
        next_log_flow = next_outs["log_flow"]

        target = jnp.where(
            mb_transitions.done,
            bwd_logp + mb_transitions.log_gfn_reward,
            bwd_logp + next_log_flow,
        )
        combined_pad = jnp.logical_or(mb_transitions.pad, jnp.logical_not(valid))

        lhs = jnp.where(combined_pad, 0.0, fwd_logp + log_flow)
        rhs = jnp.where(combined_pad, 0.0, target)
        loss_sum = optax.l2_loss(lhs, rhs).sum()
        denom = jnp.logical_not(combined_pad).sum()
        return loss_sum, denom

    grad_accum0 = jax.tree_util.tree_map(jnp.zeros_like, model_params)

    def scan_body(carry, mb_idx):
        grad_accum, loss_sum_accum, denom_accum = carry
        mb_transitions, valid = slice_minibatch(transitions, mb_idx)
        mb_bwd_actions, _ = slice_minibatch(bwd_actions, mb_idx)
        mb_key = jax.random.fold_in(grad_loop_key, mb_idx)

        (mb_loss_sum, mb_denom), mb_grads = eqx.filter_value_and_grad(
            minibatch_loss_sum, has_aux=True
        )(model_params, mb_transitions, mb_bwd_actions, valid, mb_key)

        grad_accum = jax.tree_util.tree_map(lambda g, dg: g + dg, grad_accum, mb_grads)
        loss_sum_accum = loss_sum_accum + mb_loss_sum
        denom_accum = denom_accum + mb_denom
        return (grad_accum, loss_sum_accum, denom_accum), None

    (grad_accum, loss_sum, denom), _ = jax.lax.scan(
        scan_body,
        (grad_accum0, jnp.array(0.0, dtype=jnp.float32), jnp.array(0, dtype=jnp.int32)),
        jnp.arange(num_mb),
    )

    denom_f = jnp.maximum(denom.astype(jnp.float32), 1.0)
    grads = jax.tree_util.tree_map(lambda g: g / denom_f, grad_accum)
    loss = loss_sum / denom_f

    updates, opt_state = ts.optimizer.update(grads, ts.opt_state, model_params)
    new_model_params = optax.apply_updates(model_params, updates)
    model = eqx.combine(new_model_params, model_static)

    jax.debug.print(
        "step={s} loss={l:.4f} mean_reward={r:.4f} max_reward={mr:.4f} eps={e:.4f} eff_batch={b} mb={m}",
        s=step_idx,
        l=loss,
        r=jnp.exp(log_info["log_gfn_reward"]).mean(),
        mr=jnp.exp(log_info["log_gfn_reward"]).max(),
        e=cur_eps,
        b=eff_batch,
        m=mb_size,
        ordered=True,
    )

    return ts._replace(rng_key=rng_key, model=model, opt_state=opt_state)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num-envs", type=int, default=1)
    p.add_argument("--num-train-steps", type=int, default=3000)
    p.add_argument("--effective-minibatch-size", type=int, default=128)
    p.add_argument("--tqdm-print-rate", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--promoter-bp", type=int, default=1024)
    p.add_argument("--proxy-dir", type=str, default="/home/hmuhammad/flow/sei_proxy_jax_ckpt")
    p.add_argument("--reward-exponent", type=float, default=5.0)
    p.add_argument("--min-reward", type=float, default=1e-8)
    args = p.parse_args()

    hp = HParams(
        num_envs=args.num_envs,
        num_train_steps=args.num_train_steps,
        seed=args.seed,
        promoter_bp=args.promoter_bp,
        proxy_dir=args.proxy_dir,
        reward_exponent=args.reward_exponent,
        min_reward=args.min_reward,
        effective_minibatch_size=args.effective_minibatch_size,
    )
    env, env_params = make_env(hp)

    rng = jax.random.PRNGKey(hp.seed)
    rng, net_key = jax.random.split(rng)

    model = TransformerPolicy(
        n_fwd_actions=env.action_space.n,
        n_bwd_actions=env.backward_action_space.n,
        env_max_length=env.max_length,
        train_backward_policy=hp.train_backward,
        vocab_size=env.ntoken,
        hidden_size=hp.hidden_size,
        embedding_size=hp.embedding_size,
        intermediate_size=hp.intermediate_size,
        num_layers=hp.num_layers,
        num_heads=hp.num_heads,
        dropout=hp.dropout,
        attention_dropout=hp.attention_dropout,
        key=net_key,
    )

    exploration_schedule = optax.linear_schedule(
        init_value=hp.start_eps,
        end_value=hp.end_eps,
        transition_steps=hp.exploration_steps,
    )
    optimizer = optax.adamw(learning_rate=hp.learning_rate, weight_decay=hp.weight_decay)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

    ts = TrainState(
        rng_key=rng,
        env=env,
        env_params=env_params,
        model=model,
        optimizer=optimizer,
        opt_state=opt_state,
        exploration_schedule=exploration_schedule,
        num_envs=hp.num_envs,
        effective_minibatch_size=hp.effective_minibatch_size,
    )

    ts_params, ts_static = eqx.partition(ts, eqx.is_array)

    @functools.partial(jax.jit, donate_argnums=(1,))
    @loop_tqdm(hp.num_train_steps, print_rate=args.tqdm_print_rate)
    def train_step_wrapper(idx: int, ts_params):
        ts_local = eqx.combine(ts_params, ts_static)
        ts_local = train_step(idx, ts_local)
        ts_params_new, _ = eqx.partition(ts_local, eqx.is_array)
        return ts_params_new

    ts_params = jax.lax.fori_loop(
        lower=0,
        upper=hp.num_train_steps,
        body_fun=train_step_wrapper,
        init_val=ts_params,
    )
    jax.block_until_ready(ts_params)
    #sampling code
    ts = eqx.combine(ts_params, ts_static)
    model_params, model_static = eqx.partition(ts.model, eqx.is_array)

    def greedy_policy_fn(rng_key, env_obs, policy_params):
        del rng_key
        policy = eqx.combine(policy_params, model_static)
        outs = jax.vmap(policy, in_axes=(0,))(env_obs)
        return outs["forward_logits"], outs

    rng, sample_key = jax.random.split(ts.rng_key)
    traj, _ = gfnx.utils.forward_rollout(
        rng_key=sample_key,
        num_envs=100,
        policy_fn=greedy_policy_fn,
        policy_params=model_params,
        env=ts.env,
        env_params=ts.env_params,
    )

    done = traj.done  # (B, T)
    terminal_indices = jnp.argmax(done, axis=1)
    def get_terminal(x):
        # x: (B, T) or (B, T, L)
        b = jnp.arange(x.shape[0])
        t = terminal_indices
        return x[b, t] if x.ndim == 2 else x[b, t, :]

    #terminal_states = jax.tree_util.tree_map(get_terminal, traj.state)
    terminal_states = jax.tree_util.tree_map(lambda x: x[:, -1], traj.state)



    # done = traj.done
    # terminal_indices = jnp.argmax(done, axis=0)

    # def get_terminal(x):
    #     print("x.shape:", x.shape)
    #     return x[terminal_indices, jnp.arange(x.shape[1])]

    # terminal_states = jax.tree_util.tree_map(get_terminal, traj.state)
    tokens_np = jax.device_get(terminal_states.tokens)  # (B, L)
    np.save("generated_tokens_3000.npy", tokens_np)
    print("Saved to generated_tokens.npy with shape:", tokens_np.shape)
    print("terminal_states.tokens.shape:", terminal_states.tokens.shape)
    print("min:", terminal_states.tokens.min())
    print("max:", terminal_states.tokens.max())
    print("traj.state.tokens shape:", traj.state.tokens.shape)
    print("done shape:", done.shape)
    #print("terminal_indices:", terminal_indices)
    seqs = tokens_to_dna(terminal_states.tokens)
    print("Sampled sequences (first 3):")
    for s in seqs[:3]:
        print(s)


if __name__ == "__main__":
    main()
