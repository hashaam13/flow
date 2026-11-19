"""Train a GFlowNet to generate 1024bp promoters with BitseqEnvironment.

This is adapted from `gfnx/baselines/db_bitseq.py`, but configured for DNA:
- promoter length: 1024 bp
- k=2 bits per base (4 symbols), so n=2048 bits and max_length = n/k = 1024

You provide the reward via a reward module; we leave the SEI integration as a stub.

Usage:
  python train_promoter_db_bitseq.py --num-train-steps 20000 --num-envs 64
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

import gfnx
from gfnx.networks.reward_models import EqxTransformerRewardModel

DNA_ALPHABET = ("A", "C", "G", "T")  # token ids 0..3



def tokens_to_dna(tokens: jax.Array) -> list[str]:
    """Convert a batch of Bitseq tokens to DNA strings.

    tokens: int32 array [B, 1024] with values in {0,1,2,3} (no PAD when terminal)
    """
    tokens_np = jax.device_get(tokens)
    seqs: list[str] = []
    for row in tokens_np:
        seqs.append("".join(DNA_ALPHABET[int(t)] for t in row))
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
            reward = jnp.power(reward, self.reward_exponent)
        return reward

    def log_reward(self, state: gfnx.BitseqEnvState, env_params: gfnx.BitseqEnvParams) -> jax.Array:
        return jnp.log(self.reward(state, env_params))


class TransformerPolicy(eqx.Module):
    """A small transformer policy producing forward logits + log-flow + backward logits."""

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
            max_length=env_max_length + 1,  # +1 for BOS
            pad_id=-1,  # Bitseq env uses PAD token id in-range; we don't mask padding here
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
        obs_ids: jax.Array,  # [seq_len]
        *,
        enable_dropout: bool = False,
        key: chex.PRNGKey | None = None,
    ):
        pos_ids = jnp.arange(obs_ids.shape[0])
        encoded = self.encoder(obs_ids, pos_ids, enable_dropout=enable_dropout, key=key)["layers_out"][
            -1
        ]  # [seq_len, hidden]

        forward_logits = jnp.ravel(jax.vmap(self.forward_pooler)(encoded[1:]))
        log_flow = self.flow_pooler(encoded[0]).squeeze(-1)

        if self.train_backward_policy:
            backward_logits = jnp.ravel(jax.vmap(self.backward_pooler)(encoded[1:]))
        else:
            backward_logits = jnp.zeros((self.n_bwd_actions,), dtype=jnp.float32)

        print("forward_logits.shape",forward_logits.shape, "log_flow.shape", log_flow.shape, "backward_logits.shape", backward_logits.shape)

        return {"forward_logits": forward_logits, "log_flow": log_flow, "backward_logits": backward_logits}


# class ConvResBlock(eqx.Module):
#     conv: eqx.nn.Conv1d
#     norm: eqx.nn.GroupNorm

#     def __init__(self, channels, dilation, *, key):
#         k1, k2 = jax.random.split(key)
#         self.conv = eqx.nn.Conv1d(
#             in_channels=channels,
#             out_channels=channels,
#             kernel_size=9,
#             padding=dilation * 4,
#             dilation=dilation,
#             key=k1,
#         )
#         self.norm = eqx.nn.GroupNorm(1, channels)

#     def __call__(self, x):
#         h = self.norm(x)
#         h = h * jax.nn.sigmoid(h)  # swish
#         h = self.conv(h)
#         h = h * jax.nn.sigmoid(h)
#         return x + h


# # ---------------------------
# # Conv Policy Network
# # ---------------------------

# class ConvPolicy(eqx.Module):
#     embedding: eqx.nn.Embedding
#     conv_in: eqx.nn.Conv1d
#     blocks: list

#     forward_head: eqx.nn.Conv1d
#     backward_head: eqx.nn.Conv1d
#     flow_linear: eqx.nn.Linear

#     train_backward_policy: bool
#     n_fwd_actions: int
#     n_bwd_actions: int
#     env_max_length: int
#     vocab_size: int

#     def __init__(
#         self,
#         *,
#         n_fwd_actions,
#         n_bwd_actions,
#         env_max_length,
#         vocab_size,
#         train_backward_policy,
#         hidden_size=128,
#         num_blocks=20,
#         key
#     ):
#         keys = jax.random.split(key, num_blocks + 10)

#         self.train_backward_policy = train_backward_policy
#         self.n_fwd_actions = n_fwd_actions
#         self.n_bwd_actions = n_bwd_actions
#         self.env_max_length = env_max_length
#         self.vocab_size = vocab_size

#         # ✅ embedding (important)
#         self.embedding = eqx.nn.Embedding(
#             num_embeddings=vocab_size,
#             embedding_size=hidden_size,
#             key=keys[0],
#         )

#         self.conv_in = eqx.nn.Conv1d(
#             in_channels=hidden_size,
#             out_channels=hidden_size,
#             kernel_size=9,
#             padding=4,
#             key=keys[1],
#         )

#         dilations = [1, 1, 2, 4, 8, 16, 32, 64] * 3
#         self.blocks = [
#             ConvResBlock(hidden_size, d, key=keys[i+2])
#             for i, d in enumerate(dilations[:num_blocks])
#         ]

#         self.forward_head = eqx.nn.Conv1d(
#             hidden_size,
#             n_fwd_actions // env_max_length,
#             kernel_size=1,
#             key=keys[-3],
#         )

#         self.backward_head = eqx.nn.Conv1d(
#             hidden_size,
#             n_bwd_actions // env_max_length,
#             kernel_size=1,
#             key=keys[-2],
#         )

#         self.flow_linear = eqx.nn.Linear(hidden_size, 1, key=keys[-1])

#     def __call__(
#     self,
#     obs_ids,
#     *,
#     enable_dropout: bool = False,
#     key=None,
#     ):
#         # [L] → [L, hidden]
#         # x = self.embedding(obs_ids)
#         print("obs_ids.shape",obs_ids.shape)
#         x = jax.vmap(self.embedding)(obs_ids[1:])
#         print("x.shape",x.shape)
#         # → [C, L]
#         h = jnp.transpose(x, (1, 0))
#         print("h.shape",h.shape)
#         h = self.conv_in(h)
#         h = h * jax.nn.sigmoid(h)
#         print("h.shape",h.shape)
#         for block in self.blocks:
#             h = block(h)
#             print("h.shape",h.shape)
#         # Forward logits
#         f_logits = self.forward_head(h)  # [4, L]
#         print("f_logits.shape",f_logits.shape)
#         f_logits = jnp.ravel(jnp.transpose(f_logits, (1, 0)))  # [4096]
#         print("f_logits.shape",f_logits.shape)
#         # Backward logits
#         if self.train_backward_policy:
#             b_logits = self.backward_head(h)
#             b_logits = jnp.ravel(jnp.transpose(b_logits, (1, 0)))
#         else:
#             b_logits = jnp.zeros((self.n_bwd_actions,), dtype=jnp.float32)

#         # Flow (match transformer better)
#         # log_flow = self.flow_linear(h[:, 0]).squeeze(-1)
#         pooled = jnp.mean(h, axis=1)
#         log_flow = self.flow_linear(pooled).squeeze(-1)

#         return {
#             "forward_logits": f_logits,
#             "log_flow": log_flow,
#             "backward_logits": b_logits,
#         }

class TrainState(NamedTuple):
    rng_key: chex.PRNGKey
    env: gfnx.BitseqEnvironment
    env_params: gfnx.BitseqEnvParams
    model: TransformerPolicy
    optimizer: optax.GradientTransformation
    opt_state: optax.OptState
    exploration_schedule: optax.Schedule
    num_envs: int


@dataclass(frozen=True)
class HParams:
    # Environment
    promoter_bp: int = 1024
    k: int = 2
    proxy_dir: str = "/home/hmuhammad/flow/sei_proxy_jax_ckpt"
    reward_exponent: float = 1.0
    min_reward: float = 1e-8
    # Training
    num_envs: int = 2
    num_train_steps: int = 20_000
    learning_rate: float = 2e-4
    weight_decay: float = 1e-6
    start_eps: float = 0.1
    end_eps: float = 0.01
    exploration_steps: int = 10_000
    train_backward: bool = False
    seed: int = 0
    # Network
    hidden_size: int = 32
    embedding_size: int = 32
    intermediate_size: int = 32
    num_layers: int = 2
    num_heads: int = 4
    dropout: float = 0.1
    attention_dropout: float = 0.1


def make_env(hp: HParams) -> tuple[gfnx.BitseqEnvironment, gfnx.BitseqEnvParams]:
    n = hp.promoter_bp * hp.k  # 2048 for 1024bp, k=2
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
    rng_key, rollout_key = jax.random.split(ts.rng_key)
    cur_eps = ts.exploration_schedule(step_idx)

    model_params, model_static = eqx.partition(ts.model, eqx.is_array)

    def fwd_policy_fn(rng_key: chex.PRNGKey, env_obs: gfnx.TObs, policy_params):
        rng_key, explore_key = jax.random.split(rng_key)
        policy = eqx.combine(policy_params, model_static)
        keys = jax.random.split(rng_key, env_obs.shape[0])
        outs = jax.vmap(lambda obs, k: policy(obs, enable_dropout=True, key=k), in_axes=(0, 0))(
            env_obs, keys
        )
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

    def loss_fn(model: TransformerPolicy):
        batch_size = transitions.obs.shape[0]
        print("transitions.obs.shape",transitions.obs.shape)
        print("batch_size",batch_size)
        keys = jax.random.split(rng_key, batch_size)
        outs = jax.vmap(lambda x, k: model(x, enable_dropout=True, key=k), in_axes=(0, 0))(
            transitions.obs, keys
        )
        fwd_logits = outs["forward_logits"]
        invalid = ts.env.get_invalid_mask(transitions.state, ts.env_params)
        masked = gfnx.utils.mask_logits(fwd_logits, invalid)
        logp_all = jax.nn.log_softmax(masked, axis=-1)
        fwd_logp = jnp.take_along_axis(logp_all, transitions.action[:, None], axis=-1).squeeze(-1)
        log_flow = outs["log_flow"]

        next_outs = jax.vmap(model, in_axes=(0,))(transitions.next_obs)
        bwd_logits = next_outs["backward_logits"]
        bwd_invalid = ts.env.get_invalid_backward_mask(transitions.next_state, ts.env_params)
        bwd_masked = gfnx.utils.mask_logits(bwd_logits, bwd_invalid)
        bwd_logp_all = jax.nn.log_softmax(bwd_masked, axis=-1)
        bwd_logp = jnp.take_along_axis(bwd_logp_all, bwd_actions[:, None], axis=-1).squeeze(-1)
        next_log_flow = next_outs["log_flow"]

        target = jnp.where(
            transitions.done,
            bwd_logp + transitions.log_gfn_reward,
            bwd_logp + next_log_flow,
        )

        num_tr = jnp.logical_not(transitions.pad).sum()
        loss = optax.l2_loss(
            jnp.where(transitions.pad, 0.0, fwd_logp + log_flow),
            jnp.where(transitions.pad, 0.0, target),
        ).sum()
        return loss / num_tr

    loss, grads = eqx.filter_value_and_grad(loss_fn)(ts.model)
    updates, opt_state = ts.optimizer.update(grads, ts.opt_state, eqx.filter(ts.model, eqx.is_array))
    model = eqx.apply_updates(ts.model, updates)

    # Minimal logging without external deps
    jax.debug.print(
        "step={s} loss={l:.4f} mean_reward={r:.4f} eps={e:.4f}",
        s=step_idx,
        l=loss,
        r=jnp.exp(log_info["log_gfn_reward"]).mean(),
        e=cur_eps,
        ordered=True,
    )

    return ts._replace(rng_key=rng_key, model=model, opt_state=opt_state)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num-envs", type=int, default=3)
    p.add_argument("--num-train-steps", type=int, default=20_000)
    p.add_argument(
        "--tqdm-print-rate",
        type=int,
        default=20,
        help="jax_tqdm progress print rate (same role as db_bitseq logging.tqdm_print_rate).",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--promoter-bp", type=int, default=1024)
    p.add_argument("--proxy-dir", type=str, default="/home/hmuhammad/flow/sei_proxy_jax_ckpt")
    p.add_argument("--reward-exponent", type=float, default=1.0)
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
    print("env.action_space.n", env.action_space.n)
    print("env.backward_action_space.n", env.backward_action_space.n)
    print("env.max_length", env.max_length)
    print("env.ntoken", env.ntoken)
    print("hp.train_backward", hp.train_backward)
    print("net_key", net_key)

    # model = ConvPolicy(
    #     n_fwd_actions=env.action_space.n,
    #     n_bwd_actions=env.backward_action_space.n,
    #     env_max_length=env.max_length,
    #     vocab_size=env.ntoken,
    #     train_backward_policy=hp.train_backward,
    #     key=net_key,
    # )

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
    )

    ts_params, ts_static = eqx.partition(ts, eqx.is_array)

    @functools.partial(jax.jit, donate_argnums=(1,))
    @loop_tqdm(hp.num_train_steps, print_rate=args.tqdm_print_rate)
    def train_step_wrapper(idx: int, ts_params):
        ts = eqx.combine(ts_params, ts_static)
        ts = train_step(idx, ts)
        ts_params, _ = eqx.partition(ts, eqx.is_array)
        return ts_params

    ts_params = jax.lax.fori_loop(lower=0,upper=hp.num_train_steps,body_fun=train_step_wrapper,init_val=ts_params)
    
    
    
    jax.block_until_ready(ts_params)

    # Example sampling: one rollout then decode terminal sequences to DNA.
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
        num_envs=hp.num_envs,
        policy_fn=greedy_policy_fn,
        policy_params=model_params,
        env=ts.env,
        env_params=ts.env_params,
    )
    final_states = traj.state  # [T, B, ...] packed; last step contains terminal states
    done = traj.done  # [T, B]

    # For each trajectory, find when it finished
    terminal_indices = jnp.argmax(done, axis=0)  # [B]

    def get_terminal(x):
        return x[terminal_indices, jnp.arange(x.shape[1])]

    terminal_states = jax.tree_util.tree_map(get_terminal, traj.state)
    print(terminal_states.tokens[0])
    seqs = tokens_to_dna(terminal_states.tokens)
    print("Sampled sequences (first 3):")
    for s in seqs[:3]:
        print(s)


if __name__ == "__main__":
    main()

