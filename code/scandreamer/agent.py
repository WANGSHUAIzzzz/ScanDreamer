"""ScanDreamer agent; the loss follows DreamerV3 (MIT, see THIRD_PARTY_NOTICES.md)."""

import elements
import embodied.jax
import embodied.jax.nets as nn
import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np
import optax
from dreamerv3.agent import Agent, isimage, lambda_return, repl_loss, sample, sg

from scandreamer import imagination
from scandreamer.rewards import COST_MAX
from scandreamer.scan_map import COARSE, FINE
from simulator.reward import GOAL_RADIUS, GOAL_REWARD

f32 = jnp.float32
i32 = jnp.int32

MAP_KEYS = ("map_fine", "map_coarse", "cost_coarse", "cost_fine", "cost_fine_center", "map_meta",
            "reward_rest", "arrived")
CROP_FINE = 32
CROP_COARSE = 36
PLAN_STEP = 0.15
PLAN_POINTS = PLAN_STEP * np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]], np.float32)
WINIT = "trunc_normal_in"


def sample_patch(patch, center, res, xy, outside_zero=False):
    """Bilinear samples of patches (N, S, S, C) at points (N, ..., 2) of the take-off frame."""
    N, S, _, C = patch.shape
    index = (xy.reshape((N, -1, 2)) - center[:, None]) / res + S / 2 - 0.5
    low = jnp.floor(index)
    wi, wj = jnp.split(index - low, 2, -1)
    i, j = low[..., 0].astype(i32), low[..., 1].astype(i32)
    cells = patch.reshape((N, S * S, C))

    def read(i, j):
        index = jnp.clip(i, 0, S - 1) * S + jnp.clip(j, 0, S - 1)
        return jax.vmap(lambda x, k: x[k])(cells, index)

    out = ((1 - wi) * (1 - wj) * read(i, j) + (1 - wi) * wj * read(i, j + 1)
           + wi * (1 - wj) * read(i + 1, j) + wi * wj * read(i + 1, j + 1))
    if outside_zero:
        out = out * ((index >= -0.5) & (index <= S - 0.5)).all(-1, keepdims=True)
    return out.reshape((*xy.shape[:-1], C))


def crop_points(pose, size, res):
    """Points (N, size, size, 2) of a crop around a pose, heading up."""
    offset = (size / 2 - jnp.arange(size) - 0.5) * res
    ahead, left = jnp.meshgrid(offset, offset, indexing="ij")
    x, y, yaw = [v[:, None, None] for v in pose.T]
    cos, sin = jnp.cos(yaw), jnp.sin(yaw)
    return jnp.stack([x + cos * ahead - sin * left, y + sin * ahead + cos * left], -1)


def cost_at(maps, xy):
    """Cost-to-go at points (N, M, 2)."""
    return imagination.lookup_cost(maps["cost_fine"], maps["cost_fine_center"],
                                   maps["cost_coarse"], maps["map_meta"][:, 2:4], xy)


def plan_vector(maps, pose, altitude_error):
    """Cost-to-go, descent direction, detour, flown flag and altitude error at a pose."""
    meta, xy, yaw = maps["map_meta"], pose[:, :2], pose[:, 2]
    cost, east, west, north, south = cost_at(maps, xy[:, None] + PLAN_POINTS).T
    descent = jnp.stack([west - east, south - north], -1) / (2 * PLAN_STEP)
    descent = imagination.rotate(descent, -yaw)
    descent = descent / (jnp.sqrt((descent ** 2).sum(-1, keepdims=True)) + 1e-3)
    straight = jnp.maximum(jnp.linalg.norm(meta[:, 8:10] - xy, axis=-1), 0.5)
    detour = jnp.clip(cost / straight - 1.0, 0.0, 5.0)
    flown = sample_patch(maps["map_fine"][..., 2:3], meta[:, 0:2], FINE, xy)[:, 0]
    plan = [cost / 20, descent[:, 0], descent[:, 1], detour / 5, flown]
    if altitude_error is not None:
        plan.append(jnp.clip(altitude_error / 2, -1.0, 1.0))
    return jnp.stack(plan, -1)


class MapEncoder(nj.Module):
    """Map crops to the map feature."""

    units: int = 256

    def __call__(self, fine, coarse):
        outs = []
        for name, x in (("f", fine), ("c", coarse)):
            x = nn.cast(x)
            for i, depth in enumerate((32, 64, 128)):
                x = self.sub(f"{name}{i}", nn.Conv2D, depth, 4, 2, winit=WINIT)(x)
                x = nn.act("silu")(self.sub(f"{name}{i}norm", nn.Norm, "rms")(x))
            outs.append(x.reshape((len(x), -1)))
        x = self.sub("out", nn.Linear, self.units, winit=WINIT)(jnp.concatenate(outs, -1))
        return nn.act("silu")(self.sub("outnorm", nn.Norm, "rms")(x))


class MapDecoder(nj.Module):
    """Latent state to the logits of the fine map crop."""

    def __init__(self, cells):
        self.cells = cells

    def __call__(self, x):
        x = self.sub("mlp", nn.MLP, 2, 512, act="silu", norm="rms", winit=WINIT)(x)
        return f32(self.sub("out", nn.Linear, self.cells, winit=WINIT)(x))


class ScanDreamer(Agent):
    """DreamerV3 with a scan-memory map and map-grounded imagination."""

    def __init__(self, obs_space, act_space, config):
        self.options = config.scandreamer
        inner = {k: v for k, v in obs_space.items() if k not in MAP_KEYS}
        super().__init__(inner, act_space, config)
        self.obs_space = obs_space
        if self.options.use_map:
            self.emap = MapEncoder(units=self.options.map_units, name="emap")
            self.mapdec = MapDecoder(CROP_FINE * CROP_FINE * 2, name="mapdec")
            self.modules += [self.emap, self.mapdec]
            self.opt = embodied.jax.Optimizer(
                self.modules, self._make_opt(**config.opt), summary_depth=1, name="opt")
            self.scales["mapdec"] = self.options.map_loss_weight

    @property
    def policy_keys(self):
        return "^(enc|dyn|dec|pol|emap)/"

    def policy(self, carry, obs, mode="train"):
        enc_carry, dyn_carry, dec_carry, prevact = carry
        reset, kw = obs["is_first"], dict(training=False, single=True)
        enc_carry, enc_entry, tokens = self.enc(enc_carry, obs, reset, **kw)
        reading = {}
        if self.options.use_map:
            _, reading, _ = self._map_inputs(obs)
            tokens = jnp.concatenate([tokens, reading["feature"]], -1)
        dyn_carry, dyn_entry, feat = self.dyn.observe(dyn_carry, tokens, prevact, reset, **kw)
        act = sample(self.pol(self._policy_input({**feat, **reading}), bdims=1))
        out = elements.tree.flatdict(dict(enc=enc_entry, dyn=dyn_entry))
        return (enc_carry, dyn_carry, dec_carry, act), act, out

    def loss(self, carry, obs, prevact, training):
        options, horizon = self.options, self.config.horizon
        enc_carry, dyn_carry, dec_carry = carry
        reset = obs["is_first"]
        B, T = reset.shape
        losses, maps, seen = {}, None, {}

        # world model
        enc_carry, enc_entries, tokens = self.enc(enc_carry, obs, reset, training)
        if options.use_map:
            maps, reading, crop = self._map_inputs(obs)
            seen = {k: x.reshape((B, T, -1)) for k, x in reading.items()}
            tokens = jnp.concatenate([tokens, seen["feature"]], -1)
        dyn_carry, dyn_entries, los, repfeat, metrics = self.dyn.loss(
            dyn_carry, tokens, prevact, reset, training)
        losses.update(los)
        dec_carry, dec_entries, recons = self.dec(dec_carry, repfeat, reset, training)
        reward = obs["reward_rest"] if options.use_map else obs["reward"]
        terminal = obs["is_terminal"]
        if options.arrival:  # the arrival is paid in imagination instead
            reward = reward - GOAL_REWARD * f32(obs["arrived"])
            terminal = terminal & ~obs["arrived"]
        feat = self.feat2tensor(repfeat)
        losses["rew"] = self.rew(self._head_input(feat, seen), 2).loss(reward)
        con = f32(~terminal) * (1 - 1 / horizon)
        losses["con"] = self.con(self._head_input(feat, seen), 2).loss(con)
        for key, recon in recons.items():
            target = f32(obs[key]) / 255 if isimage(self.obs_space[key]) else obs[key]
            losses[key] = recon.loss(sg(target))
        if options.use_map:
            crop = crop.reshape((B, T, *crop.shape[1:]))
            logits = self.mapdec(feat).reshape((*crop.shape[:-1], 2))
            bce = optax.sigmoid_binary_cross_entropy(logits, crop[..., :2])
            known = jnp.maximum(crop[..., 1], crop[..., 2])
            losses["mapdec"] = (known * bce[..., 0] + bce[..., 1]).mean((-2, -1)) / 2

        # imagination
        start = self.dyn.starts(dyn_entries, dyn_carry, T)
        if options.use_map:
            start.update(reading, **self._start_motion(maps))
        states, acts = self._imagine(sg(start), maps)
        inp = self._policy_input(states)
        headinp = self._head_input(self.feat2tensor(states), states)
        rew, con, bound = self.rew(headinp, 2).pred(), self.con(headinp, 2).prob(1), None
        if options.use_map:
            rew, con, bound = self._ground_rollout(rew, con, states, maps)
        los, ret, mets = imagination_loss(
            acts, rew, con, self.pol(inp, 2), self.val(inp, 2), self.slowval(inp, 2),
            self.retnorm, self.valnorm, self.advnorm, training, options.smoothness, bound,
            **self.config.imag_loss)
        losses.update({k: v.mean(1).reshape((B, T)) for k, v in los.items()})
        metrics.update(mets)

        # replay
        inp = self._policy_input({**repfeat, **seen})
        los, _, _ = repl_loss(
            obs["is_last"], obs["is_terminal"], obs["reward"], ret[:, 0].reshape((B, T)),
            self.val(inp, 2), self.slowval(inp, 2), self.valnorm, training, horizon=horizon,
            **self.config.repl_loss)
        losses.update(los)

        metrics.update({f"loss/{k}": v.mean() for k, v in losses.items()})
        loss = sum(v.mean() * self.scales[k] for k, v in losses.items())
        carry = (enc_carry, dyn_carry, dec_carry)
        entries = (enc_entries, dyn_entries, dec_entries)
        outs = dict(tokens=tokens, repfeat=repfeat, losses=losses)
        return loss, (carry, entries, outs, metrics)

    def _map_inputs(self, obs):
        lead = obs["is_first"].ndim
        maps = {k: obs[k].reshape((-1, *obs[k].shape[lead:]))
                for k in (*MAP_KEYS, "state") if k in obs}
        for key in ("map_fine", "map_coarse"):
            maps[key] = f32(maps[key]) / 255
        reading, crop = self._read_map(maps, maps["map_meta"][:, 4:7], maps["state"][:, 4])
        return maps, reading, crop

    def _read_map(self, maps, pose, altitude_error):
        meta = maps["map_meta"]
        fine = sample_patch(maps["map_fine"], meta[:, 0:2], FINE,
                            crop_points(pose, CROP_FINE, FINE), outside_zero=True)
        points = crop_points(pose, CROP_COARSE, COARSE)
        coarse = sample_patch(maps["map_coarse"], meta[:, 2:4], COARSE, points,
                              outside_zero=True)

        def cost(xy):
            patch = maps["cost_coarse"][..., None]
            return jnp.clip(sample_patch(patch, meta[:, 2:4], COARSE, xy), 0.0, COST_MAX)

        relative = jnp.clip((cost(points) - cost(pose[:, None, None, :2])) / 12.0, -1.0, 1.0)
        goal = jnp.exp(-0.5 * ((points - meta[:, None, None, 8:10]) ** 2).sum(-1, keepdims=True))
        feature = self.emap(fine, jnp.concatenate([coarse, relative, goal], -1))
        plan = plan_vector(maps, pose, altitude_error if self.options.potential_3d else None)
        return dict(feature=feature, plan=plan), fine

    def _imagine(self, start, maps):
        def step(state, _):
            act = sample(self.pol(sg(self._policy_input(state)), 1))
            actemb = nn.DictConcat(self.act_space, 1)(act)
            deter = self.dyn._core(state["deter"], state["stoch"], actemb)
            logit = self.dyn._prior(deter)
            stoch = nn.cast(self.dyn._dist(logit).sample(seed=nj.seed()))
            new = dict(deter=deter, stoch=stoch)
            if self.options.use_map:
                new.update(self._imagine_motion(state, sg(act["action"]), maps))
            return new, (new, act)

        _, (states, acts) = nj.scan(step, start, (), self.config.imag_length, unroll=1, axis=1)
        states = jax.tree.map(lambda x, xs: jnp.concatenate([x[:, None], xs], 1), start, sg(states))
        last = sample(self.pol(self._policy_input(states)[:, -1], 1))
        acts = jax.tree.map(lambda xs, x: jnp.concatenate([xs, x[:, None]], 1), acts, last)
        return states, acts

    def _start_motion(self, maps):
        pose, state = maps["map_meta"][:, 4:7], maps["state"]
        return dict(pose=pose, velocity=imagination.rotate(state[:, 5:7], pose[:, 2]),
                    yaw_rate=state[:, 10], altitude_error=state[:, 4], climb=state[:, 7])

    def _imagine_motion(self, state, action, maps):
        pose, velocity, yaw_rate = imagination.step_pose(
            state["pose"], state["velocity"], state["yaw_rate"], action, maps["map_meta"][:, 7])
        altitude_error, climb = imagination.step_altitude(
            state["altitude_error"], state["climb"], action[:, 2])
        reading, _ = sg(self._read_map(maps, pose, altitude_error))
        return dict(pose=pose, velocity=velocity, yaw_rate=yaw_rate,
                    altitude_error=altitude_error, climb=climb, **reading)

    def _policy_input(self, state):
        feat = self.feat2tensor(state)
        if not self.options.use_map:
            return feat
        return jnp.concatenate([feat, sg(state["feature"]), sg(nn.cast(state["plan"]))], -1)

    def _head_input(self, feat, state):
        if not self.options.use_map:
            return feat
        return jnp.concatenate([feat, state["feature"]], -1)

    def _ground_rollout(self, rew, con, states, maps):
        options, gamma = self.options, 1 - 1 / self.config.horizon
        weight, meta, altitude = options.progress_weight, maps["map_meta"], states["altitude_error"]
        xy, yaw, velocity = states["pose"][..., :2], states["pose"][..., 2], states["velocity"]
        remaining = cost_at(maps, xy)
        flown = jnp.linalg.norm(xy[:, 1:] - xy[:, :-1], axis=-1)
        if options.potential_3d:
            remaining = imagination.potential(remaining, altitude)
            flown = jnp.hypot(flown, jnp.abs(altitude[:, 1:] - altitude[:, :-1]))

        def to_reward(progress):
            reward = imagination.cap_progress(
                weight * progress, flown, weight, options.progress_cap)
            return jnp.pad(reward, ((0, 0), (1, 0)))

        progress = shaping = to_reward(remaining[:, :-1] - remaining[:, 1:])
        distance = imagination.goal_distance(xy, meta[:, 8:10], altitude)
        if options.cone_weight:
            cone = imagination.forward_cone_penalty(
                imagination.rotate(velocity, -yaw), options.cone_weight, options.cone_angle,
                options.cone_min_speed) * imagination.goal_fade(distance)
            shaping = shaping + cone.at[:, 0].set(0.0)
        if options.arrival:
            rew, con = jnp.minimum(rew, 0.0), jnp.minimum(con, gamma)
        wall = imagination.wall_distance(maps["map_fine"][..., 0] > 0.5, meta[:, 0:2], xy)
        con, rew, hit = imagination.end_at_walls(
            con, rew, shaping, wall, options.wall_radius, options.wall_softness,
            options.crash_reward)
        if not options.arrival:
            return rew, con, None
        payoff = GOAL_REWARD + (to_reward(remaining[:, :-1]) - progress)
        con, rew = imagination.end_at_goal(con, rew, distance, hit, payoff)
        arrived = maps["arrived"] | (distance[:, 0] < GOAL_RADIUS)
        con = con.at[:, 0].multiply(1.0 - f32(arrived))
        bound = imagination.value_bound(distance, remaining, jnp.linalg.norm(velocity, axis=-1),
                                        jnp.abs(states["climb"]), weight, gamma)
        return rew, con, bound


def imagination_loss(
        act, rew, con, policy, value, slowvalue, retnorm, valnorm, advnorm, update, smoothness,
        bound, slowtar, lam, actent, slowreg):
    """DreamerV3's actor-critic loss with action smoothness and bounded imagined values."""
    losses, metrics = {}, {}
    voffset, vscale = valnorm.stats()
    val = value.pred() * vscale + voffset
    slowval = slowvalue.pred() * vscale + voffset
    if bound is not None:
        val, slowval = jnp.minimum(val, bound), jnp.minimum(slowval, bound)
    tarval = slowval if slowtar else val
    weight = jnp.cumprod(con, 1)
    ret = lambda_return(jnp.zeros_like(con), 1 - con, rew, tarval, tarval, 1, lam)
    roffset, rscale = retnorm(ret, update)
    adv = (ret - tarval[:, :-1]) / rscale
    aoffset, ascale = advnorm(adv, update)
    adv_normed = (adv - aoffset) / ascale
    logpi = sum(v.logp(sg(act[k]))[:, :-1] for k, v in policy.items())
    ents = {k: v.entropy()[:, :-1] for k, v in policy.items()}
    change = sum(jnp.square(jnp.diff(v.pred(), axis=1)).sum(-1) for v in policy.values())
    losses["policy"] = sg(weight[:, :-1]) * -(
        logpi * sg(adv_normed) + actent * sum(ents.values()))
    losses["policy"] += smoothness * sg(weight[:, 1:]) * change
    voffset, vscale = valnorm(ret, update)
    tar_normed = (ret - voffset) / vscale
    tar_padded = jnp.concatenate([tar_normed, 0 * tar_normed[:, -1:]], 1)
    slowtarget = slowvalue.pred()
    if bound is not None:
        slowtarget = jnp.minimum(slowtarget, (bound - voffset) / vscale)
    losses["value"] = sg(weight[:, :-1]) * (
        value.loss(sg(tar_padded)) + slowreg * value.loss(sg(slowtarget)))[:, :-1]
    metrics.update(
        adv=adv.mean(), rew=rew.mean(), con=con.mean(), ret=((ret - roffset) / rscale).mean(),
        val=val.mean(), tar=tar_normed.mean(), weight=weight.mean(), slowval=slowval.mean())
    metrics.update({f"ent/{k}": v.mean() for k, v in ents.items()})
    return losses, ret, metrics
