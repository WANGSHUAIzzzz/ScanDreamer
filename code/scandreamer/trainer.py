"""Training loop; follows DreamerV3 (MIT, see THIRD_PARTY_NOTICES.md)."""

import collections
import copy
import functools
from concurrent.futures import ThreadPoolExecutor

import cloudpickle
import elements
import embodied
import numpy as np
from dreamerv3.main import make_logger

from scandreamer.agent import ScanDreamer
from scandreamer.env import make_env

REPLAY_STREAM = 0x52504C59


class FastDriver(embodied.Driver):
    """DreamerV3 driver whose environment processes wait for requests without sleeping."""

    @staticmethod
    def _env_server(stop, envid, pipe, ctor):
        try:
            env = cloudpickle.loads(ctor)()
            while True:
                message, *args = pipe.recv()
                pipe.send(("result", env.step(*args) if message == "step" else env.act_space))
        except Exception as error:
            pipe.send(("error", error))
            raise


class FullChunkReplay(embodied.replay.Replay):
    """DreamerV3 replay whose checkpoints hold full chunks only, so that its memory is bounded."""

    def save(self):
        with self.rwlock.writing:
            skip = self.saved | {chunkid for chunkid, _ in self.current.values()}
            for chunkid, chunk in self.chunks.items():
                if chunkid not in skip:
                    self.saved.add(chunkid)
                    frozen = copy.copy(chunk)  # training goes on writing latents into the chunk
                    frozen.data = {k: v.copy() for k, v in chunk.data.items()}
                    self.workers.submit(frozen.save, self.directory)


class BatchStream:
    """Reproducible batches: drawn in the main thread, assembled in a second one."""

    def __init__(self, agent, replay, batch_size):
        self.agent = agent
        self.replay = replay
        self.batch_size = batch_size
        self.worker = ThreadPoolExecutor(1)
        self.pending = None

    def next(self):
        """Return the next batch and start on the one after it."""
        batch = (self.pending or self._submit()).result()
        self.pending = self._submit()
        return batch

    def join(self):
        """Wait until the replay is no longer being read."""
        self.pending.result()

    def _submit(self):
        samples = [self.replay._sample("train") for _ in range(self.batch_size)]
        with self.agent.n_batches.lock:
            counter = self.agent.n_batches.value
            self.agent.n_batches.value += 1
        return self.worker.submit(self._assemble, samples, counter)

    def _assemble(self, samples, counter):
        sequences, online = zip(*samples)
        data = self.replay._assemble_batch(sequences, 0, self.replay.length)
        data = self.replay._annotate_batch(data, online, True)
        data["consec"] = np.zeros(data["is_first"].shape, np.int32)
        data = embodied.jax.internal.device_put(data, self.agent.train_sharded)
        return {**data, "seed": self.agent._seeds(counter, self.agent.train_mirrored)}


class StepClock:
    """True whenever the step count has passed another multiple of the interval."""

    def __init__(self, interval):
        self.interval = interval
        self.count = None

    def __call__(self, step):
        previous, self.count = self.count, int(step) // self.interval
        return previous is not None and self.count > previous


def make_replay(config):
    """Replay buffer of the run."""
    return FullChunkReplay(
        length=config.batch_length + config.replay_context,
        capacity=int(config.replay.size),
        directory=elements.Path(config.logdir) / "replay",
        chunksize=config.replay.chunksize,
        online=config.replay.online,
        seed=[config.seed, REPLAY_STREAM],
    )


def make_agent(config, agent_options, env_options):
    """ScanDreamer agent for the spaces of the environment."""
    env = make_env(config, 0, **env_options)
    obs_space = {k: v for k, v in env.obs_space.items() if not k.startswith("log/")}
    act_space = {k: v for k, v in env.act_space.items() if k != "reset"}
    return ScanDreamer(obs_space, act_space, elements.Config(
        **config.agent, scandreamer=agent_options, logdir=config.logdir, seed=config.seed,
        jax=config.jax, batch_size=config.batch_size, batch_length=config.batch_length,
        replay_context=config.replay_context, report_length=config.report_length))


def train(config, agent_options, env_options, save_every):
    """Train up to config.run.steps environment steps; resumes from the log directory."""
    agent = make_agent(config, agent_options, env_options)
    replay = make_replay(config)
    logger = make_logger(config)
    step = logger.step

    batch_steps = config.batch_size * config.batch_length
    should_train = elements.when.Ratio(config.run.train_ratio / batch_steps)
    should_log = embodied.LocalClock(config.run.log_every)
    should_save = StepClock(save_every)
    stream = BatchStream(agent, replay, config.batch_size)
    carry = agent.init_train(config.batch_size)

    train_metrics = elements.Agg()
    episode_metrics = elements.Agg()
    episodes = collections.defaultdict(elements.Agg)
    fps = elements.FPS()

    def log_transition(transition, worker):
        episode = episodes[worker]
        if transition["is_first"]:
            episode.reset()
        episode.add("score", transition["reward"], agg="sum")
        episode.add("length", 1, agg="sum")
        episode.add({k: v for k, v in transition.items() if k.startswith("log/")}, agg="sum")
        if transition["is_last"]:
            result = episode.result()
            logger.add({k: result.pop(k) for k in ("score", "length")}, prefix="episode")
            episode_metrics.add(result)

    def train_agent(transition, worker):
        nonlocal carry
        if len(replay) < batch_steps:
            return
        for _ in range(should_train(step)):
            carry, outs, metrics = agent.train(carry, stream.next())
            stream.join()
            if "replay" in outs:
                replay.update(outs["replay"])
            train_metrics.add(metrics, prefix="train")

    make_envs = [
        functools.partial(make_env, config, slot, **env_options) for slot in range(config.run.envs)
    ]
    driver = FastDriver(make_envs)
    driver.on_step(lambda *_: step.increment())
    driver.on_step(lambda *_: fps.step())
    driver.on_step(replay.add)
    driver.on_step(log_transition)
    driver.on_step(train_agent)

    checkpoint = elements.Checkpoint(elements.Path(config.logdir) / "ckpt")
    checkpoint.step = step
    checkpoint.agent = agent
    checkpoint.replay = replay
    checkpoint.load_or_save()

    driver.reset(agent.init_policy)
    while step < config.run.steps:
        driver(agent.policy, steps=10)
        if should_log(step):
            logger.add(train_metrics.result())
            logger.add(episode_metrics.result(), prefix="epstats")
            logger.add(replay.stats(), prefix="replay")
            logger.add({"fps": fps.result()})
            logger.write()
        if should_save(step):
            checkpoint.save()

    logger.close()
    checkpoint.save()
    driver.close()
