"""Train ScanDreamer against a running simulator (sim_server.py)."""

import argparse
import json
import pathlib


def parse_args(argv=None):
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    flag = argparse.BooleanOptionalAction

    add = parser.add_argument_group("run").add_argument
    add("--logdir", required=True, default=argparse.SUPPRESS,
        help="directory for checkpoints, replay and metrics; an existing run is resumed")
    add("--seed", type=int, default=0, help="random seed")
    add("--steps", type=float, default=8e5, help="environment steps to train for")
    add("--num-envs", type=int, default=16, metavar="N",
        help="number of drones, as in sim_server.py")
    add("--port", type=int, default=6100, help="simulator port on this machine")
    add("--save-every", type=int, default=12000, metavar="STEPS",
        help="environment steps between checkpoints")
    add("--log-every", type=int, default=300, metavar="SECONDS",
        help="seconds between log entries")
    add("--platform", choices=["cuda", "cpu"], default="cuda", help="JAX platform")

    add = parser.add_argument_group("ablations").add_argument
    add("--cone", action=flag, default=True, help="forward-cone penalty")
    add("--arrival", action=flag, default=True, help="arrival handling")
    add("--map", action=flag, default=True, dest="use_map",
        help="map input and map-grounded imagination; without it only the geodesic reward remains")

    add = parser.add_argument_group("DreamerV3").add_argument
    add("--model-size", choices=["1m", "12m", "25m", "50m", "100m", "200m", "400m"],
        default="100m", help="number of parameters")
    add("--train-ratio", type=float, default=64, metavar="R",
        help="replayed steps per environment step")
    add("--replay-size", type=float, default=3e5, metavar="STEPS", help="replay capacity in steps")
    add("--batch-size", type=int, default=16, metavar="B", help="sequences per batch")
    add("--batch-length", type=int, default=64, metavar="T", help="steps per sequence")
    add("--imagination-length", type=int, default=15, metavar="H",
        help="imagined steps per rollout")
    add("--learning-rate", type=float, default=4e-5, metavar="LR", help="learning rate")
    add("--smoothness-weight", type=float, default=0.05, metavar="W",
        help="weight of the action-smoothness term")

    add = parser.add_argument_group("reward").add_argument
    add("--reward", choices=["geodesic", "euclidean"], default="geodesic",
        help="progress measure; euclidean needs --no-map")
    add("--progress-weight", type=float, default=10.0, metavar="W",
        help="weight of the geodesic progress reward")
    add("--progress-cap", type=float, default=3.0, metavar="C",
        help="largest rewarded geodesic progress per meter flown")
    add("--cone-weight", type=float, default=10.0, metavar="W",
        help="weight of the forward-cone penalty")
    add("--cone-angle", type=float, default=20.0, metavar="DEG",
        help="half-angle of the cone in degrees")
    add("--cone-min-speed", type=float, default=0.15, metavar="V",
        help="speed below which the penalty is off, in m/s")

    add = parser.add_argument_group("map-grounded imagination").add_argument
    add("--wall-radius", type=float, default=0.30, metavar="M",
        help="contact distance to a mapped wall, in m")
    add("--wall-softness", type=float, default=0.05, metavar="M",
        help="width of the contact probability, in m; must be positive")
    add("--crash-reward", type=float, default=-7.45, metavar="R",
        help="reward of a contact with a mapped wall")
    add("--map-units", type=int, default=256, metavar="N", help="size of the map feature")
    add("--map-loss-weight", type=float, default=1.0, metavar="W",
        help="weight of the map reconstruction loss")

    args = parser.parse_args(argv)
    if args.use_map and args.reward == "euclidean":
        parser.error("--reward euclidean needs --no-map")
    return args


def resolve_method(args):
    """Return the agent and the environment options of the selected configuration."""
    arrival = args.use_map and args.arrival
    cone_weight = args.cone_weight if args.use_map and args.cone else 0.0
    shared = {
        "use_map": args.use_map,
        "arrival": arrival,
        "potential_3d": arrival or cone_weight > 0,
        "cone_weight": cone_weight,
        "cone_angle": args.cone_angle,
        "cone_min_speed": args.cone_min_speed,
        "progress_weight": args.progress_weight,
        "progress_cap": args.progress_cap,
    }
    agent_options = {
        **shared,
        "wall_radius": args.wall_radius,
        "wall_softness": args.wall_softness,
        "crash_reward": args.crash_reward,
        "map_units": args.map_units,
        "map_loss_weight": args.map_loss_weight,
        "smoothness": args.smoothness_weight,
    }
    env_options = {**shared, "port": args.port, "reward": args.reward}
    return agent_options, env_options


def make_config(args):
    """Return the DreamerV3 configuration of the run."""
    import dreamerv3
    import elements
    import ruamel.yaml

    path = pathlib.Path(dreamerv3.__file__).with_name("configs.yaml")
    presets = ruamel.yaml.YAML(typ="safe").load(path)
    config = elements.Config(presets["defaults"]).update(presets[f"size{args.model_size}"])
    return config.update({
        "task": "scandreamer_navigation",
        "logdir": args.logdir,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "batch_length": args.batch_length,
        "replay.size": args.replay_size,
        "run.steps": args.steps,
        "run.envs": args.num_envs,
        "run.train_ratio": args.train_ratio,
        "run.log_every": args.log_every,
        "agent.imag_length": args.imagination_length,
        "agent.opt.lr": args.learning_rate,
        "agent.report": False,
        "jax.platform": args.platform,
        "jax.prealloc": False,
        "logger.outputs": ["jsonl"],
    })


def main():
    """Train the agent given by the command line."""
    args = parse_args()
    agent_options, env_options = resolve_method(args)
    config = make_config(args)
    logdir = pathlib.Path(args.logdir)
    logdir.mkdir(parents=True, exist_ok=True)
    config.save(logdir / "config.yaml")
    (logdir / "args.json").write_text(json.dumps(vars(args), indent=2))

    from scandreamer import trainer  # imports JAX, which --help does not need

    trainer.train(config, agent_options, env_options, args.save_every)


if __name__ == "__main__":
    main()
