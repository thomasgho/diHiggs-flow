"""
Usage: ``dihiggs-flow <command> [-c CONFIG] [--set KEY=VALUE ...]``
"""

import argparse
import logging
import sys
from collections.abc import Callable, Sequence

from . import pipeline
from .config import Config, ConfigError, load_config

STAGES: dict[str, tuple[Callable[[Config], object], str]] = {
    "massplane": (pipeline.fit_massplane, "fit the mass-plane GP and sample candidate masses"),
    "train": (pipeline.train_flows, "train the flow ensemble (after massplane)"),
    "evaluate": (pipeline.evaluate, "closure chi2/ndf and plots (after train)"),
    "run": (pipeline.run_all, "massplane, train and evaluate in sequence"),
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dihiggs-flow",
        description="Background estimation for di-Higgs searches with normalizing flows.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="show debug messages")
    commands = parser.add_subparsers(dest="command", metavar="command", required=True)

    for name, (_, text) in STAGES.items():
        stage = commands.add_parser(name, help=text)
        stage.add_argument("-c", "--config", help="YAML configuration (defaults if omitted)")
        stage.add_argument(
            "--set",
            dest="overrides",
            action="append",
            default=[],
            metavar="KEY=VALUE",
            help="override a setting, e.g. --set training.epochs=5 (repeatable)",
        )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("matplotlib", "numexpr"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    try:
        config = load_config(args.config, args.overrides)
    except ConfigError as error:
        logging.error("invalid configuration: %s", error)
        return 2
    stage, _ = STAGES[args.command]
    stage(config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
