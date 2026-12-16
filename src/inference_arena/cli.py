import argparse
import asyncio
import sys
from importlib import import_module

COMMANDS = {
    "proof": ("verification.checker", "Check paged attention math and PTX with Lean"),
    "trace": ("workload", "Generate or score a seeded one-hour trace"),
    "bench": ("frontier.cli", "Run inference policy benchmarks and inspect baselines"),
    "replay": ("measurement.replay", "Probe or measure a live vLLM server"),
    "compare": ("measurement.compare", "Compare repeated hardware measurements"),
    "bundle": ("harbor.bundle", "Export measured choices as a Harbor task"),
}


def main():
    parser = argparse.ArgumentParser(
        prog="arena",
        description="One CLI for both simulation and hardware experiments.",
    )
    subs = parser.add_subparsers(dest="command", required=True)
    for name, (_, help_text) in COMMANDS.items():
        subs.add_parser(name, help=help_text, add_help=False)
    args = parser.parse_args(sys.argv[1:2])
    sys.argv = [f"arena {args.command}", *sys.argv[2:]]
    module = import_module("." + COMMANDS[args.command][0], __package__)
    if asyncio.iscoroutinefunction(module.main):
        asyncio.run(module.main())
    else:
        module.main()
