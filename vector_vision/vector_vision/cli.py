"""Command line: `vector-vision generate robot.yaml` and `vector-vision view robot.yaml --tag 5`."""
import argparse
import json
import sys

from .compare import compare as run_comparison, print_comparison
from .extra_logic.config_loader import ConfigError, load_config
from .lut_generator import generate_lut
from .visualize import VisualizationMode, visualize_dataset


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="vector-vision", description="AprilTag pose lookup tables for FRC robots")
    commands = parser.add_subparsers(dest="command", required=True)

    generate = commands.add_parser("generate", help="generate the tables for every camera in a config")
    generate.add_argument("config", help="path to the robot's YAML config")
    generate.add_argument("--yes", action="store_true", help="skip the check plots and the confirmation")
    generate.add_argument("--dry-run", action="store_true", help="only show the estimated size")

    view = commands.add_parser("view", help="inspect a generated table")
    view.add_argument("config", help="path to the robot's YAML config")
    view.add_argument("--tag", type=int, required=True)
    view.add_argument("--camera", help="camera name; only needed if the config has several")
    view.add_argument("--coverage", action="store_true", help="show the coverage heatmap instead of the sliders")

    compare = commands.add_parser("compare", help="compare the tables with PnP on simulated views")
    compare.add_argument("config", help="path to the robot's YAML config")
    compare.add_argument("--camera", help="camera name; only needed if the config has several")
    compare.add_argument("--samples", type=int, default=1000)
    compare.add_argument("--json", action="store_true", help="print the results as one line of JSON")

    args = parser.parse_args(argv)
    try:
        if args.command == "generate":
            return 0 if generate_lut(args.config, assume_yes=args.yes, dry_run=args.dry_run) else 1
        if args.command == "compare":
            config = load_config(args.config)
            camera = config.find_camera(args.camera)
            if args.json:
                scores = run_comparison(config, camera, args.samples)
                print(json.dumps({title: [s._asdict() for s in group] for title, group in scores.items()}))
            else:
                print_comparison(config, camera, args.samples)
            return 0
        mode = VisualizationMode.COVERAGE if args.coverage else VisualizationMode.INTERACTIVE
        visualize_dataset(args.tag, args.config, mode, args.camera)
        return 0
    except (ConfigError, LookupError, FileNotFoundError) as error:
        print(f"Error: {error.args[0] if len(error.args) == 1 else error}", file=sys.stderr)
        return 2
