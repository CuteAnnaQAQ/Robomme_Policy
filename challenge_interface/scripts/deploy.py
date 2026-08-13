"""Serve either the MME-VLA example or the LingBot-VA RoboMME adapter."""

import argparse
from pathlib import Path

from challenge_interface.policy import LingbotVAPolicy, MyPolicy_for_CVPR_Challenge


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve a policy for the CVPR challenge.")
    parser.add_argument(
        "--policy",
        default="lingbotva",
        help="Policy adapter to serve (default: %(default)s).",
    )
    parser.add_argument(
        "--transport",
        type=str,
        choices=("websocket", "http"),
        default="websocket",
        help="Server transport to use (default: %(default)s).",
    )

    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Host/IP to bind the policy server (default: %(default)s).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8001,
        help="Port to bind the policy server (default: %(default)s).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("my_cool_model"),
        help="MME-VLA checkpoint directory; ignored for --policy lingbot.",
    )
    parser.add_argument(
        "--lingbot-host",
        default="127.0.0.1",
        help="LingBot-VA inference server host (default: %(default)s).",
    )
    parser.add_argument(
        "--lingbot-port",
        type=int,
        default=29536,
        help="LingBot-VA inference server port (default: %(default)s).",
    )
    parser.add_argument(
        "--action-representation",
        choices=("absolute_joint", "joint_delta"),
        default="absolute_joint",
        help="LingBot checkpoint action representation (default: %(default)s).",
    )
    parser.add_argument(
        "--lingbot-connect-timeout",
        type=float,
        default=60.0,
        help="Seconds to wait for the LingBot server (default: %(default)s).",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.policy == "lingbotva":
        policy = LingbotVAPolicy(
            lingbot_host=args.lingbot_host,
            lingbot_port=args.lingbot_port,
            action_representation=args.action_representation,
            connect_timeout=args.lingbot_connect_timeout,
        )
    else:
        # Keep heavyweight MME/JAX imports out of the LingBot-only process.
        from mme_vla_suite.policies.policy_config import create_trained_policy
        from mme_vla_suite.training.config import get_config

        model = create_trained_policy(
            train_config=get_config("mme_vla_suite"),
            checkpoint_dir=args.checkpoint_dir,
            seed=7,
        )
        policy = MyPolicy_for_CVPR_Challenge(model=model)

    # Avoid importing transport dependencies when only inspecting CLI help.
    if args.transport == "http":
        from challenge_interface.server_http import PolicyHTTPServer

        policy_server = PolicyHTTPServer(policy, host=args.host, port=args.port)
    else:
        from challenge_interface.server import PolicyServer

        policy_server = PolicyServer(policy, host=args.host, port=args.port)
    policy_server.serve_forever()


if __name__ == "__main__":
    main()
