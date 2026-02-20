"""CLI entry point: launch the web UI to play Hearts against AI."""
import argparse
import webbrowser
import threading

import torch

from visualization.app import create_app
from agents.rule_based_agent import RuleBasedAgent


def main():
    parser = argparse.ArgumentParser(description='Play Hearts against AI')
    parser.add_argument('--model', type=str, default=None,
                       help='Path to trained model checkpoint (uses rule-based AI if not specified)')
    parser.add_argument('--port', type=int, default=5000,
                       help='Port to run the server on (default: 5000)')
    parser.add_argument('--no-browser', action='store_true',
                       help='Do not auto-open browser')
    parser.add_argument('--device', type=str, default='cpu',
                       help='Device for model inference (cpu/cuda)')
    args = parser.parse_args()

    # Set up AI agents
    if args.model:
        from models.networks import HeartsNet
        from agents.ppo_agent import PPOAgent

        checkpoint = torch.load(args.model, weights_only=False, map_location=args.device)
        network = HeartsNet().to(args.device)
        network.load_state_dict(checkpoint['network'])
        network.eval()
        ai_agents = [PPOAgent(network, device=args.device, deterministic=True) for _ in range(3)]
        print(f"Loaded trained model from {args.model}")
    else:
        ai_agents = [RuleBasedAgent() for _ in range(3)]
        print("Using rule-based AI opponents")

    app = create_app(ai_agents=ai_agents)

    url = f'http://localhost:{args.port}'
    print(f"\nStarting Hearts game server at {url}")
    print("Press Ctrl+C to stop\n")

    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    app.run(host='0.0.0.0', port=args.port, debug=False)


if __name__ == '__main__':
    main()
