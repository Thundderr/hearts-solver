"""Flask server for the Hearts game web UI."""
import os

from flask import Flask, render_template, jsonify, request

from visualization.game_session import GameSession
from agents.rule_based_agent import RuleBasedAgent


def create_app(ai_agents=None):
    app = Flask(__name__,
                template_folder=os.path.join(os.path.dirname(__file__), 'templates'),
                static_folder=os.path.join(os.path.dirname(__file__), 'static'))

    session = GameSession(ai_agents=ai_agents)

    @app.route('/')
    def index():
        return render_template('index.html')

    @app.route('/api/new-game', methods=['POST'])
    def new_game():
        session.new_game()
        return jsonify(session.get_state())

    @app.route('/api/state', methods=['GET'])
    def get_state():
        return jsonify(session.get_state())

    @app.route('/api/pass-cards', methods=['POST'])
    def pass_cards():
        data = request.get_json()
        card_indices = data.get('cards', [])
        if len(card_indices) != 3:
            return jsonify({'error': 'Must pass exactly 3 cards'}), 400
        result = session.pass_cards(card_indices)
        if 'error' in result:
            return jsonify(result), 400
        return jsonify(result)

    @app.route('/api/play-card', methods=['POST'])
    def play_card():
        data = request.get_json()
        card_index = data.get('card')
        if card_index is None:
            return jsonify({'error': 'No card specified'}), 400
        result = session.play_card(card_index)
        if 'error' in result:
            return jsonify(result), 400
        return jsonify(result)

    @app.route('/api/next-hand', methods=['POST'])
    def next_hand():
        result = session.next_hand()
        if 'error' in result:
            return jsonify(result), 400
        return jsonify(result)

    return app
