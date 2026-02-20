/**
 * Hearts game client — handles game flow, UI updates, and API communication.
 */

let gameState = null;
let selectedPassCards = [];
let isProcessing = false;

// --- API Helpers ---

async function api(endpoint, method = 'GET', body = null) {
    const options = { method, headers: { 'Content-Type': 'application/json' } };
    if (body) options.body = JSON.stringify(body);
    try {
        const res = await fetch('/api/' + endpoint, options);
        const data = await res.json();
        if (data.error) {
            showStatus('Error: ' + data.error);
            console.error('API error:', endpoint, data.error);
            return null;
        }
        console.log('API response:', endpoint, 'hand:', data.hand ? data.hand.length : 'N/A', 'phase:', data.phase);
        return data;
    } catch (err) {
        showStatus('Connection error');
        console.error('Fetch error:', endpoint, err);
        return null;
    }
}

// --- Game Flow ---

async function startNewGame() {
    document.getElementById('start-screen').classList.remove('active');
    const gs = document.getElementById('game-screen');
    gs.classList.add('active');
    gameState = await api('new-game', 'POST');
    selectedPassCards = [];
    if (!gameState) {
        showStatus('Failed to start game. Check server.');
        return;
    }
    render();
}

async function passCards() {
    if (selectedPassCards.length !== 3) return;
    isProcessing = true;
    showStatus('Passing cards...');
    gameState = await api('pass-cards', 'POST', { cards: selectedPassCards });
    selectedPassCards = [];
    isProcessing = false;
    render();
}

async function playCard(cardIndex) {
    if (isProcessing) return;
    isProcessing = true;
    showStatus('Playing...');
    gameState = await api('play-card', 'POST', { card: cardIndex });
    isProcessing = false;
    render();

    // Show hand results if hand is over
    if (gameState && gameState.hand_results) {
        setTimeout(() => showHandResults(gameState.hand_results), 500);
    }
}

async function nextHand() {
    hideModal();
    gameState = await api('next-hand', 'POST');
    selectedPassCards = [];
    render();
}

// --- Rendering ---

function render() {
    if (!gameState) return;

    updateScoreboard();
    renderAIHands();
    renderTrick();
    renderPlayerHand();
    updateStatus();
    updateButtons();
}

function updateScoreboard() {
    const scores = gameState.cumulative_scores;
    document.getElementById('score-south').textContent = scores[0];
    document.getElementById('score-west').textContent = scores[1];
    document.getElementById('score-north').textContent = scores[2];
    document.getElementById('score-east').textContent = scores[3];

    const hs = gameState.hand_scores;
    document.getElementById('hand-score-south').textContent = hs[0];
    document.getElementById('hand-score-west').textContent = hs[1];
    document.getElementById('hand-score-north').textContent = hs[2];
    document.getElementById('hand-score-east').textContent = hs[3];
}

function renderAIHands() {
    const sizes = gameState.hand_sizes;
    renderAICards('west-cards', sizes[1]);
    renderAICards('north-cards', sizes[2]);
    renderAICards('east-cards', sizes[3]);
}

function renderTrick() {
    const slots = {
        0: 'trick-south',
        1: 'trick-west',
        2: 'trick-north',
        3: 'trick-east',
    };

    // Clear all slots
    Object.values(slots).forEach(id => {
        document.getElementById(id).innerHTML = '';
        document.getElementById(id).classList.remove('winner');
    });

    // Render current trick cards
    if (gameState.current_trick) {
        gameState.current_trick.forEach(entry => {
            const slotId = slots[entry.player];
            const slot = document.getElementById(slotId);
            const cardEl = createCardElement(entry.card);
            slot.appendChild(cardEl);
        });
    }

    // Highlight last trick winner
    if (gameState.last_trick && gameState.current_trick.length === 0) {
        const winnerId = slots[gameState.last_trick.winner];
        document.getElementById(winnerId).classList.add('winner');
    }
}

function renderPlayerHand() {
    const container = document.getElementById('player-hand');
    container.innerHTML = '';

    const legalIds = new Set(gameState.legal_action_ids || []);
    const isPassing = gameState.phase === 'passing';
    const isPlaying = gameState.phase === 'playing' && gameState.is_human_turn;

    gameState.hand.forEach(cardData => {
        const isLegal = legalIds.has(cardData.index);
        const isSelected = selectedPassCards.includes(cardData.index);

        const cardEl = createCardElement(cardData, {
            playable: isPassing || (isPlaying && isLegal),
            disabled: isPlaying && !isLegal,
        });

        if (isSelected) {
            cardEl.classList.add('selected');
        }

        cardEl.addEventListener('click', () => {
            if (isProcessing) return;

            if (isPassing) {
                togglePassSelection(cardData.index);
            } else if (isPlaying && isLegal) {
                playCard(cardData.index);
            }
        });

        container.appendChild(cardEl);
    });
}

function togglePassSelection(cardIndex) {
    const idx = selectedPassCards.indexOf(cardIndex);
    if (idx >= 0) {
        selectedPassCards.splice(idx, 1);
    } else if (selectedPassCards.length < 3) {
        selectedPassCards.push(cardIndex);
    }
    renderPlayerHand();
    updateButtons();
}

function updateStatus() {
    if (!gameState) return;

    if (gameState.game_over) {
        const winner = gameState.winner;
        const names = ['You', 'West', 'North', 'East'];
        if (winner === 0) {
            showStatus('Game Over - You Win!');
        } else {
            showStatus('Game Over - ' + names[winner] + ' wins!');
        }
    } else if (gameState.phase === 'passing') {
        const dir = gameState.pass_direction;
        showStatus('Select 3 cards to pass ' + dir + ' (' + selectedPassCards.length + '/3)');
    } else if (gameState.phase === 'playing') {
        if (gameState.is_human_turn) {
            showStatus('Your turn - play a card');
        } else {
            showStatus('AI is thinking...');
        }
    } else if (gameState.phase === 'hand_over') {
        showStatus('Hand complete! Click Next Hand to continue.');
    }
}

function updateButtons() {
    const btnPass = document.getElementById('btn-confirm-pass');
    const btnNext = document.getElementById('btn-next-hand');
    const btnNew = document.getElementById('btn-new-game-2');

    btnPass.style.display = 'none';
    btnNext.style.display = 'none';
    btnNew.style.display = 'none';

    if (!gameState) return;

    if (gameState.phase === 'passing' && selectedPassCards.length === 3) {
        btnPass.style.display = 'inline-block';
    }

    if (gameState.phase === 'hand_over' && !gameState.game_over) {
        btnNext.style.display = 'inline-block';
    }

    if (gameState.game_over) {
        btnNew.style.display = 'inline-block';
    }
}

function showStatus(text) {
    document.getElementById('status-text').textContent = text;
}

// --- Modal ---

function showHandResults(results) {
    const isGameOver = results.game_over;
    const title = isGameOver ? 'Game Over!' : 'Hand Complete';
    document.getElementById('modal-title').textContent = title;

    const names = ['You (South)', 'West (AI)', 'North (AI)', 'East (AI)'];
    let html = '<table><tr><th>Player</th><th>Hand</th><th>Total</th></tr>';

    for (let i = 0; i < 4; i++) {
        const handScore = results.hand_scores[i];
        const total = results.cumulative_scores[i];
        const isYou = i === 0;
        const cls = isYou ? 'highlight' : (handScore >= 15 ? 'penalty-high' : '');
        html += `<tr class="${cls}">`;
        html += `<td>${names[i]}</td>`;
        html += `<td>${handScore}</td>`;
        html += `<td>${total}</td>`;
        html += '</tr>';
    }
    html += '</table>';

    if (isGameOver) {
        const winner = results.winner;
        if (winner === 0) {
            html += '<p style="font-size:1.3rem;color:#ffd166;">You Win!</p>';
        } else {
            html += `<p style="font-size:1.3rem;color:#ef476f;">${names[winner]} wins.</p>`;
        }
    }

    document.getElementById('modal-body').innerHTML = html;

    const closeBtn = document.getElementById('modal-close');
    closeBtn.textContent = isGameOver ? 'New Game' : 'Next Hand';
    closeBtn.onclick = isGameOver ? () => { hideModal(); startNewGame(); } : nextHand;

    document.getElementById('modal-overlay').style.display = 'flex';
}

function hideModal() {
    document.getElementById('modal-overlay').style.display = 'none';
}

// --- Event Listeners ---

document.getElementById('btn-new-game').addEventListener('click', startNewGame);
document.getElementById('btn-confirm-pass').addEventListener('click', passCards);
document.getElementById('btn-next-hand').addEventListener('click', nextHand);
document.getElementById('btn-new-game-2').addEventListener('click', startNewGame);
document.getElementById('modal-close').addEventListener('click', hideModal);
