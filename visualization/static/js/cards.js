/**
 * Card rendering utilities for the Hearts game UI.
 */

function createCardElement(cardData, options = {}) {
    const card = document.createElement('div');
    card.className = 'card suit-' + cardData.suit;
    card.dataset.index = cardData.index;

    if (options.playable) card.classList.add('playable');
    if (options.disabled) card.classList.add('disabled');
    if (cardData.is_penalty) card.classList.add('penalty');

    const rankSpan = document.createElement('span');
    rankSpan.className = 'card-rank';
    rankSpan.textContent = cardData.rank;

    const suitSpan = document.createElement('span');
    suitSpan.className = 'card-suit';
    suitSpan.textContent = cardData.suit_symbol;

    card.appendChild(rankSpan);
    card.appendChild(suitSpan);

    return card;
}

function createCardBack() {
    const card = document.createElement('div');
    card.className = 'card-back';
    return card;
}

function renderAICards(containerId, count) {
    const container = document.getElementById(containerId);
    container.innerHTML = '';
    for (let i = 0; i < count; i++) {
        container.appendChild(createCardBack());
    }
}
