(() => {
  const messagesEl = document.getElementById('messages');
  const form = document.getElementById('chat-form');
  const input = document.getElementById('question');
  const sendBtn = document.getElementById('send-btn');
  const suggestionsEl = document.getElementById('suggestions');
  const reindexBtn = document.getElementById('reindex-btn');
  const reindexMsg = document.getElementById('reindex-msg');
  const statChunks = document.getElementById('stat-chunks');
  const statSources = document.getElementById('stat-sources');

  function scrollToBottom() {
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }

  function addMessage(role, text) {
    const row = document.createElement('div');
    row.className = `msg ${role}`;

    const avatar = document.createElement('div');
    avatar.className = 'avatar';
    avatar.textContent = role === 'user' ? 'You' : 'AI';

    const bubble = document.createElement('div');
    bubble.className = 'bubble';
    const p = document.createElement('p');
    p.textContent = text;
    bubble.appendChild(p);

    row.append(avatar, bubble);
    messagesEl.appendChild(row);
    scrollToBottom();
    return { row, bubble };
  }

  function renderSources(bubble, data) {
    const sources = data.sources || [];
    if (sources.length === 0 && !data.notice) return;

    const meta = document.createElement('div');
    meta.className = 'meta';

    if (sources.length > 0) {
      const row = document.createElement('div');
      row.className = 'sources';
      sources.forEach((src) => {
        const chip = document.createElement('span');
        chip.className = 'source';
        const score = src.score != null ? ` · ${Number(src.score).toFixed(2)}` : '';
        chip.textContent = src.file + score;
        chip.title = src.title;
        row.appendChild(chip);
      });
      meta.appendChild(row);

      // Show the exact retrieved chunks so the answer can be checked.
      const details = document.createElement('details');
      details.className = 'chunk-details';
      const summary = document.createElement('summary');
      summary.textContent = `Show retrieved chunks (${sources.length})`;
      details.appendChild(summary);

      sources.forEach((src, index) => {
        const item = document.createElement('div');
        item.className = 'chunk-item';

        const head = document.createElement('div');
        head.className = 'chunk-head';
        const name = document.createElement('span');
        name.textContent = `[${index + 1}] ${src.file} · chunk ${src.chunk + 1}`;
        head.appendChild(name);
        if (src.score != null) {
          const score = document.createElement('span');
          score.className = 'chunk-score';
          score.textContent = `score ${Number(src.score).toFixed(3)}`;
          head.appendChild(score);
        }
        item.appendChild(head);

        const text = document.createElement('p');
        text.className = 'chunk-text';
        text.textContent = src.preview + (src.preview.length >= 220 ? '…' : '');
        item.appendChild(text);

        details.appendChild(item);
      });
      meta.appendChild(details);
    }

    if (data.notice) {
      const notice = document.createElement('div');
      notice.className = 'notice';
      notice.textContent = data.notice;
      meta.appendChild(notice);
    }

    bubble.appendChild(meta);
    scrollToBottom();
  }

  function addFeedback(bubble, question) {
    const feedback = document.createElement('div');
    feedback.className = 'feedback';
    const label = document.createElement('span');
    label.className = 'thanks';
    label.textContent = 'Was this helpful?';

    const sendFeedback = async (helpful, chosenBtn) => {
      try {
        await fetch('/api/feedback', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ question, helpful }),
        });
      } catch (_) {
        // feedback is optional
      }
      feedback.querySelectorAll('button').forEach((b) => { b.disabled = true; });
      chosenBtn.classList.add('chosen');
      label.textContent = 'Thanks for the feedback.';
    };

    const up = document.createElement('button');
    up.type = 'button';
    up.textContent = 'Helpful';
    up.addEventListener('click', () => sendFeedback(true, up));

    const down = document.createElement('button');
    down.type = 'button';
    down.textContent = 'Not helpful';
    down.addEventListener('click', () => sendFeedback(false, down));

    feedback.append(label, up, down);
    bubble.appendChild(feedback);
    scrollToBottom();
  }

  function addBotAnswer(data, question) {
    const { bubble } = addMessage('bot', data.answer);
    renderSources(bubble, data);
    addFeedback(bubble, question);
  }

  async function ask(question) {
    const q = question.trim();
    if (!q || sendBtn.disabled) return;

    const welcome = document.getElementById('welcome');
    if (welcome) welcome.remove();
    if (suggestionsEl) suggestionsEl.classList.add('visible');

    addMessage('user', q);
    input.value = '';
    sendBtn.disabled = true;

    const thinking = addMessage('bot', window.RAG.aiReady ? 'Searching the help docs...' : 'Searching...');
    thinking.row.classList.add('thinking');

    try {
      const res = await fetch('/api/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: q }),
      });
      const data = await res.json();
      thinking.row.remove();

      if (!res.ok) {
        addMessage('bot', data.error || 'Something went wrong. Please try again.');
        return;
      }
      addBotAnswer(data, q);
    } catch (err) {
      thinking.row.remove();
      addMessage('bot', 'Could not reach the server. Check that the app is running and try again.');
    } finally {
      sendBtn.disabled = false;
      input.focus();
    }
  }

  form.addEventListener('submit', (event) => {
    event.preventDefault();
    ask(input.value);
  });

  if (suggestionsEl) {
    suggestionsEl.addEventListener('click', (event) => {
      const btn = event.target.closest('.suggestion');
      if (btn) ask(btn.textContent);
    });
  }

  messagesEl.addEventListener('click', (event) => {
    const card = event.target.closest('.suggestion-card');
    if (card) ask(card.querySelector('span').textContent);
  });

  if (reindexBtn) {
    reindexBtn.addEventListener('click', async () => {
      reindexBtn.disabled = true;
      reindexMsg.textContent = 'Embedding chunks... this can take a few seconds.';
      try {
        const res = await fetch('/api/ingest', { method: 'POST' });
        const data = await res.json();
        if (!res.ok) {
          reindexMsg.textContent = data.error || 'Could not rebuild the index.';
        } else {
          statChunks.textContent = data.stats.chunks;
          statSources.textContent = data.stats.sources;
          reindexMsg.textContent = `Done: ${data.stats.chunks} chunks from ${data.stats.sources} docs.`;
        }
      } catch (err) {
        reindexMsg.textContent = 'Could not reach the server.';
      } finally {
        reindexBtn.disabled = false;
      }
    });
  }
})();
