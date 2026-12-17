(() => {
  const form = document.querySelector('#chat-form');
  const input = document.querySelector('#message-input');
  const sendButton = document.querySelector('#send-button');
  const sendIcon = document.querySelector('#send-icon');
  const loadingIcon = document.querySelector('#loading-icon');
  const messages = document.querySelector('#messages');
  const welcome = document.querySelector('#welcome');
  const scrollArea = document.querySelector('#chat-scroll');
  const history = [];
  let isSending = false;

  const assistantMark = '<svg viewBox="0 0 24 24" class="h-[18px] w-[18px]" fill="none" aria-hidden="true"><path d="M12 2.8v18.4M4.03 7.4l15.94 9.2M4.03 16.6l15.94-9.2" stroke="currentColor" stroke-width="2" stroke-linecap="round"/><circle cx="12" cy="12" r="2" fill="currentColor"/></svg>';

  function scrollToBottom() {
    scrollArea.scrollTo({ top: scrollArea.scrollHeight, behavior: 'smooth' });
  }

  function showConversation() {
    welcome.classList.add('hidden');
    messages.classList.remove('hidden');
  }

  function setSending(value) {
    isSending = value;
    sendButton.disabled = value;
    input.disabled = value;
    sendIcon.classList.toggle('hidden', value);
    loadingIcon.classList.toggle('hidden', !value);
  }

  function addUserMessage(text) {
    const row = document.createElement('div');
    row.className = 'message-row user';
    const body = document.createElement('div');
    body.className = 'min-w-0';
    const meta = document.createElement('p');
    meta.className = 'message-meta text-right';
    meta.textContent = 'You';
    const bubble = document.createElement('div');
    bubble.className = 'message-bubble';
    bubble.textContent = text;
    body.append(meta, bubble);
    row.append(body);
    messages.append(row);
    scrollToBottom();
  }

  function addAssistantMessage(showTyping = false) {
    const row = document.createElement('div');
    row.className = 'message-row assistant';
    const avatar = document.createElement('span');
    avatar.className = 'message-avatar';
    avatar.innerHTML = assistantMark;
    const body = document.createElement('div');
    body.className = 'min-w-0';
    const meta = document.createElement('p');
    meta.className = 'message-meta';
    meta.textContent = 'Blue Star Assistant';
    const bubble = document.createElement('div');
    bubble.className = 'message-bubble';
    if (showTyping) {
      const dots = document.createElement('span');
      dots.className = 'typing-dots';
      dots.setAttribute('aria-label', 'Assistant is thinking');
      dots.innerHTML = '<span></span><span></span><span></span>';
      bubble.append(dots);
    }
    const sourceList = document.createElement('div');
    sourceList.className = 'source-list hidden';
    body.append(meta, bubble, sourceList);
    row.append(avatar, body);
    messages.append(row);
    scrollToBottom();
    return { bubble, sourceList };
  }

  function renderSources(container, sources) {
    container.replaceChildren();
    if (!Array.isArray(sources) || sources.length === 0) {
      container.classList.add('hidden');
      return;
    }
    for (const source of sources) {
      const chip = document.createElement('span');
      chip.className = 'source-chip';
      const label = document.createElement('span');
      const page = source.page ? ` · p. ${source.page}` : '';
      label.textContent = `${source.source || 'Manual'}${page}`;
      chip.append(label);
      container.append(chip);
    }
    container.classList.remove('hidden');
  }

  async function sendMessage(rawMessage) {
    const message = rawMessage.trim();
    if (!message || isSending) return;

    showConversation();
    addUserMessage(message);
    input.value = '';
    input.style.height = 'auto';
    setSending(true);
    const responseParts = [];
    const assistant = addAssistantMessage(true);
    let hasText = false;

    try {
      const response = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'Accept': 'text/event-stream' },
        body: JSON.stringify({ message, history: history.slice(-8) })
      });

      if (!response.ok) {
        let errorMessage = 'The assistant could not answer right now. Please try again.';
        try {
          const payload = await response.json();
          if (payload.error) errorMessage = payload.error;
        } catch (_) { /* Keep the fallback message. */ }
        throw new Error(errorMessage);
      }
      if (!response.body) throw new Error('Streaming is not supported by this browser.');

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let completed = false;
      let streamError = '';

      function handleEvent(rawEvent) {
        const data = rawEvent.split('\n')
          .filter(line => line.startsWith('data:'))
          .map(line => line.slice(5).trim())
          .join('\n');
        if (!data) return;
        let event;
        try { event = JSON.parse(data); } catch (_) { return; }
        if (typeof event.token === 'string') {
          if (!hasText) {
            assistant.bubble.replaceChildren();
            hasText = true;
          }
          responseParts.push(event.token);
          assistant.bubble.textContent = responseParts.join('');
          scrollToBottom();
        }
        if (event.done) {
          completed = true;
          renderSources(assistant.sourceList, event.sources);
        }
        if (event.error) streamError = event.error;
      }

      while (true) {
        const { value, done } = await reader.read();
        buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
        const events = buffer.split('\n\n');
        buffer = events.pop() || '';
        for (const event of events) handleEvent(event);
        if (done) break;
      }
      if (buffer.trim()) handleEvent(buffer);
      if (streamError) throw new Error(streamError);
      if (!completed) throw new Error('The response ended before it was complete. Please try again.');

      history.push({ role: 'user', content: message });
      history.push({ role: 'assistant', content: responseParts.join('') });
    } catch (error) {
      const messageText = error instanceof Error ? error.message : 'Something went wrong. Please try again.';
      assistant.bubble.textContent = messageText;
      assistant.bubble.classList.add('border-amber-200', 'bg-amber-50', 'text-amber-900');
      renderSources(assistant.sourceList, []);
    } finally {
      setSending(false);
      input.focus();
      scrollToBottom();
    }
  }

  form.addEventListener('submit', event => {
    event.preventDefault();
    sendMessage(input.value);
  });

  input.addEventListener('input', () => {
    input.style.height = 'auto';
    input.style.height = `${Math.min(input.scrollHeight, 144)}px`;
  });

  input.addEventListener('keydown', event => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      form.requestSubmit();
    }
  });

  document.querySelectorAll('[data-prompt]').forEach(button => {
    button.addEventListener('click', () => sendMessage(button.dataset.prompt || ''));
  });

  document.querySelector('#new-chat').addEventListener('click', () => {
    if (isSending) return;
    history.length = 0;
    messages.replaceChildren();
    messages.classList.add('hidden');
    welcome.classList.remove('hidden');
    input.value = '';
    input.focus();
    closeSidebar();
  });

  const sidebar = document.querySelector('#sidebar');
  const backdrop = document.querySelector('#sidebar-backdrop');
  function openSidebar() {
    sidebar.classList.remove('-translate-x-full');
    backdrop.classList.remove('hidden');
  }
  function closeSidebar() {
    sidebar.classList.add('-translate-x-full');
    backdrop.classList.add('hidden');
  }
  document.querySelector('#menu-toggle').addEventListener('click', openSidebar);
  backdrop.addEventListener('click', closeSidebar);

  async function checkHealth() {
    const dots = [document.querySelector('#header-status-dot'), document.querySelector('#sidebar-status-dot')];
    const labels = [document.querySelector('#header-status'), document.querySelector('#sidebar-status')];
    try {
      const response = await fetch('/api/health');
      const status = await response.json();
      const ready = response.ok && status.ready;
      dots.forEach(dot => {
        dot.classList.toggle('bg-emerald-400', ready);
        dot.classList.toggle('bg-amber-400', !ready);
      });
      labels[0].textContent = ready ? 'Assistant ready' : 'Setup needed';
      labels[1].textContent = ready ? 'Manual connected' : 'Manual unavailable';
    } catch (_) {
      dots.forEach(dot => {
        dot.classList.remove('bg-emerald-400');
        dot.classList.add('bg-amber-400');
      });
      labels[0].textContent = 'Service unavailable';
      labels[1].textContent = 'Start the Flask app';
    }
  }

  checkHealth();
  input.focus({ preventScroll: true });
})();
