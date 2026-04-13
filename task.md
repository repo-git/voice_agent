# Gradio UI Integration Tasks

- [x] 1. **Backend Refactoring**: Creare `core.py` estraendo la logica STT (Voxtral), LLM (Ollama) e TTS (edge-tts) dall'attuale `voice_chatbot.py`.
- [x] 2. **Backend Refactoring**: Garantire che `core.py` sia testabile in modo indipendente e privo di input/output bloccanti sulla shell.
- [x] 3. **Interfaccia UI (Gradio)**: Creare `app.py` e modellare la UI con il layout richiesto (pulsanti registrazione a sinistra, storico conversazione e testo input a destra).
- [x] 4. **Integrazione**: Connettere il flow *Gradio Audio -> Voxtral STT -> Gradio Chatbot*.
- [x] 5. **Integrazione**: Connettere il workflow testuale *Gradio TextBox -> Ollama LLM -> Gradio Chatbot*.
- [x] 6. **Integrazione Voce di Ritorno**: Generare audio con edge-tts ad ogni risposta di Ollama e passarlo al player auto-play invisibile di Gradio.
- [ ] 7. **Test End-to-End**: Verificare flussi hardware e l'accelerazione CUDA sul browser.
