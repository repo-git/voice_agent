# Goal Description

Trasformare il Voice Chatbot basato su riga di comando (CLI) in un'applicazione web con interfaccia utente utilizzando il framework **Gradio**. L'interfaccia avrà la registrazione vocale a sinistra e la finestra di chat a destra, permettendo all'utente di interagire sia testualmente che vocalmente.

## User Review Required

> [!IMPORTANT]
> L'audio generato (la voce del bot) non verrà più riprodotto dal server locale usando `playsound`, ma verrà rimandato al browser dell'utente utilizzando la funzione di `autoplay` di Gradio. Questo è molto più sicuro ed evita i precedenti errori di *Permission Denied*.

## Proposed Changes

Per permetterne lo sviluppo in più sessioni, divideremo il lavoro in fasi architetturali e di UI.

### 1. Refactoring del Backend
Attualmente, la logica di trascrizione e generazione è fusa con l'input della riga di comando (es. `input("Premi invio per parlare")` e `sounddevice`). È necessario separarla.

#### [NEW] `core.py` (o refactoring di `voice_chatbot.py`)
- Creeremo una classe `VoiceAssistantCore` (scorporata dal loop `while True`).
- Esporrà tre metodi puliti testabili separatamente:
  - `transcribe_audio(audio_path)`: Riceve un percorso file e usa Voxtral per restituire testo.
  - `get_llm_response(text)`: Mantiene lo storico messaggi e interroga Ollama.
  - `generate_speech(text)`: Crea un file mp3 temporaneo con `edge-tts` e ne restituisce il percorso senza riprodurlo.

### 2. Sviluppo dell'Interfaccia (Gradio)

#### [NEW] `app.py`
Lo script che avvierà il server web locale di Gradio. 
Implementerà il layout richiesto con il costrutto `gr.Blocks()`:

- **Colonna Sinistra (Input Vocale):** 
  Utilizzeremo il componente `gr.Audio(sources=["microphone"], type="filepath", label="Parla con l'assistente")`. Questo blocco ha già i controlli grafici integrati standard di navigazione web per Iniziare, Stoppare e Pulire la registrazione.
- **Colonna Destra (Chat Storico e Input Testuale):**
  - Componente `gr.Chatbot(label="Conversazione", type="messages")`.
  - Componente `gr.Textbox(label="Scrivi un messaggio e premi Invio")`.
- **Componente Invisibile (Output Vocale):**
  - Un componente `gr.Audio(autoplay=True, visible=False)` che riceverà l'MP3 generato alla fine del turno e lo farà ascoltare.

### 3. Logica Eventi Allaccia-UI
In `app.py` definiremo le funzioni che scattano agli eventi dell'utente:
- Quando l'utente registra un audio -> Manda a STT -> Manda in chat utente -> Chiama LLM -> Manda in chat bot -> Chiama TTS -> Avvia AutoPlay browser.
- Quando l'utente invia un testo -> Manda in chat utente -> Chiama LLM -> Manda in chat bot -> Chiama TTS -> Avvia AutoPlay browser.

## Open Questions

Non ci sono impedimenti tecnici al momento; la libreria Gradio è già in fase di download.

## Verification Plan

### Test Manuali (Browser)
1. Avvio di `python app.py`.
2. Autorizzare l'uso del microfono da parte del browser tramite `localhost`.
3. Registrare l'audio -> Controllare che il timer dell'audio inizi correttamente.
4. Arrestare la registrazione -> Controllare che l'interfaccia carichi la risposta e avvii automaticamente l'audio di ritorno.
5. Inviare un testo scritto -> Ripetere la fase 4.
