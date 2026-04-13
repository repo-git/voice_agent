import gradio as gr
from core import VoiceAssistantCore

print("="*50)
print("Avvio Voice Chatbot Gradio...")
print("="*50)

# Inizializzo l'assistente (il core che carica CPU/CUDA, STT e Ollama)
assistant = VoiceAssistantCore()

def process_audio(audio_path, chat_history):
    """
    Gestisce il flusso vocale: (1) Audio -> (2) Testo Trascritto -> (3) Risultato LLM -> (4) Audio MP3
    Restituisce 3 output per poter ripulire anche il registratore.
    """
    if chat_history is None:
        chat_history = []

    # Previeni loop infiniti quando l'input audio viene impostato a None (pulizia)
    if not audio_path:
        yield chat_history, None, None
        return
        
    # 1. Trascrizione
    user_text = assistant.transcribe_audio(audio_path)
    
    if not user_text:
        yield chat_history, None, None
        return
        
    # Mostra l'interazione in chat in real-time
    chat_history.append({"role": "user", "content": user_text})
    chat_history.append({"role": "assistant", "content": "🤔 Ci sto pensando..."})
    yield chat_history, None, None
    
    # 2. Richiesta a LLM
    bot_response = assistant.query_llm(user_text)
    chat_history[-1]["content"] = bot_response
    yield chat_history, None, None
    
    # 3. Generazione TTS
    audio_output_path = assistant.generate_speech(bot_response)
    
    # Fine turno, riproduci audio e pulisci il microfono
    yield chat_history, audio_output_path, None

def process_text(user_text, chat_history):
    """
    Gestisce il flusso testuale (LLM -> TTS).
    Restituisce 3 output per poter ripulire anche il TextBox.
    """
    if chat_history is None:
        chat_history = []

    if not user_text.strip():
        yield chat_history, None, ""
        return
        
    chat_history.append({"role": "user", "content": user_text})
    chat_history.append({"role": "assistant", "content": "🤔 Ci sto pensando..."})
    yield chat_history, None, "" # Pulisce la barra subito
    
    bot_response = assistant.query_llm(user_text)
    chat_history[-1]["content"] = bot_response
    yield chat_history, None, ""
    
    audio_output_path = assistant.generate_speech(bot_response)
    yield chat_history, audio_output_path, ""


# === STRUTTURA UI (Gradio Blocks) ===
with gr.Blocks(title="Voice Agent") as demo:
    gr.Markdown("# 🎙️ Assistente Vocale AI (Gradio)")
    gr.Markdown("Questa UI comunica con **Voxtral (Locale STT)** e **Ollama (Locale LLM)**.")
    
    with gr.Row():
        # --- COLONNA SINISTRA (Input) ---
        with gr.Column(scale=1):
            gr.Markdown("### Input Vocale")
            # Componente Audio Gradio con UI per registrazione ("sources"):
            audio_input = gr.Audio(sources=["microphone"], type="filepath", label="Registra la tua voce")
            
            gr.Markdown("---")
            gr.Markdown("### Note")
            gr.Markdown("Usa i controlli dell'audio (Record/Stop) per interagire vocalmente. Una volta terminata la registrazione, il bot la processi automaticamente.")
            
        # --- COLONNA DESTRA (Chat) ---
        with gr.Column(scale=2):
            gr.Markdown("### Chat")
            chatbot_ui = gr.Chatbot(label="Storico Conversazione", height=500)
            text_input = gr.Textbox(label="Oppure digita qui il tuo messaggio", placeholder="Scrivi e premi Invio...", lines=1)
            
    # Componente audio che riceve il file TTS dal backend e lo esegue automaticamente
    audio_output = gr.Audio(label="Audio Risposta", visible=True, interactive=False, autoplay=True)

    # === BINDING EVENTI ===
    # Quando la modifica dell'audio finisce (es: l'utente preme stop)
    # Nota: su gradio > 4.x 'stop_recording' è preferibile per i microfoni.
    audio_input.stop_recording(
        fn=process_audio,
        inputs=[audio_input, chatbot_ui],
        outputs=[chatbot_ui, audio_output, audio_input]
    )
    # Evento catch-all se ricarica/chiude l'audio
    audio_input.change(
        fn=process_audio,
        inputs=[audio_input, chatbot_ui],
        outputs=[chatbot_ui, audio_output, audio_input]
    )
    
    text_input.submit(
        fn=process_text,
        inputs=[text_input, chatbot_ui],
        outputs=[chatbot_ui, audio_output, text_input]
    )

if __name__ == "__main__":
    # La coda(queue) è utile per task multi step col yield (come in process_audio)
    demo.queue().launch(server_name="127.0.0.1", server_port=7860)
