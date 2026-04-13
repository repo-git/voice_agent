import os
import sys
import queue
import asyncio
import numpy as np
import sounddevice as sd
import scipy.io.wavfile as wav
import requests
import torch
import edge_tts
import time
import uuid
from playsound import playsound
from transformers import AutoProcessor, VoxtralRealtimeForConditionalGeneration
from mistral_common.tokens.tokenizers.audio import Audio

# ================= Configurazione =================
MODEL_ID = "mistralai/Voxtral-Mini-4B-Realtime-2602"
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "llama3.2:latest"  # Assicurati di averlo scaricato con 'ollama run llama3.2'

SAMPLE_RATE = 16000
CHANNELS = 1
# ==================================================

def pick_device_and_dtype():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32
    return device, dtype

class Chatbot:
    def __init__(self):
        self.device, self.dtype = pick_device_and_dtype()
        print("\n" + "="*40)
        print("[*] Inizializzazione Assistente Vocale...")
        print(f"[*] Device: {self.device.upper()} | DType: {self.dtype}")
        
        # 1. Carico i modelli STT (Voxtral)
        print("[*] Caricamento modello vocale locale (Voxtral)...")
        self.processor = AutoProcessor.from_pretrained(MODEL_ID)
        
        model_args = {"torch_dtype": self.dtype, "low_cpu_mem_usage": True}
        if self.device == "cuda":
            model_args["device_map"] = "auto"
            
        self.stt_model = VoxtralRealtimeForConditionalGeneration.from_pretrained(
            MODEL_ID, **model_args
        )
        if self.device == "cpu":
            self.stt_model.to(self.device)
            
        # 2. Inizializzo la memoria per l'LLM
        self.messages = [
            {"role": "system", "content": "Sei un assistente AI vocale utile e conciso. Rispondi in italiano in modo breve e amichevole. Le tue risposte verranno lette da un sintetizzatore vocale, quindi evita elenchi complessi o formattazione markdown."}
        ]
        print("[*] Assistente pronto!")
        print("="*40)

    def record_audio(self):
        """Registra l'audio dal microfono finché l'utente non preme Invio."""
        q = queue.Queue()
        recording = [True]

        def callback(indata, frames, time, status):
            if status:
                print(status, file=sys.stderr)
            if recording[0]:
                q.put(indata.copy())

        print("\n🎤 PREMI INVIO PER PARLARE...")
        input() 
        print("🔴 Registrazione in corso... (Premi INVIO per terminare)")
        
        stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS, callback=callback)
        with stream:
            input() 
            recording[0] = False
            
        print("✅ Registrazione completata.")
        
        data = []
        while not q.empty():
            data.append(q.get())
            
        if not data:
            return None
            
        audio_data = np.concatenate(data, axis=0)
        wav_path = "temp_input.wav"
        wav.write(wav_path, SAMPLE_RATE, audio_data)
        return wav_path

    def transcribe(self, wav_path):
        """Usa Voxtral per convertire audio in testo."""
        print("[*] Trascrizione in corso...")
        audio = Audio.from_file(wav_path, strict=False)
        audio.resample(self.processor.feature_extractor.sampling_rate)
        
        inputs = self.processor(audio.audio_array, return_tensors="pt")
        # Castiamo al dtype corretto (BFloat16/Float16) solo i tensori floating-point
        inputs = {k: v.to(self.device, dtype=self.dtype if v.is_floating_point() else None) for k, v in inputs.items()}
        
        with torch.inference_mode():
            outputs = self.stt_model.generate(**inputs, max_new_tokens=256)
            
        text = self.processor.batch_decode(outputs, skip_special_tokens=True)[0]
        return text.strip()

    def query_llm(self, user_text):
        """Interroga Ollama locale per ottenere la risposta del bot."""
        print("[*] Generazione risposta (Ollama interroga:  " + OLLAMA_MODEL + ")...")
        self.messages.append({"role": "user", "content": user_text})
        
        payload = {
            "model": OLLAMA_MODEL,
            "messages": self.messages,
            "stream": False
        }
        
        try:
            response = requests.post(OLLAMA_URL, json=payload)
            response.raise_for_status()
            data = response.json()
            reply_text = data['message']['content'].strip()
            self.messages.append({"role": "assistant", "content": reply_text})
            return reply_text
        except requests.exceptions.ConnectionError:
            print("[!] ERRORE: Assicurati che Ollama sia in esecuzione (es. apri l'app Ollama).")
            return "Scusa, non riesco a connettermi al mio cervello Ollama."
        except Exception as e:
            print(f"[!] Errore Ollama: {e}")
            return "Ho avuto un problema durante il ragionamento."

    def speak(self, text):
        """Converte il testo in voce MP3 usando edge-tts e lo riproduce."""
        print(f"\n🔊 Assistente: {text}\n")
        
        # Genero un nome file univoco per evitare errori di permessi Windows (Permission Denied)
        # dovuti a playsound che potrebbe non rilasciare subito il file precendente.
        file_id = str(uuid.uuid4())[:8]
        output_file = f"temp_res_{file_id}.mp3"
        
        async def _synthesize():
            communicate = edge_tts.Communicate(text, "it-IT-IsabellaNeural")
            await communicate.save(output_file)
            
        try:
            asyncio.run(_synthesize())
            playsound(output_file)
            
            # Tentativo di pulizia (opzionale, a volte fallisce su Windows se ancora in uso)
            try:
                os.remove(output_file)
            except:
                pass 
                
        except Exception as e:
            print(f"[!] Errore nella sintesi o riproduzione audio: {e}")

    def run(self):
        # Saluto iniziale (opzionale)
        self.speak("Ciao! Sono pronto ad ascoltarti.")
        
        while True:
            try:
                wav_path = self.record_audio()
                if not wav_path:
                    continue
                    
                user_text = self.transcribe(wav_path)
                print(f"👤 Tu: {user_text}")
                
                # Se la trascrizione fallisce o è vuota (es. silenzio)
                if not user_text or len(user_text) < 2:
                    print("[!] Nessuna voce rilevata, riprova.")
                    continue
                    
                # Condizione di uscita
                if user_text.lower() in ["esci", "spegni", "stop", "chiudi", "arrivederci", "addio"]:
                    self.speak("D'accordo, spegnimento in corso. Alla prossima!")
                    break
                    
                reply = self.query_llm(user_text)
                self.speak(reply)
                
            except KeyboardInterrupt:
                print("\n[!] Uscita forzata. Ciao!")
                break
            except Exception as e:
                print(f"[!] Errore inaspettato: {e}")

if __name__ == "__main__":
    bot = Chatbot()
    bot.run()
