import os
import asyncio
import numpy as np
import scipy.io.wavfile as wav
import requests
import torch
import edge_tts
import uuid
from transformers import AutoProcessor, VoxtralRealtimeForConditionalGeneration
from mistral_common.tokens.tokenizers.audio import Audio

MODEL_ID = "mistralai/Voxtral-Mini-4B-Realtime-2602"
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "llama3.2:latest"

def pick_device_and_dtype():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        # Voxtral pref. per schede recenti, altrimenti float16
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32
    return device, dtype

class VoiceAssistantCore:
    def __init__(self):
        self.device, self.dtype = pick_device_and_dtype()
        print(f"[*] Inizializzazione Core | Device: {self.device.upper()} | DType: {self.dtype}")
        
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
            
        self.messages = [
            {"role": "system", "content": "Sei un assistente AI vocale utile e conciso. Rispondi in italiano in modo breve e amichevole. Le tue risposte verranno lette da un sintetizzatore vocale, quindi evita elenchi complessi o formattazione markdown."}
        ]
        print("[*] Core pronto!")

    def transcribe_audio(self, wav_path):
        """Prende un file audio in input e restituisce il testo trascritto."""
        if not wav_path or not os.path.exists(wav_path):
            return ""
            
        print("[*] Trascrizione in corso...")
        try:
            audio = Audio.from_file(wav_path, strict=False)
            audio.resample(self.processor.feature_extractor.sampling_rate)
            
            inputs = self.processor(audio.audio_array, return_tensors="pt")
            inputs = {k: v.to(self.device, dtype=self.dtype if v.is_floating_point() else None) for k, v in inputs.items()}
            
            with torch.inference_mode():
                outputs = self.stt_model.generate(**inputs, max_new_tokens=256)
                
            text = self.processor.batch_decode(outputs, skip_special_tokens=True)[0]
            return text.strip()
        except Exception as e:
            print(f"[!] Errore STT: {e}")
            return ""

    def query_llm(self, user_text):
        """Invia il testo a Ollama e restituisce la stringa di risposta."""
        if not user_text.strip():
            return "Non ho sentito la tua richiesta."
            
        print(f"[*] Generazione risposta testuale (Ollama: {OLLAMA_MODEL})...")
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
            print("[!] ERRORE: Impossibile connettersi ad Ollama (verificare sia in esecuzione).")
            return "Ooops, non riesco a connettermi ad Ollama. Assicurati che sia in esecuzione."
        except Exception as e:
            print(f"[!] Errore Ollama: {e}")
            return "Ho avuto un problema durante il ragionamento."

    def generate_speech(self, text):
        """Genera l'audio TTS con edge-tts e ne restituisce il percorso (senza bloccarlo con playsound)."""
        file_id = str(uuid.uuid4())[:8]
        output_file = os.path.abspath(f"temp_res_{file_id}.mp3")
        
        async def _synthesize():
            communicate = edge_tts.Communicate(text, "it-IT-IsabellaNeural")
            await communicate.save(output_file)
            
        try:
            asyncio.run(_synthesize())
            return output_file
        except Exception as e:
            print(f"[!] Errore nella sintesi TTS: {e}")
            return None
