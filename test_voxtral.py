import torch
import os
from huggingface_hub import hf_hub_download
from mistral_common.tokens.tokenizers.audio import Audio
from transformers import AutoProcessor, VoxtralRealtimeForConditionalGeneration

# Configurazione del modello
MODEL_ID = "mistralai/Voxtral-Mini-4B-Realtime-2602"

def main():
    # 1. Rilevamento Device e DType
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if device == "cuda":
        # BF16 è preferito se supportato, altrimenti FP16
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        # Su CPU usiamo FP32 per stabilità
        dtype = torch.float32

    print(f"[*] Utilizzo Device: {device.upper()}")
    print(f"[*] Utilizzo DType: {dtype}")

    # 2. Caricamento del Processor e del Modello
    print("[*] Caricamento processor e modello in corso... (Potrebbe richiedere tempo la prima volta)")
    
    try:
        processor = AutoProcessor.from_pretrained(MODEL_ID)
        
        # Carichiamo il modello con device_map="auto" se CUDA è disponibile
        model_args = {
            "torch_dtype": dtype,
            "low_cpu_mem_usage": True
        }
        
        if device == "cuda":
            model_args["device_map"] = "auto"
            
        model = VoxtralRealtimeForConditionalGeneration.from_pretrained(
            MODEL_ID,
            **model_args
        )
        
        if device == "cpu":
            model.to(device)
            
    except Exception as e:
        print(f"[!] Errore durante il caricamento del modello: {e}")
        return

    # 3. Download di un file audio di esempio da Hugging Face
    print("[*] Download file audio di test...")
    try:
        sample_file = hf_hub_download(
            repo_id="patrickvonplaten/audio_samples",
            filename="bcn_weather.mp3",
            repo_type="dataset",
        )
    except Exception as e:
        print(f"[!] Errore durante il download dell'audio: {e}")
        return

    # 4. Processamento Audio
    print("[*] Pre-processing audio...")
    try:
        audio = Audio.from_file(sample_file, strict=False)
        # Resampling alla frequenza richiesta dal modello
        audio.resample(processor.feature_extractor.sampling_rate)
        
        # Preparazione degli input per il modello
        inputs = processor(audio.audio_array, return_tensors="pt")
        # Castiamo i tensori floating-point al dtype corretto per evitare errori di mismatch
        inputs = {k: v.to(device, dtype=dtype if v.is_floating_point() else None) for k, v in inputs.items()}
    except Exception as e:
        print(f"[!] Errore durante il processamento audio: {e}")
        return

    # 5. Generazione Trascrizione
    print("[*] Generazione trascrizione in corso...")
    try:
        with torch.inference_mode():
            outputs = model.generate(**inputs, max_new_tokens=256)

        text = processor.batch_decode(outputs, skip_special_tokens=True)[0]
        
        print("\n" + "="*30)
        print("RISULTATO VERIFICA")
        print("="*30)
        print(f"Trascrizione: {text}")
        print("="*30 + "\n")
        
    except Exception as e:
        print(f"[!] Errore durante la generazione: {e}")

if __name__ == "__main__":
    main()