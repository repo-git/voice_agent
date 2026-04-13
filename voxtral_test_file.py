import torch

from huggingface_hub import hf_hub_download
from mistral_common.tokens.tokenizers.audio import Audio
from transformers import AutoProcessor, VoxtralRealtimeForConditionalGeneration


MODEL_ID = "mistralai/Voxtral-Mini-4B-Realtime-2602"


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32

    print(f"Device: {device}")
    print(f"DType: {dtype}")

    processor = AutoProcessor.from_pretrained(MODEL_ID)

    if device == "cuda":
        model = VoxtralRealtimeForConditionalGeneration.from_pretrained(
            MODEL_ID,
            torch_dtype=dtype,
            device_map="auto",
        )
    else:
        model = VoxtralRealtimeForConditionalGeneration.from_pretrained(
            MODEL_ID,
            torch_dtype=dtype,
        )
        model.to(device)

    sample_file = hf_hub_download(
        repo_id="patrickvonplaten/audio_samples",
        filename="bcn_weather.mp3",
        repo_type="dataset",
    )

    audio = Audio.from_file(sample_file, strict=False)
    audio.resample(processor.feature_extractor.sampling_rate)

    inputs = processor(audio.audio_array, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.inference_mode():
        outputs = model.generate(**inputs)

    text = processor.batch_decode(outputs, skip_special_tokens=True)[0]
    print(text)


if __name__ == "__main__":
    main()