import whisper
import openai
from PIL import Image
import torch
import io
import os

class WhisperLens:
    def __init__(self, openai_api_key):
        self.whisper_model = whisper.load_model("base")
        openai.api_key = openai_api_key
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def transcribe_audio(self, audio_path):
        """Transcribes audio file to text."""
        result = self.whisper_model.transcribe(audio_path)
        return result["text"]

    def generate_poetic_text(self, spoken_text):
        """Uses an LLM to rephrase spoken text into poetic language."""
        prompt = f"Rephrase the following spoken text into a short, evocative, and poetic phrase, capturing its essence: \n\n\"{spoken_text}\"\n\nPoetic phrase:"
        try:
            response = openai.ChatCompletion.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a poet transforming everyday speech into beautiful, concise verses."}, 
                    {"role": "user", "content": prompt}
                ],
                max_tokens=50,
                temperature=0.7
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"Error generating poetic text: {e}")
            return spoken_text # Fallback to original text

    def generate_image_from_text(self, text_prompt):
        """Generates an image using a diffusion model based on the text prompt."""
        try:
            response = openai.Image.create(
                prompt=text_prompt,
                n=1,
                size="512x512",
                response_format="url"
            )
            image_url = response['data'][0]['url']
            return image_url
        except Exception as e:
            print(f"Error generating image: {e}")
            return None

    def process_audio_and_generate_visual_poetry(self, audio_path):
        """Orchestrates the entire process from audio to visual poetry."""
        spoken_text = self.transcribe_audio(audio_path)
        print(f"Spoken Text: {spoken_text}")
        poetic_text = self.generate_poetic_text(spoken_text)
        print(f"Poetic Text: {poetic_text}")
        image_url = self.generate_image_from_text(poetic_text)
        return poetic_text, image_url
