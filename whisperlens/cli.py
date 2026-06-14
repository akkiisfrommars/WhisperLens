import argparse
import os
from whisperlens.core import WhisperLens

def main():
    parser = argparse.ArgumentParser(description="WhisperLens: AI-powered tool that translates spoken language directly into stylized visual poetry.")
    parser.add_argument("audio_file", help="Path to the audio file (e.g., .wav, .mp3).")
    parser.add_argument("--openai-api-key", help="Your OpenAI API key.", default=os.environ.get("OPENAI_API_KEY"))

    args = parser.parse_args()

    if not args.openai_api_key:
        print("Error: OpenAI API key not provided. Set the OPENAI_API_KEY environment variable or use the --openai-api-key flag.")
        return

    if not os.path.exists(args.audio_file):
        print(f"Error: Audio file not found at {args.audio_file}")
        return

    lens = WhisperLens(openai_api_key=args.openai_api_key)
    poetic_text, image_url = lens.process_audio_and_generate_visual_poetry(args.audio_file)

    if poetic_text and image_url:
        print(f"\nGenerated Visual Poetry:\nPoetic Phrase: {poetic_text}\nImage URL: {image_url}")
    elif poetic_text:
        print(f"\nGenerated Visual Poetry:\nPoetic Phrase: {poetic_text}\nImage generation failed.")
    else:
        print("\nFailed to generate visual poetry.")

if __name__ == "__main__":
    main()
