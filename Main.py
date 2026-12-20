import os
import subprocess
import sys
import urllib.request
import zipfile
import json
import numpy as np
packages = [
    "numpy",
    "onnxruntime",
    "soundfile",
    "sounddevice",
    "phonemizer",
    "espeakng-loader"
]
subprocess.run(
    [sys.executable, "-m", "pip", "install", *packages],
    check=True
)
import soundfile as sf
import sounddevice as sd
import onnxruntime as ort

from phonemizer.backend import EspeakBackend
from phonemizer.backend.espeak.wrapper import EspeakWrapper
import espeakng_loader

model_url = "https://codingal.s3.ap-south-1.amazonaws.com/media/blackops/lesson-plan-assets/M6_model_kitten-tts-micro-ee18.zip"

folder = "models/kitten-tts-micro"

if not os.path.exists(folder + "/config.json"):
    print("Downloading AI voice model...")
    os.makedirs("models", exist_ok=True)
    downloaded_file, _ = urllib.request.urlretrieve(model_url)
    with zipfile.ZipFile(downloaded_file, "r") as model_zip:
        model_zip.extractall("models")
    print("Model downloaded successfully!")

EspeakWrapper.set_library(espeakng_loader.get_library_path())
EspeakWrapper.set_data_path(espeakng_loader.get_data_path())

phonemizer = EspeakBackend(
    language="en-us",
    preserve_punctuation=True,
    with_stress=True
)

with open(folder + "/config.json", "r") as file:
    config = json.load(file)

voices = np.load(folder + "/voices.npz")
model = ort.InferenceSession(
    folder + "/" + config["model_file"]
)

symbols = "$;:,.!?¡¿—…\"«»\"\" ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyzɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ"

tokens = {}

for number, symbol in enumerate(symbols):
    tokens[symbol] = number

print("\nSTIRY NARRATOE")
print("Available voices:", list(config["voice_aliases"].keys()))

voice = input("Choose a voice (Enter for Luna): ").strip().title()

if voice not in config["voice_aliases"]:
    voice = "Luna"

speed = input("Choose speed (slow, normal, fast): ").lower()
if speed =="slow":
    speed = 0.8
elif speed =="fast":
    speed = 1.3
else:
    speed = 1.0


print("\nEnter your story.")
print("Press Enter on an empty line when finifshed.")

story_lines = []
while True:
    line = input()
    if line == "":
        break
    story_lines.append(line)
story = " ".join(story_lines)

def generate_speech(sentence):
    sounds = phonemizer.phonemize([sentence])[0]
    sounds = " ".join(sounds.split())
    ids = [0]

    for character in sounds:
        if character in tokens:
            ids.append(tokens[character])
    ids.append(0)
    style_number = config["voice_aliases"][voice]
    style = voices[style_number][min(len(sentence), 399)][None]

    audio, lengths = model.run(
        None,
        {
            "input_ids": np.array([ids], dtype=np.int64),
            "style": style,
            "speed": np.array([speed], dtype=np.float32)
        }
    )
    return np.ravel(audio).astype(np.float32)

print("\nGenerating your audiobook...")

sentences = story.split(". ")

audio_parts = []

for sentence in sentences:
    if sentence.strip() == "":
        continue
    audio = generate_speech(sentence)
    audio_parts.append(audio)
    pause = np.zeros(9600, dtype=np.float32)
    audio_parts.append(pause)

final_audio = np.concatenate(audio_parts)
filename = "my_audiobook.wav"
sf.write(filename, final_audio, 24000)
print("\nAudiobook saved successfully!")
print("File:", filename)
print("\nPlaying your audiobook...")
sd.play(final_audio, 24000)
sd.wait()
print("Finished!")