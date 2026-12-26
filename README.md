# Podcast mastering for macOS

`master.py` cleans up a raw WAV or MP3 and saves a 48 kHz, 24-bit mono WAV of the same length. It uses ClearVoice to reduce background noise, evens out the voice and adds a little room reverb. Once you've downloaded the model, everything runs offline. ClearVoice uses Metal on supported Macs and falls back to the CPU.

## One-time setup

Install Apple's Command Line Tools, FFmpeg and uv. Run these commands from the repository root.

```sh
mkdir -p ../Podcast/Lab
uv venv --python 3.11 ../Podcast/Lab/.venv
source ../Podcast/Lab/.venv/bin/activate
uv pip install -r restoration/neural.txt
uv pip install --no-deps clearvoice==0.1.2
python -m restoration.fetch ../Podcast/Lab/models
python -m unittest discover -s restoration -t .
```

## Master a recording

```sh
source ../Podcast/Lab/.venv/bin/activate
./master.py "$HOME/Downloads/episode.wav" -o "$HOME/Downloads/episode-final.wav"
```

The script keeps the original and won't overwrite an existing file. Omit `-o` to save the master beside the recording. Allow about 5 GB of temporary space per hour of audio.

The master targets −19 LUFS and keeps true peaks at or below −1 dBTP. The log shows stage timings, estimated time left in each streaming pass, output path, measured levels, duration and total processing time.

The default blend is 85% ClearVoice and 15% original audio, matched for speech level before the adaptive EQ. Use `--clearvoice-mix 1` for the previous fully processed sound or `--clearvoice-mix 0` to skip ClearVoice and keep the rest of the chain.

## Repeat a master

By default the combined pipeline keeps the isolated voice in `../Podcast/Lab/.cache/clearvoice` (about 690 MB per hour per device). This is local audio. Delete that folder to reclaim space. Use `--no-cache` to skip both reads and writes or `--cache-dir PATH` to choose the location. Changing the blend or EQ reuses the same voice render.

Use `--device cpu` to force CPU processing or `--device mps` to require Metal. The default `auto` retries on CPU if Metal inference fails.

## Try a minute first

We tuned the EQ on one recording. Pick a minute with both quiet and loud speech. If the voice sounds too bassy, try `--strength 0.5` to halve the finishing EQ. Use `--strength 0` to hear the same master without it.

For a thin recording, try `--adaptive-body`. This experimental option measures the low end during the existing profile pass and adds a single correction for the whole recording in the finishing filter. The default remains off. Compare at equal loudness.

[Listening notes and EQ comparisons](LISTENING.md) · [Restoration guide in Portuguese](RESTAURACAO.md)
