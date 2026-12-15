# NeuralNoise: The AI Podcast Studio

<p align="center">
    <a href="https://colab.research.google.com/drive/1-1aaRFoxJL03oUn7IB0DcfxFeWq7Vw5n?usp=sharing" alt="Open in Google Colab">
        <img src="https://colab.research.google.com/assets/colab-badge.svg" /></a>
    <a href="https://github.com/badges/shields/pulse" alt="Activity">
        <img src="https://img.shields.io/github/commit-activity/m/leopiney/neuralnoise" /></a>
    <a href="https://pypi.python.org/pypi/neuralnoise" alt="PyPI - Latest version">
        <img src="https://img.shields.io/pypi/v/neuralnoise.svg" /></a>
    <a href="https://pypistats.org/packages/neuralnoise" alt="Latest version">
        <img alt="PyPI - Downloads" src="https://img.shields.io/pypi/dm/neuralnoise"></a>
</p>

<div align="center">
  <img src="./assets/banner.png" alt="NeuralNoise banner" />
</div>

NeuralNoise is an AI-powered podcast studio that uses multiple AI agents working together. These agents collaborate to analyze content, write scripts, and generate audio, creating high-quality podcast content with minimal human input. The team generates a script that the cast team (using a TTS tool of your choice) will then record.

## Features

- 🔍 Content analysis, script generation, and content edition using [AG2](https://github.com/ag2ai/ag2) agents that hand the work off to each other
- 🎭 Three episode formats: a two-host conversation, an interview with an expert, or a single-narrator story
- 🧭 A Content curator that researches a topic on the web and picks the sources for you
- 🖼️ A Media describer that looks at the images and short videos of the articles, so the episode also covers the charts, tables and demos the text leaves out
- 💰 Sponsor breaks: a Sponsors agent writes an ad read that segues from the conversation
- 📝 Show notes (title, description, chapters, key takeaways and tags) from a Post producer
- 🔀 Any LLM: the agents' models are routed through [any-llm](https://github.com/mozilla-ai/any-llm), so they can run on OpenAI, Anthropic, Gemini, Ollama and dozens of other providers
- 📢 High-quality voice synthesis with [ElevenLabs](https://elevenlabs.io/api), or [on your own machine](#local-voices-kokoro-and-qwen3-tts) with Kokoro or Qwen3-TTS, free and without an API key
- 🔉 Audio processing and manipulation with [pydub](https://github.com/jiaaro/pydub)
- 🎵 [Intro and outro music](#music-and-sound-effects), from your files or composed by ElevenLabs from a description, and section transitions
- 📜 Easy way to [manually edit parts of the script](#want-to-edit-the-generated-script) and regenerate the podcast

<p align="center">
    <img src="https://api.star-history.com/svg?repos=leopiney/neuralnoise&type=Date" alt="leopiney/neuralnoise GithubStars history" />
</p>

---

## Examples

| Source | Type | NeuralNoise | Download |
| ---- | ---- | ---- | ---- |
| [What to Make of the NSA Advisory](https://words.filippo.io/nsa-advisory/)                                                                                               | 🌐 Web article | [▶️ Episode](https://github.com/leopiney/neuralnoise/blob/main/examples/pq-crypto/episode.mp4) · [Transcript](https://github.com/leopiney/neuralnoise/blob/main/examples/pq-crypto/transcript.md) | [Link](https://github.com/leopiney/neuralnoise/raw/main/examples/pq-crypto/episode.mp4) |
| [TikTok owner sacks intern for sabotaging AI project](https://www.bbc.com/news/articles/c7v62gg49zro)                                                                    | 🌐 Web article | <video src="https://github.com/user-attachments/assets/e79982c8-bb58-4395-8bce-aa25eee0b5c5" /> | [Link](https://github.com/user-attachments/assets/e79982c8-bb58-4395-8bce-aa25eee0b5c5) |
| [Before you buy a domain name, first check to see if it's haunted](https://www.bryanbraun.com/2024/10/25/before-you-buy-a-domain-name-first-check-to-see-if-its-haunted/)| 🌐 Web article | <video src="https://github.com/user-attachments/assets/53fabfd9-5422-431a-9ed5-6d9dd58de92e" /> | [Link](https://github.com/user-attachments/assets/53fabfd9-5422-431a-9ed5-6d9dd58de92e) |
| [Linus Torvalds Comments On The Russian Linux Maintainers Being Delisted](https://www.phoronix.com/news/Linus-Torvalds-Russian-Devs)                                     | 🌐 Web article | <video src="https://github.com/user-attachments/assets/85671e26-ae06-4152-b6a2-e5aa6916e5b0" /> | [Link](https://github.com/user-attachments/assets/85671e26-ae06-4152-b6a2-e5aa6916e5b0) |
| [Hallo2: Long-Duration and High-Resolution Audio-Driven Portrait Image Animation](https://arxiv.org/pdf/2410.07718v2)                                                    | 📗 PDF | <video src="https://github.com/user-attachments/assets/9bf999f7-59d9-4f04-a2aa-892c4d727a21" /> | [Link](https://github.com/user-attachments/assets/9bf999f7-59d9-4f04-a2aa-892c4d727a21) |
| [Ep17. Welcome Jensen Huang \| BG2 w/ Bill Gurley & Brad Gerstner](https://youtu.be/bUrCR4jQQg8?si=UeF4JQ4rDZJG-l3W)                                                     | 📺 YouTube | <video src="https://github.com/user-attachments/assets/e5ac1c08-46d3-4e8b-bea7-4b30b083dc4b" /> | [Link](https://github.com/user-attachments/assets/e5ac1c08-46d3-4e8b-bea7-4b30b083dc4b) |
| [Notepad++ turns 21](https://learnhub.top/celebrating-21-years-of-notepad-the-legendary-journey-of-our-favorite-text-editor/), [Apple releases M4](https://www.apple.com/newsroom/2024/10/new-macbook-pro-features-m4-family-of-chips-and-apple-intelligence/), [OpenAI Search release](https://openai.com/index/introducing-chatgpt-search/)                                                                    | 🌐 Multiple web articles | <video src="https://github.com/user-attachments/assets/6fea6b51-d75c-4990-9441-3a45118b9ce0" /> | [Link](https://github.com/user-attachments/assets/6fea6b51-d75c-4990-9441-3a45118b9ce0) |

## Objective

The main objective of NeuralNoise is to create a Python package that simplifies the process of generating AI podcasts. It uses any LLM (through any-llm) for content analysis and script generation, and ElevenLabs (or Kokoro and Qwen3-TTS, locally) for text-to-speech conversion.

## Installation

NeuralNoise needs Python 3.11 to 3.13 and [FFmpeg](https://ffmpeg.org/) (used to read and write audio).

1. Install the package:

   ```
   pip install neuralnoise
   ```

   or from source:

   ```
   git clone https://github.com/leopiney/neuralnoise.git
   cd neuralnoise
   pip install .
   ```

2. Create the configuration and set your API keys:

   ```
   nn init
   ```

   It asks about the show, the LLM and the hosts: for each host, its voice provider
   (`elevenlabs`, the default, or [`kokoro` or `qwen`](#local-voices-kokoro-and-qwen3-tts)
   to run on your machine) and a voice of that provider. It writes `neuralnoise.json` and
   asks for the API keys it needs (typed hidden, saved to `.env`): `ELEVENLABS_API_KEY`
   when a host or the composed music uses ElevenLabs, and the key of your LLM's provider
   (`OPENAI_API_KEY` for the default model). any-llm reads each provider's key from its usual environment variable;
   see [its provider list](https://mozilla-ai.github.io/any-llm/providers/).

   Web pages are read with [Firecrawl](https://www.firecrawl.dev/), which renders
   JavaScript and gets past bot checks. It works without a key on its free tier; a
   `FIRECRAWL_API_KEY` in `.env` raises the limits.

   Without a terminal (an agent or a script), `nn init` asks nothing: it takes the
   defaults, any answers given with `--set`, and reports the missing keys instead of
   asking for them:

   ```
   nn init --yes \
     --set show.name="Rust Weekly" \
     --set llm.model=anthropic:claude-sonnet-5-5 \
     --set speakers.speaker1.settings.voice_id=<voice id>
   ```

   `nn init --help` lists the keys; any other key of the configuration works too.
   `nn voices` lists the voices of your ElevenLabs account and their IDs;
   `nn voices --provider kokoro` and `nn voices --provider qwen` list the local ones.

## Usage

With `neuralnoise.json` in the current folder (see `nn init` above), run:

```
nn generate --name <name> <url|file> [<url|file>...]
```

No sources at hand? Give the Content curator a topic. It searches the web with Firecrawl and
picks up to three sources for the episode (you can also combine `--topic` with inputs):

```
nn generate --name <name> --topic "The state of Rust in 2026"
```

The script is saved to `output/<name>/script.json` and the show notes written by the Post
producer to `output/<name>/show_notes.md`. Pass `--config <file>` to use another
configuration, for example one per show.

The episode is exported to `output/<name>/output.wav`. Pass `--format mp3` or `--format ogg`
for another format. An MP3 is ready for podcast hosting: it carries the show notes as ID3 tags,
with the title, the description (as the comment) and one chapter marker per section.

```
nn generate --name <name> --format mp3 <url|file>
```

### Episode formats

`show.format` picks how the episode is told; the planner, the writer, the editor and the
Sponsors agent follow it:

| Format | What it sounds like | Speakers |
| --- | --- | --- |
| `conversation` (default) | Two hosts talk the topic through, with quick reactions | At least two: the first leads, the second explains |
| `interview` | The first speaker interviews the second, an expert who gives the long answers | At least two: interviewer, then guest |
| `narrative` | A single narrator tells the topic as a story, like an audio documentary | One is enough: only the first speaker talks |

```
nn init --set show.format=narrative
```

A narrative show can list a single speaker under `speakers`. Before recording, a script whose
lines name a speaker that is not in `speakers` stops with an error, so no voice is spent on it.
Prompts copied with `nn init --prompts` keep each format's instructions in
`<format-instructions format="...">` blocks; only the blocks of the show's format reach the
agents.

### Images and videos

A chart or a table often holds numbers the text of an article never spells out. For each web
page and PDF, the Media describer looks at its images and short videos (for a PDF, its figures:
embedded images and drawn charts) and replaces each one, in `output/<name>/content.md`, with a
`<figure>` block that says what it shows; the rest of the team reads that as part of the
content. It leaves out what is not part of the article: icons and banners by their size, and
ads, logos and decorative pictures by what the model sees.

- It describes up to 10 images and videos per page or PDF, each up to 50 MB. A video is read as
  six frames spread over it, so the model does not hear its sound.
- Its model must accept images. It runs on the model of the `llm` section unless
  `agent_models` gives `MediaDescriberAgent` another one.
- `"describe_media": false` in the configuration turns it off (`nn init --set
  describe_media=false`).
- The figures of a PDF are rendered from the file at 150 DPI and reach the model without
  temporary files or downloads. Each one is placed with the text of its page, often after it,
  and one under 120 pixels on a side is left out.
- Images and videos are read from the web and from PDFs: local image and video files are left
  out.

To change what the agents are told, `nn init --prompts` copies the default prompts to
`prompts/` and points the configuration at them.

## Choosing the models

Models are [any-llm](https://mozilla-ai.github.io/any-llm/providers/) model names,
`<provider>:<model>`. The `llm` section of the configuration picks the model of the agents
(`openai:gpt-6.1-terra` by default; `nn init --set llm.model=<model>` picks another), and
`agent_models` gives one agent its own model:

```json
"llm": {
  "model": "anthropic:claude-sonnet-5-5",
  "agent_models": {
    "ContentSummarizerAgent": "openai:gpt-6-luna",
    "EditorAgent": "openai:gpt-6.2-sol"
  }
}
```

A local model works the same way, for example `ollama:llama4` with Ollama running.
OpenAI, Anthropic, Gemini and Ollama work out of the box; a provider whose SDK is
not installed asks for its extra, for example `pip install "any-llm-sdk[mistral]"`.

Each speaker is an ElevenLabs voice: a `voice_id` and a `voice_model`, `eleven_v4` (the
default) or `eleven_v4_turbo` for faster, cheaper audio. `voice_settings` takes `stability`
and `similarity_boost`; older models such as `eleven_multilingual_v2` also take `style` and
`use_speaker_boost`.

### Local voices: Kokoro and Qwen3-TTS

A host can speak with a model that runs on your machine instead of ElevenLabs: no API key,
no per-character bill. Set its `provider` to `kokoro` or `qwen`. Each engine is an
optional extra, so the base install stays light, and both load their model from the
[Hugging Face Hub](https://huggingface.co/) through the Hugging Face SDK
(`huggingface_hub`). The providers can be mixed, one per host.

| | Kokoro | Qwen3-TTS |
| --- | --- | --- |
| Install | `pip install "neuralnoise[kokoro]"` | `pip install "neuralnoise[qwen]"` |
| Package | [`kokoro`](https://pypi.org/project/kokoro/) 0.9.4 (with `misaki`, `torch`, `transformers`) | [`qwen-tts`](https://pypi.org/project/qwen-tts/) 0.1.1 (pins `transformers==4.57.3`, `accelerate==1.12.0`; brings `torch`, `torchaudio`, `gradio`) |
| Default model | [`hexgrad/Kokoro-82M`](https://huggingface.co/hexgrad/Kokoro-82M), 82M parameters, about 330 MB | [`Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice), about 2.5 GB; `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` (about 4.5 GB) also takes `instruct` |
| Voices | 54 voices; the first letter is the language: `a` American and `b` British English, `e` Spanish, `f` French, `h` Hindi, `i` Italian, `j` Japanese, `p` Brazilian Portuguese, `z` Mandarin; the second is `f`/`m`. Defaults: `am_michael` and `af_heart` | 9 speakers: `aiden`, `dylan`, `eric`, `ono_anna`, `ryan`, `serena`, `sohee`, `uncle_fu`, `vivian`. Each speaks every supported language, best in its own (Ryan and Aiden: English). Defaults: `ryan` and `serena` |
| Hardware | Fast on a CPU (a few seconds per line); uses a GPU when there is one | Heavy: a GPU is recommended. On the CPU (in bfloat16, about 2 GB of RAM for the 0.6B model) it takes about ten seconds per second of speech on two cores, and NeuralNoise warns about it |
| System requirements | [espeak-ng](https://github.com/espeak-ng/espeak-ng), which `misaki` bundles on Linux, macOS and Windows (x86-64 and arm64). Spanish, French, Hindi, Italian and Portuguese need it; English uses it only for unknown words | None beyond the extra; [FlashAttention 2](https://github.com/Dao-AILab/flash-attention) is optional and not used |
| Python | 3.11 and 3.12 only: kokoro 0.9.4 requires Python < 3.13, so on 3.13 the extra installs without it and the provider says so | 3.11 to 3.13 |
| License | Apache-2.0 (code and weights) | Apache-2.0 (code and weights) |

Pick voices with `nn voices --provider kokoro` or `nn voices --provider qwen` (add `--model`
for another model, `--search` to filter), then set them with `nn init` (it asks for the
provider and the voice) or in the configuration:

```json
"settings": {
  "provider": "kokoro",
  "voice": "af_heart",
  "speed": 1.0
}
```

```json
"settings": {
  "provider": "qwen",
  "voice": "ryan",
  "language": "english",
  "device": "auto"
}
```

```
nn init --yes \
  --set speakers.speaker1.settings.provider=kokoro \
  --set speakers.speaker2.settings.provider=kokoro \
  --set speakers.speaker2.settings.voice=bf_emma
```

Both take `model_id` and `revision` (a branch, tag or commit of the Hub repo; `main` when
unset) and `device`: `auto` (the GPU when torch finds CUDA, else the CPU), `cuda`,
`cuda:1`, `mps` or `cpu`. Kokoro also takes `speed`; Qwen takes `language` (`auto` or a
language such as `english`) and `instruct`, a description of how to speak, which only the
1.7B models follow.

**Downloads.** The first time a model is used (by an episode or by `nn voices`), the files it
needs download into the standard Hugging Face cache (`~/.cache/huggingface/hub`, or
`HF_HOME`/`HF_HUB_CACHE`), with the SDK's progress bar. After that the model loads from the
cache without a connection, so episodes work offline, `HF_HUB_OFFLINE=1` included. A
cached branch such as `main` is not refreshed; pin a `revision`, or delete the model's folder from
the cache to get a newer one. When a download fails (no connection, an
unknown `model_id` or `revision`, a gated model without `HF_TOKEN`), the episode stops with
`Could not download the model <model_id>@<revision> from the Hugging Face Hub: <cause>`
and what to check. Lines already recorded stay cached.

**Errors before the first line.** `nn generate` checks that each host's engine is installed
before it extracts any content. Without the extra, it stops with a message naming the
command to run, for example `pip install 'neuralnoise[kokoro]'`, and no traceback. When
espeak-ng cannot be loaded, Kokoro stops with the commands to install it (`apt install
espeak-ng`, `brew install espeak-ng`, or the Windows installer).

**Known limits.** On first use in English, Kokoro's phonemizer (misaki) installs the spaCy
model `en_core_web_sm` with pip, which needs a connection and an activated virtual
environment; to prepare an offline machine, run `python -m spacy download en_core_web_sm`
once. Kokoro's model is cut to about 510 phonemes per chunk and splits long
lines itself, and its non-English languages are less polished than English. Japanese and
Mandarin voices also need `pip install "misaki[ja]"` or `"misaki[zh]"`. Qwen3-TTS uses
only the CustomVoice models (preset speakers); the voice design and voice cloning models
are not supported. Neither engine streams.

Recorded lines are cached in `output/<name>/segments/`, named after the line, the provider
and a hash of the voice settings (model, revision, voice, speed...), so switching a host to
another provider, model or voice records its lines again. ElevenLabs clips cached by an
earlier version (`<section>_<line>_<hash>.mp3`) are still used: the first ElevenLabs voice
that needs one takes it over.

**Upgrading.** `SpeakerSettings` in `neuralnoise.models` is now a type alias of a
discriminated union on `provider` (`ElevenLabsSpeakerSettings`, `KokoroSpeakerSettings`,
`QwenSpeakerSettings`), not a class: build a speaker's settings from one of those classes,
or validate a dict through `Speaker`. Configurations without a `provider` still load as
ElevenLabs, and an unknown provider fails with the list of the valid ones.

## Agent skill

An [Agent Skill](https://agentskills.io/) in [`skills/neuralnoise/`](skills/neuralnoise/SKILL.md)
teaches AI coding agents (Claude Code, Codex, Cursor...) to make podcasts with the `nn` CLI:
the commands, every field of the configuration (show, format, speakers' personalities,
priorities and length, models, voices, providers, music, export format), the API keys each
provider needs, and complete example configurations in
[`skills/neuralnoise/examples/`](skills/neuralnoise/examples/). Install it into your agent with:

```
npx skills add leopiney/neuralnoise
```

Then ask the agent for an episode, for example "a 10-minute interview episode about this
article with a skeptical host, voiced locally". A test (`tests/test_skill.py`) keeps the skill
in step with the CLI and the configuration models.

## The AI team

| Agent | What it does |
| --- | --- |
| Content curator | With `--topic`: searches the web and picks the sources of the episode |
| Media describer | Describes the images and videos of the web pages, and leaves out ads and logos |
| Content summarizer | Reads the content once and writes its summary and its facts for the rest of the team |
| Content analyzer | Finds the segments worth talking about |
| Project manager | Plans the sections of the episode and decides when the script is done |
| Script writer | Writes the dialogue (or the narration) of each section |
| Script editor | Reviews each section and asks for changes |
| Sponsors | When the config lists sponsors: writes a sponsor break after the introduction |
| Post producer | Writes the show notes once the script is finished |

Only the Content summarizer reads the content, images included (see
[Images and videos](#images-and-videos)). The summary and the list of facts it writes are in
the prompt of the analyzer, the writer and the editor, so the numbers of a chart reach the
dialogue and the editor can check them. When the writer needs a detail they leave out, it
asks the summarizer and gets the answer in the same turn.

### Sponsors

Add a `sponsors` list to your configuration file and the planner adds a sponsor break right
after the introduction:

```json
"sponsors": [
  {
    "name": "Acme Cloud",
    "about": "Acme Cloud runs GPU servers by the minute, with no long-term contract.",
    "call_to_action": "Go to acme.cloud/neuralnoise for 100 dollars of free credit"
  }
]
```

## Music and sound effects

Add an `audio` section to your configuration file to play music before the first line and
after the last, and a short stinger between two sections. The music can be your own files,
or composed by the [ElevenLabs Music API](https://elevenlabs.io/docs/api-reference/music/compose)
from a description:

```json
"audio": {
  "intro": "music/intro.mp3",
  "outro_prompt": "Calm lo-fi piano, fading out",
  "composed_music_ms": 10000,
  "section_transition": "music/whoosh.wav",
  "fade_in_ms": 1000,
  "fade_out_ms": 2000,
  "music_volume_db": -6,
  "transition_volume_db": -6
}
```

- Every key is optional; without the section, the episode is the voices alone.
- For the intro and the outro, a file (`intro`, `outro`) comes first; without one, the prompt
  (`intro_prompt`, `outro_prompt`) is sent to ElevenLabs, which composes `composed_music_ms`
  of instrumental music (3 to 600 seconds) with the same `ELEVENLABS_API_KEY` as the voices.
  Music generation is billed to your ElevenLabs account; the music is saved to
  `output/<name>/music/` and reused while the prompt and length stay the same.
- Paths are relative to the folder you run `nn` in, in any format FFmpeg reads.
- The intro and outro fade in and out (`fade_in_ms`, `fade_out_ms`) and are played at
  `music_volume_db` dB, the transition at `transition_volume_db` dB, from the level of their
  files. The voices are normalized on their own, so the music does not change their level.
- The intro is part of the first MP3 chapter, a transition of the chapter it opens, and the
  outro of the last chapter.
- `nn generate` checks that the files exist before it reads any source or calls any model.

The same settings are options of `nn generate`. Each one replaces the same key of the
configuration, and a file still comes before a prompt (a configured `intro` file plays even
with `--intro-prompt`):

```
nn generate --name <name> <url|file> --intro music/intro.mp3 --outro-prompt "Calm lo-fi piano"
```

`--intro`, `--outro`, `--intro-prompt`, `--outro-prompt` and `--section-transition` are
available; `nn init --set audio.intro_prompt="Upbeat synth jingle"` saves one to the
configuration.

## Want to edit the generated script?

The generated script and audio segments are saved in the `output/<name>` folder. To edit the script:

1. Locate the JSON file in this folder containing all script segments and their text content.
2. Make your desired changes to specific segments in the JSON file. Locate the "sections" and "segments" content in this file that you want to change, then feel free to edit the content of the segments you want to change.
3. Run the same command as before with the same name (`nn generate --name <name>`) to regenerate the podcast.

The application will regenerate the podcast, preserving unmodified segments and only processing the changed ones. This approach allows for efficient editing without regenerating the entire podcast from scratch.

## Roadmap

- [x] Better PDF and articles content extraction.
- [ ] Add interactive ways of using NeuralNoise (Gradio/Colab/etc)
- [x] Add local LLM provider. More generic LLM configuration: any provider through any-llm.
- [x] Add local TTS providers: Kokoro and Qwen3-TTS, with their models from the Hugging Face Hub.
- [x] Add podcast generation format options: conversation, interview and narrative.
- [x] Add podcast generation from multiple source files
- [x] Add more agent roles to the studio: a Content curator that finds and curates content before it is analyzed, a Sponsors agent that writes segues into ad sections of the script ([à la LTT](https://www.youtube.com/live/EefvOLKoXdg?si=G1714t2jK4ZIvao0&t=5307)), and a Post producer that writes the show notes.
- [x] Use the images and videos of the articles: a Media describer turns them into text for the team.
- [x] Export publish-ready MP3s, with the show notes and chapters as ID3 tags (`nn generate --format mp3`).
- [x] Describe the figures of PDFs.
- [ ] Give videos to the models that take them whole (Gemini).
- [x] Add music and sound effects options: intro and outro music (files or ElevenLabs Music prompts) and section transitions
- [ ] Real-time podcast generation with human and AI collaboration (🤔)

## Contributing

Contributions to NeuralNoise are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Related projects

- [NotebookLM](https://notebooklm.google.com/)
- [Podcastify.ai](https://github.com/souzatharsis/podcastfy)
- [Open-NotebookLM](https://github.com/gabrielchua/open-notebooklm)
