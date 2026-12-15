---
name: neuralnoise
description: >-
  Create podcast episodes and audio overviews with the neuralnoise CLI (`nn`) from URLs,
  PDFs, YouTube videos, local files or a topic to research. Use when asked to make a
  podcast, an audio summary or an audio overview, or to set up a neuralnoise show: its
  style and episode format (conversation, interview, narrative), host personalities,
  content priorities and length, LLM models, TTS voices and providers (ElevenLabs,
  Kokoro, Qwen3-TTS), intro/outro music and export format.
---

# neuralnoise: make podcasts with the `nn` CLI

neuralnoise is an AI podcast studio. It extracts the content of the sources, a team of
LLM agents writes the script and the show notes, and a TTS engine voices each line. You
drive it with two things:

1. A **configuration file** (JSON, a `StudioConfig`): the show, the speakers and their
   voices, the LLM, sponsors and music. One file per show.
2. The **`nn` CLI**: `nn init` writes a configuration, `nn voices` lists voices,
   `nn generate` makes an episode, `nn list` shows the episodes made so far.

There is no UI: everything goes through the CLI and the JSON file.

## Workflow: from a request to an episode

For a request such as "a 10-minute interview episode about X with a skeptical host":

1. **Check the install.** `nn --help` should work. neuralnoise needs Python 3.11–3.13 and
   FFmpeg. Install with `pip install neuralnoise` (or `uv tool install neuralnoise`), plus
   an extra for a local voice engine (see [TTS providers](#tts-providers-and-voices)).
2. **Pick the format, the speakers and the voices** from the request (see
   [Shaping the episode](#shaping-the-episode)). Use `nn voices` to find voice IDs.
3. **Write the configuration.** Either start from a file in `examples/` next to this
   skill and edit it, or run `nn init --yes --set ...`. Save it as `neuralnoise.json`
   in the working folder, or under any name and pass `--config <file>`.
4. **Validate it** before spending money on LLM and TTS calls:

   ```
   python -c "import sys; from neuralnoise.models import StudioConfig; StudioConfig.model_validate_json(open(sys.argv[1]).read()); print('ok')" my-show.json
   ```

5. **Check the API keys** (see [Environment variables](#environment-variables)). Put them
   in a `.env` file in the working folder or in the environment. Never write a key into
   the configuration file.
6. **Generate.** `nn generate --name <episode> --config my-show.json <url|file>...` or
   `--topic "<topic>"`. To review the script before paying for voices, add
   `--only-script` first, read `output/<episode>/script.json`, then run the same command
   again without it.
7. **Hand back** `output/<episode>/output.<wav|mp3|ogg>` and
   `output/<episode>/show_notes.md`.

## Commands

Run `nn <command> --help` for the full help. Commands that the CLI registers:

### `nn generate`

Makes an episode: extracts the sources, writes the script, records it and exports the
audio. Everything is cached in `output/<name>/` (`content.md`, `script.json`,
`segments/`, `music/`, `show_notes.md`, `output.<format>`), so running the same
`--name` again only redoes what changed.

| Option | What it does |
| --- | --- |
| `INPUT...` (arguments) | URLs (web pages, YouTube links), PDFs or local text files. Several are allowed |
| `--name` (required) | Episode name; the output folder is `output/<name>/` |
| `--topic` | A topic for the Content curator to research on the web (Firecrawl search). Instead of, or with, the inputs |
| `--config` | Configuration file; `neuralnoise.json` by default |
| `--only-script` | Write the script and the show notes, record no audio |
| `--format` | `wav` (default), `mp3` or `ogg`. An MP3 carries the show notes as ID3 tags (title, description, one chapter per section), ready for podcast hosting |
| `--intro`, `--outro` | Music file played before the first line / after the last |
| `--intro-prompt`, `--outro-prompt` | Description of the music ElevenLabs composes when no intro/outro file is set |
| `--section-transition` | Sound file played between two sections |

The audio options replace the same keys of the configuration's `audio` section for this
run. Examples:

```
nn generate --name rust-2026 https://blog.rust-lang.org/ https://example.com/paper.pdf
nn generate --name quantum --topic "Quantum error correction in 2026" --config deep-time.json
nn generate --name talk --format mp3 https://www.youtube.com/watch?v=<id>
nn generate --name draft --only-script notes.md
nn generate --name launch --intro music/intro.mp3 --outro-prompt "Calm lo-fi piano" article.pdf
```

Notes:

- `content.md` is reused once it exists: to change the sources of an episode, use a new
  `--name` or delete `output/<name>/content.md`.
- Likewise `script.json` is reused. Delete it to rewrite the script; edit its segments'
  `content` to fix lines, then run again and only the changed lines are re-recorded.
- Before reading any source, `nn generate` checks that each speaker's TTS engine is
  installed and that the music files exist, and stops with a message (exit code 1).

### `nn init`

Writes a configuration from the defaults (`default_config.json`: a two-host ElevenLabs
conversation) and the answers given. In a terminal it asks questions; without one (an
agent, a script) or with `--yes` it asks nothing.

| Option | What it does |
| --- | --- |
| `--output`, `-o` | Where to write it; `neuralnoise.json` by default |
| `--set key=value` | Set any key of the configuration by its dotted path. Repeatable |
| `--yes`, `-y` | Ask nothing: defaults plus the `--set` values |
| `--force` | Overwrite an existing file |
| `--prompts` | Also copy the agents' XML prompts to `prompts/` and point `prompts_dir` at them |

```
nn init --yes -o rust-weekly.json \
  --set show.name="Rust Weekly" \
  --set show.about="News and deep dives for Rust developers" \
  --set show.format=interview \
  --set llm.model=anthropic:claude-sonnet-5-5 \
  --set speakers.speaker1.name=Ana \
  --set speakers.speaker1.about="Ana is a skeptical interviewer who asks for evidence" \
  --set speakers.speaker1.settings.provider=kokoro \
  --set speakers.speaker1.settings.voice=af_heart \
  --set speakers.speaker2.settings.provider=kokoro \
  --set speakers.speaker2.settings.voice=am_michael
```

`--set` takes string values; Pydantic converts them (`show.max_segments=6`,
`describe_media=false`). It cannot remove a key or a speaker, and it rejects an unknown
LLM provider. After writing, `nn init` prints each missing API key as
`Missing <KEY>: add it to .env or the environment.`. For lists (`sponsors`) or larger
changes, edit the JSON directly.

### `nn voices`

Lists the voices of a TTS provider, with the IDs to put in the configuration.

| Option | What it does |
| --- | --- |
| `--provider` | `elevenlabs` (default), `kokoro` or `qwen` |
| `--search` | Only the voices whose name matches |
| `--model` | Hugging Face model ID of a local provider, when not its default |

```
nn voices --search Brian
nn voices --provider kokoro
nn voices --provider qwen --model Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice
```

ElevenLabs lists the voices of your account and needs `ELEVENLABS_API_KEY`. A local
provider needs its extra, and downloads its model on first use.

### `nn list`

Lists the episodes in `output/` with their audio file and length in minutes. No options.

```
nn list
```

## Shaping the episode

The configuration file is a `StudioConfig` (`neuralnoise.models`). Top-level keys:
`show` (required), `speakers` (required), `llm`, `describe_media`, `sponsors`, `audio`,
`prompts_dir`. The whole `show` and `speakers` sections, `about` texts included, are
given to every agent, so that is where style, personality and priorities go.

### `show`

| Field | Type / default | Use it for |
| --- | --- | --- |
| `name` | string, required | The show's name, said in the intro and used in the show notes |
| `about` | string, required | What the show is about **and its editorial line**: tone, audience, what to prioritize, what to skip |
| `language` | string, required | Language of the script, e.g. `English`, `Spanish` |
| `format` | `conversation` (default), `interview`, `narrative` | How the episode is told (below) |
| `min_segments` | int, 4 | Fewest lines per section |
| `max_segments` | int, 10 | Most lines per section |

Episode formats:

- `conversation`: two hosts talk it through; the first (`speaker1`) leads and asks, the
  second explains. Needs at least two speakers.
- `interview`: the first speaker interviews the second, an expert who gives the long
  answers. Needs at least two speakers; describe the guest's expertise in its `about`.
- `narrative`: a single narrator (the first speaker) tells it like an audio documentary.
  One speaker is enough.

**Length.** There is no minutes field. The planner picks the number of sections from the
content, and `min_segments`/`max_segments` set the lines per section. As a rough guide:
a short overview (about 5 minutes) is one or two sources with `min_segments` 3 and
`max_segments` 6; a longer episode (15 minutes or more) uses several sources with
`min_segments` 8 and `max_segments` 14. You can also state the target length and depth in
`show.about` ("Episodes run about 10 minutes"). Check the result with `--only-script`.

**Priorities and style.** Write them in plain sentences in `show.about`, for example
"Priorities: practical takeaways first, then the numbers; skip company history. Tone:
casual and funny, for curious non-experts." The agents read it when they plan, write and
edit the script.

### `speakers`

A map from a key to a speaker. Use the keys `speaker1`, `speaker2`... The order matters:
the first is the host/interviewer/narrator, the second the co-host/guest. Lines in the
script name the key.

| Field | Use it for |
| --- | --- |
| `name` | The name the speakers call each other by |
| `about` | Personality, role, background and expertise: "a skeptical host who pushes back on hype", "a cardiologist with 20 years in the ER, explains with patient stories" |
| `settings` | The voice: one of the provider blocks below, chosen by `provider` |

### `llm`

Models are [any-llm](https://mozilla-ai.github.io/any-llm/providers/) names,
`<provider>:<model>`: `openai:gpt-6.1-terra` (the default), `anthropic:claude-sonnet-5-5`,
`gemini:<model>`, `ollama:llama4` (local, no key)...

```json
"llm": {
  "model": "anthropic:claude-sonnet-5-5",
  "agent_models": {
    "ContentSummarizerAgent": "anthropic:claude-haiku-5-5",
    "EditorAgent": "openai:gpt-6.2-sol"
  }
}
```

`agent_models` keys must be agent names: `ContentCuratorAgent`, `MediaDescriberAgent`,
`ContentSummarizerAgent`, `ContentAnalyzerAgent`, `PlannerAgent`, `ScriptGeneratorAgent`,
`EditorAgent`, `SponsorAgent`, `PostProducerAgent`. The media describer's model must
accept images; set `"describe_media": false` to skip describing images and videos.
A provider whose SDK is not installed asks for its extra, e.g.
`pip install "any-llm-sdk[mistral]"`.

### `sponsors`

A list; with one, the planner adds a sponsor break after the introduction:

```json
"sponsors": [
  {"name": "Acme Cloud", "about": "GPU servers by the minute", "call_to_action": "Go to acme.cloud/pod"}
]
```

### `audio`: music and transitions

Every key is optional; without the section the episode is the voices alone.

| Field | Default | Meaning |
| --- | --- | --- |
| `intro`, `outro` | none | Music files (any FFmpeg format), relative to the folder `nn` runs in |
| `intro_prompt`, `outro_prompt` | none | Music for ElevenLabs Music to compose when the file is not set (needs `ELEVENLABS_API_KEY`, billed to the account) |
| `composed_music_ms` | 10000 | Length of composed music, 3000 to 600000 |
| `section_transition` | none | Sound file between sections |
| `fade_in_ms`, `fade_out_ms` | 1000, 2000 | Fades of the intro and outro |
| `music_volume_db`, `transition_volume_db` | -6, -6 | Gain in dB |

A file always wins over a prompt. Use music prompts that describe instruments and mood,
e.g. `"Upbeat synth jingle, modern tech podcast"`.

### Export format

The format is not in the configuration: pass `nn generate --format mp3` (or `ogg`;
`wav` by default). Use `mp3` for anything to publish.

### `prompts_dir`

`nn init --prompts` copies the XML prompts of the agents to `prompts/` and sets
`prompts_dir`. Edit them only when the config fields above cannot express what you need.

## TTS providers and voices

`speakers.<key>.settings.provider` accepts exactly `elevenlabs` (the default when left
out), `kokoro` and `qwen`. Any other value fails to load with the list of the valid ones.
Providers can be mixed, one per speaker.

### `elevenlabs` (cloud, paid)

```json
"settings": {
  "provider": "elevenlabs",
  "voice_id": "bIHbv24MWmeRgasZH58o",
  "voice_model": "eleven_v4",
  "voice_settings": {"stability": 0.6, "similarity_boost": 0.9}
}
```

- Install: included in `pip install neuralnoise`. Needs `ELEVENLABS_API_KEY`.
- Voices: `nn voices` (add `--search`) lists the voices of the account; copy the
  `Voice ID`.
- `voice_model`: `eleven_v4` (default) or `eleven_v4_turbo` (faster, cheaper);
  `voice_settings` takes `stability` and `similarity_boost` (0 to 1); older models such
  as `eleven_multilingual_v2` also take `style` and `use_speaker_boost`.

### `kokoro` (local, free)

```json
"settings": {"provider": "kokoro", "voice": "af_heart", "speed": 1.0, "device": "auto"}
```

- Install: `pip install "neuralnoise[kokoro]"`. Python 3.11 and 3.12 only (on 3.13 the
  extra installs without the engine). Needs espeak-ng, which is bundled on most
  platforms; first English use pip-installs the spaCy model `en_core_web_sm`.
- Voices: `nn voices --provider kokoro`. The first letter is the language (`a` American
  and `b` British English, `e` Spanish, `f` French, `h` Hindi, `i` Italian, `j` Japanese,
  `p` Brazilian Portuguese, `z` Mandarin), the second the gender (`f`/`m`): `af_heart`,
  `am_michael`, `bf_emma`...
- Fields: `voice`, `speed` (below 1 is slower), `model_id` (`hexgrad/Kokoro-82M`),
  `revision`, `device` (`auto`, `cuda`, `cuda:1`, `mps`, `cpu`). Fast on a CPU.

### `qwen` (local, free, heavy)

```json
"settings": {"provider": "qwen", "voice": "ryan", "language": "english", "device": "auto"}
```

- Install: `pip install "neuralnoise[qwen]"`. Python 3.11–3.13. A GPU is recommended; on a
  CPU it is slow (about ten seconds per second of speech) and neuralnoise warns.
- Voices: `nn voices --provider qwen`: `aiden`, `dylan`, `eric`, `ono_anna`, `ryan`,
  `serena`, `sohee`, `uncle_fu`, `vivian`.
- Fields: `voice`, `language` (`auto` or e.g. `english`), `instruct` (how to speak,
  e.g. "Calm and warm"; only the 1.7B models follow it), `model_id`
  (`Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` by default, about 2.5 GB, or
  `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`), `revision`, `device`.

Local models download from the Hugging Face Hub into the HF cache on first use (by an
episode or `nn voices`), then work offline. A gated model needs `HF_TOKEN`.

### Choosing

- Best quality, has a key: ElevenLabs.
- No key or no budget, a CPU only: Kokoro.
- Expressive local voice with a GPU, or a voice that follows a style instruction: Qwen 1.7B.

## Environment variables

| Variable | Needed when |
| --- | --- |
| `OPENAI_API_KEY` | The default LLM (`openai:...`) is used by any agent |
| The LLM provider's key (`ANTHROPIC_API_KEY`, `GEMINI_API_KEY`/`GOOGLE_API_KEY`...) | Another provider is used in `llm.model` or `agent_models`; local providers such as `ollama` need none |
| `ELEVENLABS_API_KEY` | A speaker uses `elevenlabs`, a music prompt is composed, or `nn voices` lists ElevenLabs voices |
| `FIRECRAWL_API_KEY` | Optional: higher limits for reading web pages and `--topic` searches (works without it on the free tier) |
| `HF_TOKEN` | Optional: a gated Hugging Face model for a local voice |

`nn` loads a `.env` from the working folder (or a folder above it).

When a key is missing:

- `nn init` writes the file anyway and prints `Missing <KEY>: add it to .env or the environment.`
- `nn voices` (ElevenLabs) stops with `Set ELEVENLABS_API_KEY in .env or the environment.`
- `nn generate` does not check keys up front: it stops at the first call that needs one
  (the LLM key when the agents start, the ElevenLabs key at the first line or the music).
  What was done before is cached, so after adding the key, rerun the same command.

So check the keys before `nn generate`, for example with `nn init` on a scratch file
(`nn init --yes -o /tmp/check.json --set llm.model=<model>` reports the missing ones), or
ask the user for them.

Pitfall: `nn init --set show.format=narrative` keeps the default `speaker2` (an
ElevenLabs voice), which is then reported as needing `ELEVENLABS_API_KEY` even though a
narrative uses only the first speaker. For a narrative with a local voice, write the JSON
with a single speaker, or set `speaker2` to a local provider too.

## Example configurations

Complete, valid files next to this skill, in `examples/`:

- `examples/conversation-elevenlabs.json`: a two-host tech conversation with ElevenLabs
  voices, a sponsor and composed intro/outro music.
- `examples/interview-kokoro.json`: an interview with a skeptical interviewer and an
  expert guest, voiced locally with Kokoro, on an Anthropic model.
- `examples/narrative-qwen.json`: a single-narrator audio essay voiced with Qwen3-TTS
  1.7B and a style instruction, with composed music.

Copy one, change `show`, the speakers' `name`/`about` and the voices, validate it, then:

```
nn generate --name my-episode --config interview-kokoro.json --format mp3 https://example.com/article
```

## Troubleshooting

- `The kokoro TTS provider is not installed (...): pip install 'neuralnoise[kokoro]'`:
  install the extra in the same environment as `nn`.
- `Audio files not found: ...`: music paths are relative to the working folder, not to
  the config file.
- `A narrative show needs at least 1 speaker(s)` / `A conversation show needs at least 2
  speaker(s)`: add speakers or change `show.format`.
- `No configuration at neuralnoise.json`: pass `--config` or run `nn init`.
- The script names a speaker not in `speakers`: the run stops before recording; fix
  `script.json` or the speakers and rerun.
