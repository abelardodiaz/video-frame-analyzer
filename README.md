# video-frame-analyzer

Herramienta CLI que extrae frames de video con FFmpeg scene detection, identifica contexto con Gemini Flash (vision), analiza frames en lotes, y genera narrativa coherente con Claude.

Pipeline de 6 pasos: Probe -> Context -> Extract -> Analyze -> Narrate -> Output.

## Requisitos

- Python 3.12+
- FFmpeg (`sudo apt install ffmpeg` o `brew install ffmpeg`)
- API keys: Google Gemini, Anthropic Claude

## Instalacion

```bash
git clone https://github.com/abelardodiaz/video-frame-analyzer.git
cd video-frame-analyzer
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Editar .env con tus API keys
```

## Uso

```bash
# Basico
python -m app input.mp4

# Con opciones
python -m app input.mp4 -o output/result.md --threshold 0.15 --batch-size 4

# Dry run (solo extrae frames, sin gastar API)
python -m app input.mp4 --dry-run

# Limitar frames y forzar re-extraccion
python -m app input.mp4 --max-frames 10 --force
```

### Opciones CLI

| Flag | Descripcion |
|------|-------------|
| `input` | Ruta al archivo de video (requerido) |
| `-o, --output` | Ruta del archivo markdown de salida |
| `--threshold` | Umbral de deteccion de escenas (0.0-1.0, default: 0.2) |
| `--batch-size` | Frames por lote para analisis con Gemini (default: 8) |
| `--max-frames` | Maximo de frames a analizar (default: 20) |
| `--dry-run` | Solo ejecuta Steps 1-3 (sin gastar API) |
| `--force` | Forzar re-extraccion de frames (ignorar cache) |

## Pipeline

```
Video.mp4
    |
    v
[1. Probe] -----> ffprobe: metadata (duracion, resolucion, fps, codec)
    |
    v
[2. Context] ---> Gemini Flash + 3 frames: identifica tipo de contenido
    |
    v
[3. Extract] ---> FFmpeg scene detection: extrae frames por cambio de escena
    |
    v
[4. Analyze] ---> Gemini Flash en lotes de 8: describe cada frame
    |
    v
[5. Narrate] ---> Claude Haiku: genera narrativa coherente con timestamps
    |
    v
[6. Output] ----> Markdown con metadata + narrativa
```

## Ejemplo de output

```markdown
# Video Analysis: gameplay.mp4

## Metadata
- **Duration:** 3:58
- **Resolution:** 1080x1920
- **FPS:** 30.0
- **Codec:** h264
- **Content type:** gameplay
- **Frames analyzed:** 6

## Battle Overview

The video captures a complete match from start to finish.
At [0:05], the player enters the arena...

## Victory

The match concludes at [3:45] with a victory screen...
```

## Costos estimados

| Componente | Modelo | Costo estimado |
|------------|--------|----------------|
| Context detection | Gemini Flash (3 frames) | ~$0.0001 |
| Frame analysis | Gemini Flash (20 frames) | ~$0.001 |
| Narrative | Claude Haiku 4.5 | ~$0.007 |
| **Total (20 frames)** | | **~$0.008** |

Usa `--dry-run` para probar la extraccion de frames sin gastar en APIs.

## Estructura

```
video-frame-analyzer/
  app/
    __main__.py          # Entry point CLI
    cli.py               # Argument parser
    config.py            # pydantic-settings config
    pipeline.py          # Orquestador del pipeline
    analyzer/
      context.py         # Step 2: deteccion de contexto (Gemini)
      frames.py          # Step 4: analisis de frames (Gemini)
      narrative.py       # Step 5: generacion de narrativa (Claude)
    extractor/
      ffmpeg.py          # Step 3: extraccion de frames
      probe.py           # Step 1: metadata del video
    models/
      types.py           # Tipos de datos
  tests/
  requirements.txt
  .env.example
```

## Stack

- **Video:** FFmpeg (scene detection + frame extraction)
- **Vision AI:** Gemini Flash (analisis de frames)
- **Narrativa:** Claude Haiku 4.5 (sintesis final)
- **Config:** pydantic-settings + .env
- **Retries:** tenacity (exponential backoff)
- **UX:** rich (tablas, paneles)

## Contexto

Extraido de un proyecto en produccion para analisis automatizado de video. El pattern de combinar FFmpeg scene detection con IA de vision permite procesar videos largos de forma eficiente: en vez de analizar todos los frames, solo analiza los que representan cambios de escena.

## Documentacion en espanol

Todo el contenido esta en espanol porque la comunidad dev LATAM merece documentacion real, no tutoriales reciclados.

## Licencia

MIT
