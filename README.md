# Qwen 9B Shader

[Hugging Face weights](https://huggingface.co/gokaygokay/qwen-9b-shader) · [Viewer](./viewer.html) · [Base model](https://huggingface.co/Qwen/Qwen3.5-9B)

Describe a scene in English and get a complete animated WebGL2 fragment shader. **V23** is a LoRA adapter for Qwen3.5-9B. It generates the GLSL in one pass. You can inspect every line, change the lighting and play the result locally.

![Three generated shaders showing northern lights over a mountain lake, lava on a volcanic slope and black spires under a violet sky](./preview.gif)

*Three selected V23 outputs rendered in WebGL2. The viewer includes the original prompts and generated code for each scene.*

## Try it in your browser

Download `viewer.html` and open the saved file in a WebGL2 browser. Pick **Aurora**, **Caldera** or **Obsidian**. Change the code and press **Run** or Ctrl/⌘ + Enter. Use **Save** to keep the source. The viewer works offline without Python or model weights.

## Generate a shader

Use Python 3.12 and one NVIDIA GPU with native BF16 support. The reference setup used a 96 GB RTX PRO 6000. The script loads the full base in BF16, applies the adapter in memory and writes a new file.

```sh
git clone https://github.com/gokayfem/qwen-9b-shader.git
cd qwen-9b-shader
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If the model repository requires authentication, run `hf auth login` with an account that has read access. The first command below checks both adapter files by SHA-256 without loading the base. Generation then downloads the pinned Qwen weights if needed.

```sh
python generate.py --verify-only
python generate.py "A wide view of a still lake in a deep mountain basin under northern lights, with the peaks reflected in the water." -o aurora.glsl
```

Open `viewer.html`, choose **Open GLSL**, select `aurora.glsl` and review the code before pressing **Run**. Expensive loops can stall a GPU. If the scene misses a detail, try another angle or a different seed.

```sh
python generate.py "A low flight over blue ice toward a narrow strip of pink sky." --seed 91 -o ice.glsl
```

You can also download the files from [Hugging Face](https://huggingface.co/gokaygokay/qwen-9b-shader/tree/main) into one directory and run the same commands there, starting with the virtual environment setup. The runner detects adjacent adapter files. Use `--adapter /path/to/adapter` to select a separate directory containing `adapter_config.json` and `adapter_model.safetensors`.

## Shader interface

The prompt asks for GLSL ES 3.00 with a 4∶3 frame, a three-second loop and no textures. The viewer supplies the following interface.

```glsl
#version 300 es
precision highp float;
uniform vec2 uResolution;  // framebuffer size in pixels
uniform float uTime;       // elapsed seconds
out vec4 fragColor;
```

## Checkpoint

| Setting | Value |
| --- | --- |
| Base | [Qwen/Qwen3.5-9B at `c20223623`](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) |
| Weights | V23 · PEFT LoRA · 160,432,128 adapter parameters · 642 MB FP32 |
| Rank / alpha | 64 / 128 |
| Decoding | Temperature 0.30 · top-p 0.96 · top-k 32 · seed 552 |
| Output limit | 7,168 new tokens by default |
| Chat template | System instruction and user scene, thinking disabled |

The [inference settings](./shader.json) include the full system instruction and weight checksums. The runner uses `Qwen3_5ForConditionalGeneration` so the adapter attaches to the expected language layers. Base weights are downloaded separately. Sampling, batch size and hardware can change the result even with the same seed.

## What to expect

In a development check with one generation for each of 30 landscape prompts, **29 shaders compiled and rendered**. A visual review judged 15 close matches, 13 partial matches and one miss. One shader failed to compile. These prompts were used across iterations, and the visual judgments are subjective.

Skies and reflections can look convincing while the requested landform is missing. For example, a glacier prompt produced sunlit ridges with little visible ice. Similar prompts can also produce similar camera paths and helper functions. Check the scene, loop seam and frame rate before using an output. The runner saves the raw answer even when it needs a fix.

## License

The adapter, inference code and viewer are available under the [MIT License](./LICENSE). The example shaders include notices in the viewer. The separate [Qwen3.5-9B base weights](https://huggingface.co/Qwen/Qwen3.5-9B) retain their Apache 2.0 license.
