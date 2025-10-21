# Modern Stable Diffusion 1.5 Generator

A production-ready Python implementation of Stable Diffusion 1.5 using the latest `diffusers` library with modern best practices.

## Features

✅ **Modern Implementation** - Uses latest diffusers API (2024+)
✅ **Multiple Schedulers** - DPM++, Euler-A, DDIM, PNDM
✅ **Memory Optimized** - Attention slicing, xFormers support
✅ **Flexible** - CLI and Python API
✅ **Negative Prompts** - Better control over generation
✅ **FP16 Support** - Runs on GPUs with 6GB+ VRAM
✅ **Grid Generation** - Create image grids easily

## Requirements

- Python 3.8+
- CUDA-capable GPU with 6GB+ VRAM (8GB+ recommended)
- For CPU: Works but much slower

## Installation

### Quick Install

```bash
pip install -r requirements_sd15.txt
```

### Optional: Install xFormers for better memory efficiency

```bash
# For Linux with CUDA 11.8
pip install xformers

# For other systems, see: https://github.com/facebookresearch/xformers
```

### HuggingFace Authentication

For first-time use, you may need to authenticate:

```bash
huggingface-cli login
```

Or set your token as an environment variable:

```bash
export HF_TOKEN="your_token_here"
```

## Usage

### Command Line Interface

#### Basic Generation

```bash
python stable_diffusion_v1_5_modern.py \
  --prompt "a beautiful sunset over the ocean, vibrant colors" \
  --negative "blurry, ugly, low quality" \
  --steps 25 \
  --output-dir outputs
```

#### High Quality Portrait

```bash
python stable_diffusion_v1_5_modern.py \
  --prompt "portrait of a cyberpunk character, neon lights, detailed" \
  --negative "blurry, deformed, ugly" \
  --width 512 \
  --height 768 \
  --steps 30 \
  --guidance 8.0 \
  --seed 42
```

#### Generate Grid

```bash
python stable_diffusion_v1_5_modern.py \
  --prompt "cute animal characters, kawaii style" \
  --grid \
  --grid-rows 2 \
  --grid-cols 2 \
  --steps 25
```

#### Fast Generation with DPM Solver

```bash
python stable_diffusion_v1_5_modern.py \
  --prompt "fantasy landscape, epic, detailed" \
  --scheduler dpm \
  --steps 20 \
  --output-dir outputs
```

### Python API

```python
from stable_diffusion_v1_5_modern import StableDiffusion15Generator
import torch

# Initialize generator
generator = StableDiffusion15Generator(
    scheduler="dpm",           # Fast and high quality
    torch_dtype=torch.float16, # Save memory
    enable_xformers=True,      # Even more memory savings
)

# Generate single image
images = generator.generate(
    prompt="a serene mountain landscape, beautiful lighting",
    negative_prompt="blurry, ugly, low quality",
    width=512,
    height=512,
    num_inference_steps=25,
    guidance_scale=7.5,
    seed=42,  # For reproducibility
)

images[0].save("output.png")

# Generate multiple variations
images = generator.generate(
    prompt="cute robot character, 3d render",
    negative_prompt="blurry, 2d, flat",
    num_images_per_prompt=4,
    num_inference_steps=25,
)

# Generate a grid
grid = generator.generate_grid(
    prompt="abstract art, colorful",
    rows=2,
    cols=2,
    num_inference_steps=20,
)
grid.save("grid.png")
```

## CLI Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--prompt` | (required) | Text description of image to generate |
| `--negative` | "blurry, ugly..." | What to avoid in the image |
| `--width` | 512 | Image width (must be divisible by 8) |
| `--height` | 512 | Image height (must be divisible by 8) |
| `--steps` | 25 | Number of denoising steps (15-50 recommended) |
| `--guidance` | 7.5 | Guidance scale (7.0-9.0 recommended) |
| `--seed` | Random | Random seed for reproducibility |
| `--num-images` | 1 | Number of images to generate |
| `--scheduler` | dpm | Scheduler (dpm/euler_a/ddim/pndm) |
| `--output-dir` | outputs | Output directory |
| `--grid` | False | Generate as grid |
| `--grid-rows` | 2 | Grid rows |
| `--grid-cols` | 2 | Grid columns |
| `--device` | cuda | Device (cuda/cpu/mps) |
| `--fp32` | False | Use FP32 instead of FP16 |
| `--xformers` | False | Enable xFormers |

## Schedulers Comparison

| Scheduler | Speed | Quality | Notes |
|-----------|-------|---------|-------|
| **dpm** (DPM-Solver++) | ⚡⚡⚡ Fast | ⭐⭐⭐ Excellent | Best overall, 15-25 steps |
| **euler_a** (Euler Ancestral) | ⚡⚡ Medium | ⭐⭐⭐ Excellent | Creative, non-deterministic |
| **ddim** | ⚡⚡ Medium | ⭐⭐ Good | Deterministic, needs 50+ steps |
| **pndm** | ⚡ Slow | ⭐⭐ Good | Original SD scheduler |

**Recommendation:** Use `dpm` for best quality/speed tradeoff.

## Tips for Best Results

### Prompt Engineering

**Good Prompts:**
- Descriptive: "a serene lake surrounded by mountains at sunset, golden hour lighting, 4k"
- Style keywords: "oil painting", "photorealistic", "concept art", "trending on artstation"
- Quality boosters: "detailed", "high quality", "4k", "8k", "masterpiece"

**Negative Prompts:**
- Common negatives: "blurry, ugly, distorted, low quality, watermark, text"
- Anatomy: "bad anatomy, deformed, mutated"
- Style: "cartoon" (if you want realistic), "photograph" (if you want art)

### Image Dimensions

- **Square:** 512x512 (default, most stable)
- **Portrait:** 512x768 or 512x704
- **Landscape:** 768x512 or 704x512
- **Always use multiples of 8**
- Higher resolutions may cause artifacts

### Inference Steps

- **Quick preview:** 15-20 steps
- **Good quality:** 25-30 steps
- **High quality:** 35-50 steps
- More steps = slower but often better

### Guidance Scale

- **Low (5.0-6.5):** More creative, less prompt adherence
- **Medium (7.0-8.5):** Balanced (recommended)
- **High (9.0-12.0):** Strong prompt adherence, less diversity

## Memory Usage

| Configuration | VRAM Usage | Speed |
|--------------|------------|-------|
| FP32, no optimizations | ~8GB | Slow |
| FP16, attention slicing | ~4GB | Medium |
| FP16 + xFormers | ~3.5GB | Fast |
| FP16 + xFormers + CPU offload | ~2GB | Slow |

## Troubleshooting

### Out of Memory (OOM)

```python
# Enable more aggressive optimizations
generator = StableDiffusion15Generator(
    torch_dtype=torch.float16,
    enable_attention_slicing=True,
    enable_xformers=True,
)

# If still OOM, reduce image size
images = generator.generate(
    prompt="...",
    width=448,  # Instead of 512
    height=448,
)
```

### Slow Generation

- Use `scheduler="dpm"` with fewer steps (20-25)
- Install xFormers: `pip install xformers`
- Use FP16: `torch_dtype=torch.float16`
- Reduce image dimensions

### Low Quality Images

- Increase `num_inference_steps` to 30-50
- Increase `guidance_scale` to 8.0-8.5
- Use better prompts with quality keywords
- Add detailed negative prompts

## Examples

### Photorealistic Portrait

```bash
python stable_diffusion_v1_5_modern.py \
  --prompt "professional portrait photo of a person, studio lighting, sharp focus, 85mm lens, bokeh, high quality" \
  --negative "cartoon, painting, illustration, blurry, distorted" \
  --width 512 --height 704 --steps 30 --guidance 8.0
```

### Fantasy Landscape

```bash
python stable_diffusion_v1_5_modern.py \
  --prompt "epic fantasy landscape, mountains, castle, magical atmosphere, concept art, trending on artstation" \
  --negative "blurry, low quality, ugly, modern" \
  --width 768 --height 512 --steps 30 --scheduler dpm
```

### Anime Character

```bash
python stable_diffusion_v1_5_modern.py \
  --prompt "anime character, beautiful detailed eyes, colorful hair, professional illustration" \
  --negative "realistic, 3d, blurry, ugly" \
  --steps 25 --guidance 7.5
```

## License

This code is provided as-is. Stable Diffusion 1.5 model has its own license from RunwayML.

## Model Information

- **Model:** runwayml/stable-diffusion-v1-5
- **Base:** CompVis Stable Diffusion v1.4
- **Training:** 595k steps at 512x512 resolution
- **License:** CreativeML Open RAIL-M License

## Credits

- Stable Diffusion by [Stability AI](https://stability.ai/)
- Diffusers library by [HuggingFace](https://huggingface.co/)
- Model by [RunwayML](https://runwayml.com/)
