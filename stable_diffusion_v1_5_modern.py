#!/usr/bin/env python3
"""
Modern Stable Diffusion 1.5 - Text to Image Generation
Using up-to-date diffusers library with latest best practices
"""

import os
import argparse
from pathlib import Path
from typing import Optional, List, Union
import torch
from diffusers import (
    StableDiffusionPipeline,
    DPMSolverMultistepScheduler,
    EulerAncestralDiscreteScheduler,
    DDIMScheduler,
    PNDMScheduler,
)
from PIL import Image
import time


class StableDiffusion15Generator:
    """Modern wrapper for Stable Diffusion 1.5 generation"""

    SCHEDULERS = {
        "dpm": DPMSolverMultistepScheduler,
        "euler_a": EulerAncestralDiscreteScheduler,
        "ddim": DDIMScheduler,
        "pndm": PNDMScheduler,
    }

    def __init__(
        self,
        model_id: str = "runwayml/stable-diffusion-v1-5",
        scheduler: str = "dpm",
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.float16,
        enable_attention_slicing: bool = True,
        enable_xformers: bool = False,
        safety_checker: bool = False,
    ):
        """
        Initialize Stable Diffusion 1.5 pipeline

        Args:
            model_id: HuggingFace model ID
            scheduler: Scheduler type (dpm, euler_a, ddim, pndm)
            device: Device to run on (cuda, cpu, mps)
            torch_dtype: Data type (torch.float16 or torch.float32)
            enable_attention_slicing: Reduce VRAM usage
            enable_xformers: Use xformers for memory efficiency (requires installation)
            safety_checker: Enable NSFW safety checker
        """
        print(f"Loading Stable Diffusion 1.5: {model_id}")
        print(f"Device: {device}, dtype: {torch_dtype}")

        self.device = device
        self.torch_dtype = torch_dtype

        # Load pipeline
        self.pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
            use_safetensors=True,
        )

        # Set scheduler
        self._set_scheduler(scheduler)

        # Move to device
        self.pipe = self.pipe.to(device)

        # Memory optimizations
        if enable_attention_slicing:
            self.pipe.enable_attention_slicing()
            print("✓ Attention slicing enabled")

        if enable_xformers and device == "cuda":
            try:
                self.pipe.enable_xformers_memory_efficient_attention()
                print("✓ xFormers memory efficient attention enabled")
            except Exception as e:
                print(f"⚠ xFormers not available: {e}")

        # Safety checker
        if not safety_checker:
            self.pipe.safety_checker = None
            print("✓ Safety checker disabled")

        print("✓ Pipeline ready!")

    def _set_scheduler(self, scheduler_name: str):
        """Set the scheduler for the pipeline"""
        if scheduler_name not in self.SCHEDULERS:
            raise ValueError(f"Unknown scheduler: {scheduler_name}. Choose from {list(self.SCHEDULERS.keys())}")

        scheduler_class = self.SCHEDULERS[scheduler_name]
        self.pipe.scheduler = scheduler_class.from_config(self.pipe.scheduler.config)
        print(f"✓ Scheduler set to: {scheduler_name}")

    def generate(
        self,
        prompt: Union[str, List[str]],
        negative_prompt: Optional[Union[str, List[str]]] = None,
        width: int = 512,
        height: int = 512,
        num_inference_steps: int = 25,
        guidance_scale: float = 7.5,
        num_images_per_prompt: int = 1,
        seed: Optional[int] = None,
        eta: float = 0.0,
    ) -> List[Image.Image]:
        """
        Generate images from text prompt(s)

        Args:
            prompt: Text prompt or list of prompts
            negative_prompt: What to avoid in the image
            width: Image width (must be divisible by 8)
            height: Image height (must be divisible by 8)
            num_inference_steps: Number of denoising steps (15-50 recommended)
            guidance_scale: Prompt adherence (7.0-9.0 recommended)
            num_images_per_prompt: Number of images per prompt
            seed: Random seed for reproducibility
            eta: DDIM eta parameter (0.0 = deterministic)

        Returns:
            List of generated PIL Images
        """
        # Set random seed if provided
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)

        # Generate
        with torch.inference_mode():
            result = self.pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                width=width,
                height=height,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                num_images_per_prompt=num_images_per_prompt,
                generator=generator,
                eta=eta,
            )

        return result.images

    def generate_grid(
        self,
        prompt: str,
        rows: int = 2,
        cols: int = 2,
        **kwargs
    ) -> Image.Image:
        """Generate a grid of images from the same prompt"""
        num_images = rows * cols
        kwargs['num_images_per_prompt'] = num_images

        images = self.generate(prompt, **kwargs)
        return self._make_grid(images, rows, cols)

    @staticmethod
    def _make_grid(images: List[Image.Image], rows: int, cols: int) -> Image.Image:
        """Create image grid"""
        assert len(images) == rows * cols

        w, h = images[0].size
        grid = Image.new('RGB', size=(cols * w, rows * h))

        for i, img in enumerate(images):
            grid.paste(img, box=(i % cols * w, i // cols * h))

        return grid


def save_image(image: Image.Image, output_dir: str, prefix: str = "sd", timestamp: bool = True) -> str:
    """Save image with optional timestamp"""
    os.makedirs(output_dir, exist_ok=True)

    if timestamp:
        timestr = time.strftime("%Y%m%d_%H%M%S")
        filename = f"{prefix}_{timestr}.png"
    else:
        filename = f"{prefix}.png"

    filepath = os.path.join(output_dir, filename)
    image.save(filepath)
    return filepath


def main():
    parser = argparse.ArgumentParser(description="Generate images with Stable Diffusion 1.5")
    parser.add_argument("--prompt", type=str, default="a serene landscape with mountains and a lake, beautiful lighting, 4k, detailed", help="Text prompt")
    parser.add_argument("--negative", type=str, default="blurry, ugly, distorted, low quality", help="Negative prompt")
    parser.add_argument("--width", type=int, default=512, help="Image width")
    parser.add_argument("--height", type=int, default=512, help="Image height")
    parser.add_argument("--steps", type=int, default=25, help="Number of inference steps")
    parser.add_argument("--guidance", type=float, default=7.5, help="Guidance scale")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--num-images", type=int, default=1, help="Number of images to generate")
    parser.add_argument("--scheduler", type=str, default="dpm", choices=["dpm", "euler_a", "ddim", "pndm"], help="Scheduler type")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Output directory")
    parser.add_argument("--grid", action="store_true", help="Generate as grid")
    parser.add_argument("--grid-rows", type=int, default=2, help="Grid rows")
    parser.add_argument("--grid-cols", type=int, default=2, help="Grid columns")
    parser.add_argument("--device", type=str, default="cuda", help="Device (cuda/cpu/mps)")
    parser.add_argument("--fp32", action="store_true", help="Use FP32 instead of FP16")
    parser.add_argument("--safety-checker", action="store_true", help="Enable safety checker")
    parser.add_argument("--xformers", action="store_true", help="Enable xFormers")

    args = parser.parse_args()

    # Setup
    dtype = torch.float32 if args.fp32 else torch.float16

    generator = StableDiffusion15Generator(
        scheduler=args.scheduler,
        device=args.device,
        torch_dtype=dtype,
        safety_checker=args.safety_checker,
        enable_xformers=args.xformers,
    )

    print("\n" + "="*60)
    print("GENERATING IMAGES")
    print("="*60)
    print(f"Prompt: {args.prompt}")
    print(f"Negative: {args.negative}")
    print(f"Size: {args.width}x{args.height}")
    print(f"Steps: {args.steps}, Guidance: {args.guidance}")
    if args.seed:
        print(f"Seed: {args.seed}")
    print("="*60 + "\n")

    start_time = time.time()

    if args.grid:
        # Generate grid
        image = generator.generate_grid(
            prompt=args.prompt,
            negative_prompt=args.negative,
            width=args.width,
            height=args.height,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            seed=args.seed,
            rows=args.grid_rows,
            cols=args.grid_cols,
        )
        filepath = save_image(image, args.output_dir, prefix="grid")
        print(f"\n✓ Grid saved: {filepath}")
    else:
        # Generate individual images
        images = generator.generate(
            prompt=args.prompt,
            negative_prompt=args.negative,
            width=args.width,
            height=args.height,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            num_images_per_prompt=args.num_images,
            seed=args.seed,
        )

        for i, image in enumerate(images):
            filepath = save_image(image, args.output_dir, prefix=f"sd_{i+1}")
            print(f"✓ Image {i+1} saved: {filepath}")

    elapsed = time.time() - start_time
    print(f"\n⏱ Total time: {elapsed:.2f}s")


def example_usage():
    """Example usage patterns"""

    # Initialize generator
    generator = StableDiffusion15Generator(
        scheduler="dpm",  # Fast and high quality
        torch_dtype=torch.float16,
        enable_xformers=True,  # Requires: pip install xformers
    )

    # Example 1: Basic generation
    print("\n=== Example 1: Basic Generation ===")
    images = generator.generate(
        prompt="a beautiful sunset over the ocean, vibrant colors, professional photography",
        negative_prompt="blurry, ugly, low quality",
        num_inference_steps=25,
        guidance_scale=7.5,
        seed=42,
    )
    images[0].save("outputs/example1_sunset.png")
    print("✓ Saved: outputs/example1_sunset.png")

    # Example 2: High resolution with portrait orientation
    print("\n=== Example 2: Portrait Mode ===")
    images = generator.generate(
        prompt="portrait of a wise old wizard, detailed face, fantasy art, trending on artstation",
        negative_prompt="blurry, deformed, ugly, bad anatomy",
        width=512,
        height=768,
        num_inference_steps=30,
        guidance_scale=8.0,
    )
    images[0].save("outputs/example2_wizard.png")
    print("✓ Saved: outputs/example2_wizard.png")

    # Example 3: Generate multiple variations
    print("\n=== Example 3: Multiple Variations ===")
    images = generator.generate(
        prompt="cute corgi puppy playing in a meadow, sunny day, happy",
        negative_prompt="ugly, dark, sad",
        num_images_per_prompt=4,
        num_inference_steps=20,
        seed=123,
    )
    for i, img in enumerate(images):
        img.save(f"outputs/example3_corgi_{i+1}.png")
    print(f"✓ Saved {len(images)} variations")

    # Example 4: Create a grid
    print("\n=== Example 4: Grid Generation ===")
    grid = generator.generate_grid(
        prompt="abstract geometric art, colorful, minimalist",
        negative_prompt="realistic, photograph",
        rows=2,
        cols=2,
        num_inference_steps=25,
        seed=456,
    )
    grid.save("outputs/example4_grid.png")
    print("✓ Saved: outputs/example4_grid.png")

    # Example 5: Landscape mode
    print("\n=== Example 5: Landscape Mode ===")
    images = generator.generate(
        prompt="epic fantasy landscape, mountains, castle, dramatic lighting, concept art",
        negative_prompt="blurry, low quality, ugly",
        width=768,
        height=512,
        num_inference_steps=30,
        guidance_scale=8.5,
    )
    images[0].save("outputs/example5_landscape.png")
    print("✓ Saved: outputs/example5_landscape.png")


if __name__ == "__main__":
    # Check if running with command line arguments
    import sys

    if len(sys.argv) > 1:
        main()
    else:
        print("Running examples...")
        print("For command-line usage, run with --help flag")
        print("\nStarting example generation...\n")
        example_usage()
