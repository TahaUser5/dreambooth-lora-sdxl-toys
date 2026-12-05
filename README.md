# 🧸 DreamBooth LoRA on SDXL — Three Toy Subjects on a Kaggle T4

> Teaching Stable Diffusion XL three specific real-world objects (an **RC car**, a **rubber duck** and a **robot toy**) from only **4–5 photos each**, using DreamBooth + LoRA with background-swap data augmentation on a 15 GB Kaggle T4.

[![Robot toy LoRA vs SD 1.5 vs base SDXL](results/robot_toy_comparison_grid.png)](results/robot_toy_comparison_grid.png)

<sub>Rows: *On the Moon · As a Samurai · Underwater*. Columns: SD 1.5 → base SDXL → **our SDXL LoRA**. The LoRA keeps the exact robot (white body, blue accents, orange ring) while the other two columns invent a generic robot.</sub>

---

## 📌 Overview

This repo is the follow-up to [`dreambooth-lora-sdxl`](https://github.com/TahaUser5/dreambooth-lora-sdxl), which trained two subjects (wolf and sloth plushies) in one notebook. Here each subject gets its **own self-contained notebook** with the same recipe, so every LoRA is trained, evaluated and stress-tested independently.

| Subject | Trigger token | Class prompt | Notebook | Real photos |
| --- | --- | --- | --- | --- |
| 🚗 RC car | `def` | `rc car` | [`notebooks/rc_car_lora.ipynb`](notebooks/rc_car_lora.ipynb) | 5 |
| 🦆 Duck toy | `ghi` | `duck toy` | [`notebooks/duck_toy_lora.ipynb`](notebooks/duck_toy_lora.ipynb) | 4 |
| 🤖 Robot toy | `jkl` | `robot toy` | [`notebooks/robot_toy_lora.ipynb`](notebooks/robot_toy_lora.ipynb) | 5 |

Training images come from the [Google DreamBooth dataset](https://github.com/google/dreambooth).

---

## 🗂️ Repository Structure

```
dreambooth-lora-sdxl-toys/
│
├── notebooks/
│   ├── rc_car_lora.ipynb
│   ├── duck_toy_lora.ipynb
│   └── robot_toy_lora.ipynb
│
├── results/
│   ├── rc_car_comparison_grid.png
│   ├── rc_car_backgrounds_showcase.png
│   ├── rc_car_failure_cases.png
│   ├── duck_toy_comparison_grid.png
│   ├── duck_toy_backgrounds_showcase.png
│   ├── duck_toy_failure_cases.png
│   ├── robot_toy_comparison_grid.png
│   ├── robot_toy_backgrounds_showcase.png
│   └── robot_toy_failure_cases.png
│
├── LICENSE
└── README.md
```

---

## ⚙️ Pipeline

All three notebooks are identical except for the subject name, trigger token and the failure-case prompts. Each runs 11 cells in four phases.

### Phase 1 — Setup (cells 1–3)
- Installs `diffusers` from source plus `peft>=0.17`, `xformers`, `bitsandbytes` and `rembg[gpu]`
- Writes a single-process FP16 `accelerate` config
- Logs in to Hugging Face (Kaggle secret `HF_TOKEN`) and clones the Google DreamBooth dataset

### Phase 2 — Data preparation (cells 4–7)
1. **Class images (prior preservation):** 100 images of `a photo of <class>` generated with SDXL (25 steps)
2. **Backgrounds:** 20 diverse scenes (living room, beach, snow, city night, forest…) generated with SD 1.5 at 512×512
3. **Subject extraction:** background removal with `rembg` (`isnet-general-use`)
4. **Compositing:** each cut-out is pasted onto 4 backgrounds, centred at 55 % canvas height, with Gaussian-feathered alpha edges (radius 1.5)
5. **Mask sanity check:** images whose mask covers <10 % or >85 % of the frame are not augmented

| Subject | Real | Augmented | Total training images | Skipped by mask check |
| --- | --- | --- | --- | --- |
| RC car | 5 | 16 | 21 | 1 |
| Duck toy | 4 | 12 | 16 | 1 |
| Robot toy | 5 | 20 | 25 | 0 |

The skipped image is still used as a real training image; it just isn't composited.

### Phase 3 — LoRA training (cell 8)
Runs the official `train_dreambooth_lora_sdxl.py` from `diffusers` through `accelerate`, pinned to the second T4 (`CUDA_VISIBLE_DEVICES=1`). Weights are saved locally and pushed to a private Hugging Face repo (edit `HF_USER` in cell 8 to use your own account).

### Phase 4 — Inference & evaluation (cells 9–11)
- **Background showcase:** the subject in 6 scenes (moon, snowy forest, beach, racing track, underwater, white studio)
- **Comparison grid:** SD 1.5 vs base SDXL vs SDXL + LoRA, same prompts and seed
- **Failure-case stress test:** three prompts per subject chosen to break the LoRA

---

## 🔧 Training Configuration

| Parameter | Value |
| --- | --- |
| Base model | `stabilityai/stable-diffusion-xl-base-1.0` |
| LoRA rank | 32 |
| Learning rate | 1e-4, cosine schedule, 100 warm-up steps |
| Max train steps | 600 |
| Resolution | 768 px |
| Batch size | 1 × 4 gradient accumulation (effective 4) |
| Prior preservation | on, loss weight 1.0, 100 class images |
| Precision | FP16 mixed precision |
| Optimizer | 8-bit Adam (`bitsandbytes`) |
| Memory savers | gradient checkpointing, xformers attention |
| Seed | 42 |
| Instance prompt | `a photo of <token> <class>` |
| Hardware | Kaggle, Tesla T4 (15.6 GB) |

**Inference settings:** SDXL base with the `madebyollin/sdxl-vae-fp16-fix` VAE, model CPU offload, 30 steps, LoRA adapter weight **0.85**.

---

## 🖼️ Results

Evaluation here is **qualitative** (side-by-side generations with fixed seeds). No CLIP-I or DINO scores are computed in these notebooks.

### 🚗 RC Car

![RC car comparison grid](results/rc_car_comparison_grid.png)

![RC car in different environments](results/rc_car_backgrounds_showcase.png)

### 🦆 Duck Toy

![Duck toy comparison grid](results/duck_toy_comparison_grid.png)

![Duck toy in different environments](results/duck_toy_backgrounds_showcase.png)

### 🤖 Robot Toy

![Robot toy comparison grid](results/robot_toy_comparison_grid.png)

![Robot toy in different environments](results/robot_toy_backgrounds_showcase.png)

**What the comparisons show**
- **SD 1.5** usually fails the subject entirely (the "samurai" row turns into a person) or produces a generic version.
- **Base SDXL** gives a plausible toy but a different one each time.
- **SDXL + LoRA** keeps the subject's identity (colour scheme, proportions, distinctive parts) while following the new scene, outfit and lighting.

---

## ⚠️ Failure Cases (Honest Limitations)

Each subject was pushed with three prompts that ask for something the 4–5 training photos can't teach: an unusual pose, an extreme close-up of internals, and a complex action.

![RC car failure cases](results/rc_car_failure_cases.png)
![Duck toy failure cases](results/duck_toy_failure_cases.png)
![Robot toy failure cases](results/robot_toy_failure_cases.png)

| Failure type | What happened |
| --- | --- |
| **Spatial / pose** (knot, lotus pose) | Prompts are read literally: the RC car and robot get wires or cables wrapped around them rather than bending; the duck sits cross-legged but gains an invented purple outfit |
| **Scale / internals** (macro of gears, circuits) | The subject disappears. The LoRA only saw exteriors, so the model falls back to generic gears and circuit boards |
| **Complex interaction** (guitar, typing, gymnastics) | The RC car carries a guitar instead of playing it, and the duck stands on the keyboard with spread wings instead of typing. The robot gymnastics prompt is the one that mostly works |

---

## 🚀 How to Run

### Requirements
- Kaggle account with a **GPU T4 ×2** session (one T4 is used for class-image generation, the other for training)
- Hugging Face account and token stored as Kaggle secret `HF_TOKEN`
- Access to `stabilityai/stable-diffusion-xl-base-1.0`

### Steps
1. Upload one of the notebooks from `notebooks/` to Kaggle and enable the GPU accelerator.
2. Add your token as the secret `HF_TOKEN`.
3. In cell 8, change `HF_USER` to your Hugging Face username (or remove the upload block).
4. Run cells 1–8 to prepare data and train (the training cell skips itself if weights already exist).
5. Run cells 9–11 to reproduce the showcase, comparison grid and failure cases.

### Using a trained LoRA

```python
import torch
from diffusers import DiffusionPipeline, AutoencoderKL

vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16)
pipe = DiffusionPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    vae=vae, torch_dtype=torch.float16, variant="fp16", use_safetensors=True,
)
pipe.enable_model_cpu_offload()

pipe.load_lora_weights("./lora_robot_toy_sdxl_r32", adapter_name="robot_toy")
pipe.set_adapters(["robot_toy"], adapter_weights=[0.85])

image = pipe(
    "a photo of jkl robot toy sitting on the moon, dramatic lighting, 8k",
    num_inference_steps=30,
).images[0]
image.save("robot_on_the_moon.png")
```

Trigger tokens: RC car `def`, duck `ghi`, robot `jkl`. Always use the matching token in the prompt.

---

## 🧰 Environment

```
Platform:   Kaggle (Ubuntu), 2× Tesla T4 (15.6 GB each)
Python:     3.12
diffusers:  installed from source (huggingface/diffusers)
PEFT:       >=0.17.0
Extras:     xformers, bitsandbytes, rembg[gpu] (isnet-general-use)
```

---

## 📚 References & Credits

- **DreamBooth** — Ruiz et al., 2022 · [arXiv:2208.12242](https://arxiv.org/abs/2208.12242)
- **LoRA** — Hu et al., 2021 · [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- **SDXL** — Podell et al., 2023 · [arXiv:2307.01952](https://arxiv.org/abs/2307.01952)
- **IS-Net / rembg** — [xuebinqin/DIS](https://github.com/xuebinqin/DIS)
- **DreamBooth dataset** — [google/dreambooth](https://github.com/google/dreambooth)
- **Diffusers** — Hugging Face

---

## 👤 Author

**Taha Tanvir** · [@TahaUser5](https://github.com/TahaUser5)

## 📄 License

Code in this repo is released under the MIT License. SDXL 1.0 and any LoRA weights derived from it are subject to the [CreativeML Open RAIL++-M License](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md). Training photos belong to the Google DreamBooth dataset.
