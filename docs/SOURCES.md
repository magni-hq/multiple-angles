# Sources (checked 2026-12-17)

* LoRA: https://huggingface.co/fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA (commit `e3066224`, Apache-2.0,
  PEFT r=16 alpha=16, BF16, all 60 blocks: attn q/k/v/out + add_* , img/txt MLP, img_mod/txt_mod).
* fal hosted defaults (28 steps, guidance 4.5, lora_scale 1):
  https://fal.ai/models/fal-ai/qwen-image-edit-2511-multiple-angles/llms.txt
* Base model: https://huggingface.co/Qwen/Qwen-Image-Edit-2511 (40 steps, true_cfg 4.0 on the card).
* Lightning 4-step: https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning ,
  scheduler: https://github.com/ModelTC/Qwen-Image-Lightning/blob/main/generate_with_diffusers.py
* WaveSpeed: https://wavespeed.ai/models/wavespeed-ai/qwen-image/edit-multiple-angles (~15 s estimate)
* SGLang Diffusion cookbook (Edit-2511 on B200, 35.3 s; GGUF on RTX PRO 6000):
  https://docs.sglang.io/cookbook/diffusion/Qwen-Image/Qwen-Image-Edit.md
* vLLM-Omni report: https://arxiv.org/pdf/2610.09307 (H100, 512², 20 steps: 13.84 s; Cache-DiT 3.59 s)
* Nunchaku (SVDQuant INT4/NVFP4; official checkpoints up to Edit-2509): https://github.com/nunchaku-ai/nunchaku
* SageAttention3 (FP4 attention, sm_120): https://arxiv.org/abs/2505.11594
* Modal GPU types: https://modal.com/docs/guide/gpu
