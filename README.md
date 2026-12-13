# Qwen3.5-4B SFT on PixMo-Points

| Setting | Value |
|---|---|
| Method | Full fine-tune, thinking on; LLM + merger trained, ViT frozen |
| Loss | Assistant turn only, including `<\|im_end\|>`; mean over the step's tokens |
| Optimizer | AdamW, betas 0.9/0.999, eps 1e-8, weight decay 0 |
| Learning rate | 1e-5, cosine, 3% warmup |
| Grad clip | 1.0 |
| Batch | 64 per optimizer step (micro-batch x gradient accumulation), 2 epochs |
| Precision | bf16 weights; FP32 AdamW moments; Kahan-compensated updates |
| Image cap | `max_pixels = 1048576` |
| Max length | 4096 tokens; longer samples dropped |
| Eval loss | 2% of train held out by image |
| Seed | 0 |
