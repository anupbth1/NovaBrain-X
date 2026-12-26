# NovaBrain-X 20M Training Report

## Overview
- Model: NovaBrain-X ~20M parameters
- Dataset: SimpleWiki text (BPE tokenizer, vocab_size=2048)
- Training duration: 200 optimizer steps
- Sequence length: 128
- Batch size: 2 + gradient accumulation (4)
- Learning rate: 0.0003 (cosine decay, warmup=20)
- Weight decay: 0.1
- Device: cpu (CPU-only)

## Parameter Count
- Total parameters: 20,137,921 (~20.1M)

## Training History
- Final train loss: 0.0346
- Final val loss: 1.0106
- Best val loss: 1.0106
- Loss decreased: True

## Checkpoint Files
- Final: C:\project16\NovaBrainNext\experiments/novabrain_x_simplewiki_20m\checkpoint_final.pt
- Best val: C:\project16\NovaBrainNext\experiments/novabrain_x_simplewiki_20m\checkpoint_best.pt
- Step checkpoints: experiments/novabrain_x_simplewiki_20m/checkpoint_step_*.pt

## Inference
Generated text samples available in training log.

## Next Steps
- Longer training (more steps, more data)
- Hyperparameter search (lr, batch size, grad accum)
- Evaluate with lm_eval or similar benchmark

## Preservation
- Existing CharLM pilot checkpoint preserved at experiments/pilot_20m_checkpoint.pt
- All Phase 4 research evidence unchanged
- Original NovaBrain-X checkpoints untouched
