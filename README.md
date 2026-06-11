# LLM Transformer Visualizer

An educational web app for visualizing the forward pass, backward pass, and
optimizer updates of transformer-based language models — both the canonical
2017 encoder-decoder Transformer and modern decoder-only LLMs (RoPE, GQA,
SwiGLU, RMSNorm, etc.).

The app runs real PyTorch computations on small, inspectable models and
exposes a structured execution trace to a Next.js/React frontend. Polished
step-by-step animations are rendered with Manim Community Edition (Manim CE)
and embedded alongside an interactive tensor/formula inspector.

## Status

This repository currently contains only the project specification. No
application code has been scaffolded yet.

See [SPEC.md](./SPEC.md) for the full build-ready technical specification,
including architecture, API design, trace schema, model design, milestones,
and implementation order.

## Planned stack

- **Frontend:** Next.js + React + TypeScript, Zustand/Redux Toolkit, KaTeX/MathJax
- **Backend:** Python + FastAPI + PyTorch
- **Animation engine:** Manim Community Edition (Manim CE)
