# Vendored code notice

`core.py` and `hub.py` are vendored from the **summerMC Diffusion-Qwen3.5**
series (`summerAIO/Diffusion-Qwen3.5-4B` on Hugging Face), which is released
under Apache-2.0.

Upstream: https://huggingface.co/summerAIO/Diffusion-Qwen3.5-4B

Only the bidirectional/surgery and masked-diffusion helpers are used locally;
the Triton acceleration module (`dqwen/accel.py`) is not vendored. The files
are kept here so the prototype is reproducible without network access to the
model repository.
