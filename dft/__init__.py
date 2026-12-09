"""dft: distributed fine-tuning of BAAI/bge-m3 for AR/EN/FR alignment.

Targets PyTorch 1.12.1 / CUDA 10.2 / Quadro K5000 (sm_30) workers and a CPU-only master.
Keep the code Python 3.8 compatible and free of torch>=1.13 APIs.
"""
