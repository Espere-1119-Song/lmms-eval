import os, sys, numpy as np

# Ensure repo root is on PYTHONPATH when running as a script
_CUR_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_CUR_DIR, ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from lmms_eval.models.simple.doneright_visualize import inference
import matplotlib.pyplot as plt
npz = 'nsa_results/vsibench_top10/gates_mixnsa.npz'
out_dir = 'visualize/gate_corr_all_layers'
os.makedirs(out_dir, exist_ok=True)
gates = np.load(npz)
L = gates['g_cmp'].shape[0]
for li in range(L):
    fig, _ = inference(gates, layer=li, save_path=f'{out_dir}/gate_corr_L{li}.png', show=False)
    # Close figure to avoid accumulating many open figures
    plt.close(fig)
print(f'done: saved {L} figures to {out_dir}')
