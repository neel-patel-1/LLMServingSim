"""HeteroSwitch usage demo — how a heterogeneous config becomes a per-device fabric.

A pool P declares its aggregate scale-up bandwidth gamma_P = nu_P * bw_port (GB/s)
via the optional per-instance "pool_bw". config_builder._create_network_config then
gives each of the pool's n_P devices its own link at gamma_P / n_P = lambda_link^P
(the formulation's per-device port share). Mixed pools -> a 1-dim flat Switch with a
`bandwidth_per_device` vector; the C++ Helper builds a HeteroSwitch from it.
"""
import tempfile, os, sys
# Make `serving` importable regardless of cwd (repo root = parent of this file's dir).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from serving.core.config_builder import _create_network_config

# A DSV3 heterogeneous-expert replica: hot experts on a b200 pool, cold experts on
# a slower "Raptor" pool. Numbers are illustrative (gamma_P in GB/s).
instances = [
    # Pool A (hot / b200): nu=18 ports * ~44.4 GB/s = gamma_A ~= 800 GB/s over 8 devices
    {"hardware": "b200",   "num_npus": 8, "pool_bw": 800.0, "tp_size": 8, "ep_size": 8, "pp_size": 1, "pd_type": None, "dp_group": "R0"},
    # Pool B (cold / Raptor): gamma_B ~= 200 GB/s over 4 devices  -> 32->4 incast onto it
    {"hardware": "raptor", "num_npus": 4, "pool_bw": 200.0, "tp_size": 4, "ep_size": 4, "pp_size": 1, "pd_type": None, "dp_group": "R0"},
]

out = os.path.join(tempfile.mkdtemp(), "network.yml")
_create_network_config(out, instances, link_bw=16, link_latency=500)

print("Pool A (hot/b200):   gamma_A=800 GB/s / n=8  -> 100 GB/s per device")
print("Pool B (cold/raptor):gamma_B=200 GB/s / n=4  ->  50 GB/s per device")
print("\n--- emitted astra-sim network.yml ---")
with open(out) as f:
    print(f.read())

# Contrast: a HOMOGENEOUS config (no pool_bw) must emit the stock scalar path.
inst_homog = [{"hardware": "b200", "num_npus": 8, "tp_size": 8, "ep_size": 8, "pp_size": 1, "pd_type": None, "dp_group": "R0"}]
out2 = os.path.join(tempfile.mkdtemp(), "network_homog.yml")
_create_network_config(out2, inst_homog, link_bw=100, link_latency=500)
print("--- homogeneous config (no pool_bw) -> stock FullyConnected, no bandwidth_per_device ---")
with open(out2) as f:
    print(f.read())
