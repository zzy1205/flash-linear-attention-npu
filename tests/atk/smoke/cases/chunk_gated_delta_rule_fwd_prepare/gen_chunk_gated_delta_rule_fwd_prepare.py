"""Reuse the standalone chunk_gated_delta_rule_fwd_prepare profiles for arch35 smoke."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parent / "common")]

# The standalone module also registers the generator used by the local ATK YAML.
from chunk_gated_delta_rule_fwd_prepare import gen_chunk_gated_delta_rule_fwd_prepare as upstream
from double_benchmark_cases import double_benchmark_cases, write_arch35


def accuracy_cases():
    cases = [upstream._case_json(spec, i) for i, spec in enumerate(upstream.PROFILES)]
    return double_benchmark_cases(cases)


if __name__ == "__main__":
    write_arch35(upstream.OP_NAME, accuracy_cases)
