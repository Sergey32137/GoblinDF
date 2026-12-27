"""Run or combine FP64/GEMMul8 benchmark tables for consumer cards."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(os.environ.get('MIXPREC_ROOT', Path(__file__).resolve().parent.parent))
SYSTEMS = ('M', 'B1', 'B2', 'K1b')
SOLVENTS = ('none', 'smd')


def load(path):
    records = {}
    for line in Path(path).read_text().splitlines():
        item = json.loads(line)
        if 'key' in item and 'measured' in item:
            records[item['key']] = item
    return records


def device_info(record, card=None, memory_gib=None):
    if card and memory_gib:
        return card, float(memory_gib)
    import pynvml
    pynvml.nvmlInit()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0]
    handle = (pynvml.nvmlDeviceGetHandleByUUID(visible) if visible.startswith('GPU-')
              else pynvml.nvmlDeviceGetHandleByIndex(int(visible)))
    name = card or pynvml.nvmlDeviceGetName(handle)
    memory = float(memory_gib) if memory_gib else pynvml.nvmlDeviceGetMemoryInfo(handle).total/2**30
    return name, memory


def make_rows(fp64, gemmul8, card=None, memory_gib=None):
    rows = []
    for solvent in SOLVENTS:
        for system in SYSTEMS:
            key = f'{system}_{solvent}'
            if key not in fp64 or key not in gemmul8:
                continue
            ref_record, test_record = fp64[key], gemmul8[key]
            ref, test = ref_record['measured'], test_record['measured']
            card_name, memory = device_info(test_record, card, memory_gib)
            molecule = f"{system} {'gas' if solvent == 'none' else 'SMD'}"
            ref_grad = np.asarray(ref_record['gradients'][-1])
            test_grad = np.asarray(test_record['gradients'][-1])
            common = {
                'card': card_name, 'memory_GiB': round(memory, 1),
                'molecule': molecule, 'basis_functions': test_record['nao'],
                'peak_MiB': None, 'abs_dE_Eh': None, 'dgrad_max_Eh_bohr': None,
            }
            rows.append(common | {
                'mode': 'FP64', 'scf_s': ref['t_scf_s'],
                'gradient_s': ref['t_grad_s'], 'step_s': ref['t_step_s'],
                'peak_MiB': ref['peak_gpu_MiB'],
            })
            rows.append(common | {
                'mode': f"GEMMul8-{test_record['moduli']}",
                'scf_s': test['t_scf_s'], 'gradient_s': test['t_grad_s'],
                'step_s': test['t_step_s'], 'peak_MiB': test['peak_gpu_MiB'],
                'abs_dE_Eh': abs(test['E_total']-ref['E_total']),
                'dgrad_max_Eh_bohr': float(np.abs(test_grad-ref_grad).max()),
            })
    return rows


def render(rows):
    lines = [
        '| card | memory (GiB) | molecule | basis functions | mode | SCF (s) | gradient (s) | step (s) | peak MiB | `|ΔE|` (Eh) | max `|Δgradient|` (Eh/bohr) |',
        '|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|',
    ]
    order = {key: i for i, key in enumerate(
        [f'{s}_{v}' for v in SOLVENTS for s in SYSTEMS])}
    rows = sorted(rows, key=lambda row: (
        row['memory_GiB'], row['card'],
        order.get(row['molecule'].replace(' gas', '_none').replace(' SMD', '_smd'), 99),
        row['mode'] != 'FP64'))
    for row in rows:
        de = '—' if row['abs_dE_Eh'] is None else f"{row['abs_dE_Eh']:.2e}"
        dg = '—' if row['dgrad_max_Eh_bohr'] is None else f"{row['dgrad_max_Eh_bohr']:.2e}"
        lines.append(
            f"| {row['card']} | {row['memory_GiB']:.1f} | {row['molecule']} "
            f"| {row['basis_functions']} | {row['mode']} | {row['scf_s']:.3f} "
            f"| {row['gradient_s']:.3f} | {row['step_s']:.3f} | {row['peak_MiB']:.0f} "
            f"| {de} | {dg} |")
    return '\n'.join(lines)+'\n'


def write(rows, output):
    base = Path(output)
    base.parent.mkdir(parents=True, exist_ok=True)
    base.with_suffix('.json').write_text(json.dumps(rows, indent=2)+'\n')
    base.with_suffix('.md').write_text(render(rows))
    print(base.with_suffix('.md'))


def run(args):
    fp64_path = Path(f'{args.output}_fp64.jsonl')
    gemm_path = Path(f'{args.output}_gemmul8.jsonl')
    for path in (fp64_path, gemm_path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)
    for solvent in args.solvents:
        for system in args.systems:
            for lane, path in (('fp64', fp64_path), ('gemmul8', gemm_path)):
                command = [
                    sys.executable, str(ROOT/'scripts'/'bench_stage2.py'),
                    '--sys', system, '--solv', solvent, '--lane', lane,
                    '--repeat', str(args.repeat), '--stage', '3', '--tag', '_table',
                    '--out', str(path),
                ]
                if lane == 'gemmul8':
                    workspace = (args.k_workspace_gib
                                 if system == 'K1b' and args.k_workspace_gib is not None
                                 else args.workspace_gib)
                    command += ['--cderi', '1', '--gradient', '1',
                                '--cderi-cache-mib', str(args.cderi_cache_mib),
                                '--workspace-gib', str(workspace)]
                subprocess.run(command, check=True)
    return make_rows(load(fp64_path), load(gemm_path), args.card, args.memory_gib)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-records', nargs=2, metavar=('FP64', 'GEMMUL8'))
    parser.add_argument('--combine', nargs='+', metavar='TABLE_JSON')
    parser.add_argument('--output', default=str(ROOT/'out'/'mixedprec_table'))
    parser.add_argument('--card')
    parser.add_argument('--memory-gib', type=float)
    parser.add_argument('--systems', nargs='+', choices=SYSTEMS, default=SYSTEMS)
    parser.add_argument('--solvents', nargs='+', choices=SOLVENTS, default=SOLVENTS)
    parser.add_argument('--repeat', type=int, default=2)
    parser.add_argument('--cderi-cache-mib', type=float, default=1280)
    parser.add_argument('--workspace-gib', type=float, default=0.25)
    parser.add_argument('--k-workspace-gib', type=float)
    args = parser.parse_args()
    if args.repeat < 2:
        parser.error('--repeat must be at least 2; the second run is reported')
    if args.combine:
        rows = []
        for path in args.combine:
            rows.extend(json.loads(Path(path).read_text()))
    elif args.from_records:
        rows = make_rows(load(args.from_records[0]), load(args.from_records[1]),
                         args.card, args.memory_gib)
    else:
        rows = run(args)
    write(rows, args.output)


if __name__ == '__main__':
    main()
