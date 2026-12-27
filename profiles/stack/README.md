# MI stack comparison fixtures

RC4 uses `profiles/rc/mi-released-rc4.yaml` and `tools/mi_rc4.py`.
The stack manifest here retains the engineering controls for CPU comparisons.
It excludes the failed Restore experiment and pins the frozen RC3b manifest.
Do not use the stack rows as release settings. See TRUNKS.md for decisions.

Run `python3 -B tools/check_mi_stack.py` for the comparison fixtures and
`python3 -B tools/check_mi_rc4.py` for the candidate launches.
For cold-start generated kernel checks, use the same shape, TP and settings
on both starts with separate empty caches and TORCH_LOGS=output_code.
Run `python3 -B tools/check_mi_stack.py --compare-kernels A.log B.log --tp 2`
with both ranks in each log.
