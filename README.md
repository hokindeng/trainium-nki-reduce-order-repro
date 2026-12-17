# tensor_reduce add: different summation order, and -0.0 becomes +0.0, in nki.simulate

**Area:** simulator vs device · **Status:** reproduces on the latest Neuron releases (2026-12-17) · **Run time:** under a minute

`nisa.tensor_reduce(op=nl.add)` on the vector engine. The device adds strictly left to right (bit-equal on every row); `nki.simulate` uses NumPy's pairwise sum (bit-equal on every row). On sums that cancel the results differ by many ULP. A row of `-0.0` sums to `-0.0` on the device and `+0.0` in `nki.simulate`. The compiled-program simulation matches the device.

## Expected

`nki.simulate` should sum in the hardware's order, as the compiled-program simulation does.

## Why it matters

Tests that compare device output with `nki.simulate` bit for bit fail; tests that compare with a tolerance can pass in simulation and fail on cancelling sums on the device.

## Run

Needs a trn2 instance; uses one NeuronCore.

```bash
pip install --extra-index-url https://pip.repos.neuron.amazonaws.com \
    nki==0.8.0 neuronx-cc==2.29.16866.0 nrtpy==2.36.8 numpy
python run.py
```

The last line is `VERDICT: REPRODUCED` or `VERDICT: NOT REPRODUCED`. To pick a core: `NEURON_RT_VISIBLE_CORES=3 python run.py`.

Files: `run.py` (the kernel and the check), `trn.py` (small helpers: compile once, run in `nki.simulate`, in the compiled-program simulation and on the device). `trn.py` uses private names of nki 0.8.0 to compile without executing; it is the only file to adapt on another release.

## Output on trn2

```text
tensor_reduce add: summation order and the sign of zero

device:
   bit-equal to left to right                   : 100.00 % of rows
   bit-equal to NumPy pairwise (np.add.reduce)  :   0.00 % of rows
   row of -0.0 sums to np.float32(-0.0) (sign bit 1)

nki.simulate:
   bit-equal to left to right                   :   0.00 % of rows
   bit-equal to NumPy pairwise (np.add.reduce)  : 100.00 % of rows
   row of -0.0 sums to np.float32(0.0) (sign bit 0)

compiled-program simulation:
   bit-equal to left to right                   : 100.00 % of rows
   bit-equal to NumPy pairwise (np.add.reduce)  :   0.00 % of rows
   row of -0.0 sums to np.float32(-0.0) (sign bit 1)

device vs nki.simulate: 127 of 127 rows differ, up to 1093632 ULP

VERDICT: REPRODUCED -- device sums left to right; nki.simulate sums pairwise and loses the sign of -0.0
```

Full log: [`results/2026-12-17_trn2.log`](results/2026-12-17_trn2.log).

## Environment

| | |
|---|---|
| Instance | trn2.48xlarge, one NeuronCore, `NEURON_LOGICAL_NC_CONFIG=1` (also seen on trn2.3xlarge, 2026-12-10) |
| OS / driver | Ubuntu 24.04.5, aws-neuronx-dkms 2.32.6.0 |
| Packages | nki 0.8.0, neuronx-cc 2.29.16866.0, nrtpy 2.36.8, libnrt 2.36.8, numpy 2.5.5, Python 3.12.3 |

These are the newest releases on pip.repos.neuron.amazonaws.com as of 2026-12-17.

## Context

Found while writing numerical NKI kernels for Trainium2. Reported to the AWS Neuron team.

Author: Hokin Deng <hokinxqdeng@gmail.com> · License: Apache-2.0
