# FFT length and kernel parity

The [driver](check_fft_parity.py) compiles two C probes against the current
core sources. It compares FFT lengths with an independent enumeration of
factors 2, 3, 5 and 7. The even-length selector is checked for every request
from 2 through 100000, named parity cases and integer boundaries. Child
processes check refusal behavior at invalid lengths.

The production probe calls scalar `J_abl` and tensor `J_abJ1J2Jk` FAST-PT
kernels. It compares repeated scalar calls across processes and thread counts.
Its `check_tail` calls test high-k extrapolation for both kernels at 32 and 34
input samples. The supplied tail and an internally extrapolated tail must
agree within `5e-12` times the peak absolute output. A repeated internal
tail call must agree bitwise.

Start in `cocoa/Cocoa` with Cocoa's environment active and its C compiler,
GSL and FFTW available. Follow the [common thread setup](../README.md#common-setup).

**Step :one:** Load Cocoa's paths.

```bash
source start_cocoa.sh
```

**Step :two:** Enter the core repository.

```bash
cd external_modules/code/cosmolike_core
```

**Step :three:** Run the driver.

```bash
python shared_test_units/tests/native_checks/fft_parity_check/check_fft_parity.py
```

The expected final line is `fft parity check: PASS`. The driver removes its
temporary probe build on exit. A failed assertion names the affected request
or kernel comparison.
