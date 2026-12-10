# Lab 7: a better backbone, mixed precision to pay for it, and the final choice

Lab 6 put an ImageNet ResNet-18 into your competition repository at 512 px.
Today you write the code that makes a bigger backbone affordable on Kaggle's
T4, measure what each candidate backbone buys and costs, train the best one,
find out where its errors are, and choose your two final submissions.

**As in lab 6, every change is described below, file by file.** You make the
changes in your own competition repository. Where this page shows code, paste
it where the text says. Where it says **TASK**, you get a skeleton: paste it,
then replace only the lines marked `# TODO`.

| | what | where | for whom | clock |
|---|---|---|---|---|
| 0 | your repository at lab 6's end, and the base | [Before the lab](#before-the-lab) | everyone | before the lab, or 0:00–0:10 |
| **TASK 1** | AMP, automatic mixed precision: float16 and the GradScaler for the T4 | `src/amp.py` (new) | you write it, 7 lines | 0:10–0:25 |
| 1 | `src/train.py` and `src/config.py` use your `src/amp.py`; why the scaler | `src/train.py`, `src/config.py`, `scripts/amp_gradients.py` (new) | given | 0:20–0:25 |
| 2 | `split_backbone` knows EfficientNet and ConvNeXt | `src/model.py` | given, if missing | 0:25 |
| **TASK 2** | what a backbone buys, what it costs; your choice trains | `scripts/backbones.py` (new), `configs/<backbone>_512.yaml` (new) | you write it, 6 lines + 2 config lines | 0:25–0:45 |
| **TASK 3** | where the errors are: residuals by family, next to the baseline | `scripts/residuals.py` (new) | you write it, 4 lines | 0:45–1:00 |
| ⭐ | E1 768 px; E2 the mirror; E3 EfficientNet-B0 | configs, `src/augment.py` | while your backbone trains | 1:00–1:10 |
| **TASK 4** | compare, submit, log, choose two | `EXPERIMENTS.md`, Kaggle | you run it and decide | 1:10–1:25 |
| | commit and push | | everyone | 1:25–1:30 |
| | Kaggle notebook with two GPUs | [the last section](#kaggle-two-t4s) | if you have no GPU | |

## How to work today

Every code block on this page is complete: copy it with the copy button at
its top right (on GitHub). In a TASK you get a **skeleton**: paste all of it
into the new file, then replace only the lines marked `# TODO`. **Below** each
skeleton come its hints and its solution, folded (click ▸ to open them), with
the clock time at which to open the solution. Use them in this order:

1. **Try the TODO yourself**, with the lecture and the file's docstring.
2. **Stuck for more than 5 minutes?** Open that TODO's hint.
3. **At the clock time, open the solution.** It gives every TODO's lines, then
   the whole file with the lines you had to write marked `# ← TODO n`. Paste
   it over your file and read the marked lines. Starting the training on time
   matters more than writing every line yourself.

| clock | where you should be | check | open the solution by |
|---|---|---|---|
| 0:10 | [Before the lab](#before-the-lab) done; the base complete or training | `ls models/resnet18` | |
| 0:25 | TASK 1 written, step 1 pasted | `python -m src.amp --check`: every line PASS | 0:20 |
| 0:30 | TASK 2a: the ImageNet table | `python scripts/backbones.py facts` | 0:28 |
| 0:38 | TASK 2b: your cost table | `python scripts/backbones.py cost` | 0:36 |
| 0:45 | TASK 2c: your backbone's four folds training | its first epoch's line | 0:42 |
| 1:00 | TASK 3: the residuals of the base | `python scripts/residuals.py --check`: every line PASS | 0:55 |
| 1:25 | TASK 4: the upload, the two selected | your row on the leaderboard | 1:20 |

**Commands.** Every `python` command below runs from your repository's root,
inside the container, as in lab 6: put `docker compose run --rm dev` in front
of it, for example `docker compose run --rm dev python -m src.amp --check`.
`git` and `ls` run as they are. With the GPU switched on in `.env` (the
reference's README explains how), every command uses the GPU. On Kaggle, see
[the last section](#kaggle-two-t4s).

**Training runs in a second terminal.** Four folds take a quarter of an hour
or more. Start them in a second terminal window and go on with the next TASK
in the first. Each fold starts a new Python process, which reads `src/` as it
is at that moment: while folds are running, save a file of `src/` only when
its check passes.

## Before the lab

Find your situation in the table, then follow its column.

| | **A: lab 6 done** | **B: lab 6 not done** |
|---|---|---|
| your repository | your competition repository as lab 6 left it: `src/model.py` has `class PretrainedCNN`, and `configs/resnet18.yaml` exists | B1 and B2 below: lab 6's solution added to it |
| the base: ResNet-18 at 512 px, four folds | `models/resnet18/` with its four `*_val.csv` (from your laptop, or downloaded from Kaggle as lab 6 said) | B3 below: train it (10 minutes on a laptop GPU) |

**A, lab 6 done.**

1. **Commit.** `git status` must be empty, so that today's changes are one
   clean diff.
2. **Check the base.** `ls models/resnet18` lists four `*_val.csv` files.
   If your lab 6 folder has another name, use that name wherever this page
   says `models/resnet18`. If the folder is missing, train it as in B3.

**B, lab 6 not done.** You can still do today's lab. You need lab 6's
solution in your repository and the base trained with it.

* **B1. Lab 5 not done either?** Open lab 6's README, the block *Catching up
  on lab 5*, and do it: your own repository from `reference_solution/`, the
  data in `data/raw/`, `python -m src.prepare`.
* **B2. Add lab 6's solution.** Pull the course repository
  (<https://github.com/BME-SmartLab-Education/dl2026-course>) so that it has
  `lab_7_final/`. Commit your work first (`git status` empty), then, in your
  competition repository, with `<course>` the path of your course clone:

  ```bash
  git apply --ignore-whitespace <course>/lab_7_final/lab6_catchup.patch
  git status
  ```

  The patch makes exactly the edits of lab 6's README: steps 1 to 5 and
  TASKs 1 and 2, solved. `git status` lists them: `src/model.py`,
  `src/optim.py`, `src/train.py`, `scripts/sanity.py`, and the new files
  `scripts/check_lab6.py`, `scripts/oof.py`, `configs/resnet18.yaml`,
  `configs/resnet18_cpu.yaml`.
  * If git says `scripts/oof.py: already exists in working directory`
    (you did lab 5), add `--exclude=scripts/oof.py` to the `git apply`
    command and run it again. The same for any other file it names.
  * If git says `patch does not apply`, your files differ from the
    reference where lab 6 changes them. Do lab 6's README steps by hand
    instead.

  Then `python scripts/check_lab6.py` must print PASS on every line. Commit
  ("lab 6, solution applied"): in `EXPERIMENTS.md` this is the step
  "pretrained ResNet-18, 512 px (lab 6 solution)", with the numbers of B3.
* **B3. Train the base**, four folds, in a second terminal; it runs while you
  do TASKs 1 and 2:

  ```bash
  docker compose run --rm dev bash -c 'for k in 0 1 2 3; do \
      python -m src.train --fold $k --config configs/resnet18.yaml --out models/resnet18; done'
  ```

  About 10 minutes on a laptop GPU. **No GPU of your own:** train it on
  Kaggle with lab 7's cell 4 ([the last section](#kaggle-two-t4s)), after
  TASK 1 and step 1, and download the four `*_val.csv` into
  `models/resnet18/`.

**Everyone:**

* **A GPU for TASK 2c.** Your own (the GPU switched on in `.env`), or the
  Kaggle notebook of lab 6, set up and tested. On a CPU everything up to the
  training runs, but four folds take hours.
* Nothing needs to be installed and the Docker image is not rebuilt.

## TASK 1: AMP, automatic mixed precision, on the T4 (lecture 3, part 3)

**AMP** is short for **automatic mixed precision** (`torch.amp` in PyTorch):
*mixed* because the forward pass runs in 16 bits while the weights and the
optimiser stay in float32, *automatic* because `torch.autocast` picks, layer
by layer, which operations are safe in 16 bits. It buys half the activation
memory, and the GPU's Tensor Cores do the arithmetic. **It does not need a new
GPU.** Tensor Cores for float16 came with Volta (2017) and Turing, and Turing
is the **T4** that Kaggle and Colab give you for free: about 65 TFLOPS in
float16 against 8 in float32. What Ampere (2020) added is a second 16-bit
format, bfloat16. The lecture gives both, and when to use which:

* **The T4** (Turing, compute capability 7.5) knows float16, not bfloat16.
  float16's range is small: gradients below about 6·10⁻⁸ become 0. The cure:
  multiply the loss by a large scale before the backward pass and divide the
  gradients by it afterwards, a `GradScaler`, and *"if you also clip
  gradients, call `scaler.unscale_(optimizer)` first, so that you clip the
  real gradients"*. The reference does not do this: in lab 6 the T4 trained
  in float32 (`amp: false`) and its Tensor Cores sat idle. **This TASK is what
  switches them on.**
* **From Ampere on** (RTX 30x0 and 40x0, A100): *"use bfloat16 and drop the
  GradScaler entirely."* bfloat16 has float32's exponent, so nothing
  underflows. The reference already did this, and only this.
* Kaggle's other accelerator, the **P100** (Pascal, 6.0), has no Tensor
  Cores: there 16 bits buy nothing, so choose *GPU T4 x2*.

**What you do:** create the new file `src/amp.py` from the skeleton below, then
write the seven lines marked `# TODO`. The docstrings, the given function
`autocast` and the check at the bottom stay as they are. Nothing else uses
`src/amp.py` until step 1, so until then every training runs as in lab 6.

| TODO | function | which line | what it does |
|---|---|---|---|
| 1 | `amp_dtype` | the line after `major, minor = ...` | bfloat16 from compute capability 8 on |
| 2 | `amp_dtype` | its last line | float16 on compute capability 7, `None` (full precision) below |
| 3 | `grad_scaler` | the value of `enabled=` in its `return` | on exactly when `amp_dtype` chooses float16 |
| 4 | `backward_and_step` | the line after `opt.zero_grad(...)` | the backward pass, of the scaled loss |
| 5 | `backward_and_step` | the line before `clip_grad_norm_` | the gradients back to their true size |
| 6 | `backward_and_step` | the line after `clip_grad_norm_` | the optimiser's step, through the scaler |
| 7 | `backward_and_step` | its last line | the scale's update |

TODO 4 to 7 are the lecture's own code (lecture 3, part 3, the `GradScaler`
listing); TODO 1 to 3 follow from the bullets above. A scaler that is off
passes everything through, so the same four lines of `backward_and_step` are
right for bfloat16 and float32 too.

<details><summary><code>src/amp.py</code>, the skeleton: click to open, then copy all of it</summary>

```python
"""AMP, automatic mixed precision (lecture 3, part 3): lab 7, TASK 1.

The forward pass runs in a 16-bit format, the weights and the optimiser stay
in float32 ("mixed"); torch.autocast picks which operations are safe in 16
bits ("automatic"). Which 16-bit format depends on the GPU:

* float16 on Volta and Turing (compute capability 7, such as the T4 of Kaggle
  and Colab), whose Tensor Cores know float16 but not bfloat16. Its range is
  small: gradients below about 6e-8 become zero. So the loss is multiplied by
  a large scale before the backward pass, and the gradients divided by it
  again before anything looks at them (a GradScaler, Micikevicius et al. 2018).
* bfloat16 from Ampere on (compute capability 8 and later): it has float32's
  range, so nothing underflows and no scaler is needed. This is what the
  reference did already.
* Nothing on older GPUs (Kaggle's P100), and never on a CPU: full precision.

    python -m src.amp --check      # TASK 1's check: seconds; on a GPU it also trains 30 float16 steps

src/train.py and src/config.py use this file once the README's step 1 is done.
"""
from __future__ import annotations

import sys

import torch


def amp_dtype(dev: torch.device, amp=True):
    """The 16-bit format of mixed precision on `dev`, or None for full precision.

    `amp` is the config's train.amp: true (choose by the GPU), false, or
    "fp16" / "bf16" to force one.
    """
    if not amp or dev.type != "cuda":
        return None
    if amp in ("fp16", "bf16"):
        return torch.float16 if amp == "fp16" else torch.bfloat16
    major, minor = torch.cuda.get_device_capability(dev)       # (7, 5) on a T4, (8, 9) on an RTX 40x0
    ...                  # TODO 1: bfloat16 from compute capability 8 on
    ...                  # TODO 2: float16 on compute capability 7, None (full precision) below it


def autocast(dev: torch.device, amp=True):
    """The forward pass in the format amp_dtype chooses; an autocast that does nothing where it chooses None."""
    dtype = amp_dtype(dev, amp)
    return torch.autocast(dev.type, dtype=dtype or torch.float32, enabled=dtype is not None)


def grad_scaler(dev: torch.device, amp=True) -> torch.amp.GradScaler:
    """A GradScaler that is on only where it is needed. A scaler that is off passes everything through."""
    return torch.amp.GradScaler(dev.type, enabled=...)   # TODO 3: True exactly when amp_dtype chooses float16


def backward_and_step(loss: torch.Tensor, model: torch.nn.Module, opt: torch.optim.Optimizer,
                      scaler: torch.amp.GradScaler, clip: float = 1.0) -> None:
    """One update from a loss: the backward pass, the gradient norm clipped at `clip`, the optimiser's step.

    Correct with a scaler that is on (float16) and one that is off (bfloat16,
    float32): an off scaler multiplies by 1 and steps every time.
    """
    opt.zero_grad(set_to_none=True)
    ...                  # TODO 4: the backward pass, of the scaled loss
    ...                  # TODO 5: the gradients back to their true size, before the clipping looks at them
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    ...                  # TODO 6: the optimiser's step, through the scaler (it skips a step whose gradients overflowed)
    ...                  # TODO 7: the scale's update for the next step


# ---------------------------------------------------------------- the check

class _Recorder:
    """A stand-in GradScaler with a fixed scale of 1024 that records what is called, in which order."""

    def __init__(self, model: torch.nn.Module):
        self.calls, self.model, self.norm_at_unscale = [], model, None

    def scale(self, loss):
        self.calls.append("scale")
        return loss * 1024.0

    def unscale_(self, opt):
        self.calls.append("unscale_")
        for p in self.model.parameters():
            p.grad /= 1024.0
        self.norm_at_unscale = float(torch.cat([p.grad.flatten() for p in self.model.parameters()]).norm())

    def step(self, opt):
        self.calls.append("step")
        opt.step()

    def update(self):
        self.calls.append("update")


def check() -> bool:
    ok = True

    def report(passed: bool, what: str) -> None:
        nonlocal ok
        ok &= bool(passed)
        print(("PASS  " if passed else "FAIL  ") + what)

    name = {torch.bfloat16: "bfloat16", torch.float16: "float16", None: "full precision"}
    cuda, cpu = torch.device("cuda"), torch.device("cpu")
    real = torch.cuda.get_device_capability
    try:
        for cap, want in [((9, 0), torch.bfloat16), ((8, 6), torch.bfloat16), ((8, 0), torch.bfloat16),
                          ((7, 5), torch.float16), ((7, 0), torch.float16), ((6, 1), None)]:
            torch.cuda.get_device_capability = lambda d=None, c=cap: c      # a pretend GPU
            got = amp_dtype(cuda, True)
            report(got == want, f"amp_dtype, compute capability {cap[0]}.{cap[1]}: {name.get(got, got)} "
                                f"(expected {name[want]})")
    except Exception as e:                                                  # an unsolved TODO lands here
        report(False, f"amp_dtype: {type(e).__name__}: {e}")
    finally:
        torch.cuda.get_device_capability = real
    report(amp_dtype(cuda, False) is None and amp_dtype(cpu, True) is None,
           "amp_dtype: full precision when train.amp is false, and on a CPU")

    try:
        report(not grad_scaler(cpu, True).is_enabled(), "grad_scaler: off on a CPU")
        if torch.cuda.is_available():
            fp16 = amp_dtype(cuda, True) == torch.float16
            report(grad_scaler(cuda, True).is_enabled() == fp16 and grad_scaler(cuda, "fp16").is_enabled()
                   and not grad_scaler(cuda, "bf16").is_enabled(),
                   "grad_scaler: on for float16 only (this GPU, and forced fp16 / bf16)")
    except Exception as e:
        report(False, f"grad_scaler: {type(e).__name__}: {e}")

    try:
        torch.manual_seed(0)
        model = torch.nn.Linear(4, 1)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        before = [p.detach().clone() for p in model.parameters()]
        x, y = torch.randn(8, 4), torch.full((8, 1), 50.0)          # far off: a gradient norm far above 1
        rec = _Recorder(model)
        backward_and_step(torch.nn.functional.mse_loss(model(x), y), model, opt, rec, clip=1.0)
        report(rec.calls == ["scale", "unscale_", "step", "update"],
               f"backward_and_step calls scale, unscale_, step, update in this order: {rec.calls}")
        moved = float(torch.cat([(p.detach() - b).flatten() for p, b in zip(model.parameters(), before)]).norm())
        report(rec.norm_at_unscale is not None and rec.norm_at_unscale > 10 and abs(moved - 0.1) < 1e-4,
               f"the clipping sees the true gradients: the step is lr x 1 = 0.1 long ({moved:.4g}); "
               "much shorter means it clipped before unscale_")
        off = torch.amp.GradScaler("cpu", enabled=False)
        loss = torch.nn.functional.mse_loss(model(x), y)
        backward_and_step(loss, model, opt, off)
        report(all(p.grad is not None for p in model.parameters()), "backward_and_step with a scaler that is off")
    except Exception as e:
        report(False, f"backward_and_step: {type(e).__name__}: {e}")

    if torch.cuda.is_available() and ok:
        torch.manual_seed(0)
        net = torch.nn.Sequential(torch.nn.Conv2d(1, 8, 3, stride=2), torch.nn.ReLU(),
                                  torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(8, 1)).to(cuda)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
        scaler = grad_scaler(cuda, "fp16")
        x = torch.rand(16, 1, 64, 64, device=cuda)
        y = x.mean((1, 2, 3)).unsqueeze(1) * 3
        losses = []
        for _ in range(30):
            with autocast(cuda, "fp16"):
                out = net(x)
            loss = torch.nn.functional.mse_loss(out.float(), y)
            backward_and_step(loss, net, opt, scaler)
            losses.append(loss.item())
        report(all(map(torch.isfinite, map(torch.tensor, losses))) and losses[-1] < 0.5 * losses[0],
               f"30 float16 steps on this GPU with a real GradScaler: loss {losses[0]:.3f} -> {losses[-1]:.3f}, "
               f"scale {scaler.get_scale():.0f}")
    return ok


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        sys.exit(0 if check() else 1)
    print(__doc__)
```
</details>

**The check** (seconds; on a GPU it also trains 30 float16 steps). Every line
must say PASS:

```bash
python -m src.amp --check
```

### Hints and the solution of TASK 1

Try each TODO first. Stuck for 5 minutes? Open its hint. **Open the solution
at 0:20 at the latest**, even if only one line is missing: at 0:25 TASK 2
starts, and it uses these functions.

<details><summary>Hint for TODO 1 and 2: which GPU is which?</summary>

The compute capability is `(major, minor)`: 7.0 Volta (V100), 7.5 Turing
(T4, RTX 20x0), 8.0 and 8.6 Ampere (A100, RTX 30x0), 8.9 Ada (RTX 40x0, most
laptops with a recent GPU), 9.0 Hopper. Two lines:
`if major >= 8: return torch.bfloat16`, then `float16` if `major >= 7`,
otherwise `None`. Below 7 there are no Tensor Cores, so 16 bits would buy
nothing but rounding errors.
</details>

<details><summary>Hint for TODO 3: when is a scaler needed?</summary>

Only for float16: bfloat16 has 8 exponent bits like float32, float16 only 5.
`enabled=amp_dtype(dev, amp) == torch.float16`. A disabled scaler's `scale`
returns the loss unchanged and its `step` calls `opt.step()`.
</details>

<details><summary>Hint for TODO 4 and 5: the backward pass, then unscale</summary>

`scaler.scale(loss).backward()`: the scaled loss's gradients are the true ones
times the scale (65536 at first). Then `scaler.unscale_(opt)` divides every
gradient by the scale, in place. The clipping on the next line compares the
gradient norm with 1; on the scaled gradients it would cut every step to a
tiny fraction. The check measures exactly that.
</details>

<details><summary>Hint for TODO 6 and 7: step and update</summary>

`scaler.step(opt)` calls `opt.step()`, unless a gradient is inf or NaN (the
scale was too large): then it skips this one step. `scaler.update()` then
halves the scale after a skipped step and doubles it after 2000 good ones, so
the scale finds the largest value that does not overflow.
</details>

<details><summary><b>The solution of TASK 1</b> (open it at 0:20 at the latest): TODO by TODO, then the whole file</summary>

**TODO 1**, in `amp_dtype`:

```python
if major >= 8:
    return torch.bfloat16
```

**TODO 2**, in `amp_dtype`:

```python
return torch.float16 if major >= 7 else None
```

**TODO 3**, in `grad_scaler`:

```python
return torch.amp.GradScaler(dev.type, enabled=amp_dtype(dev, amp) == torch.float16)
```

**TODO 4**, in `backward_and_step`:

```python
scaler.scale(loss).backward()
```

**TODO 5**, in `backward_and_step`:

```python
scaler.unscale_(opt)
```

**TODO 6**, in `backward_and_step`:

```python
scaler.step(opt)
```

**TODO 7**, in `backward_and_step`:

```python
scaler.update()
```

**The whole file, solved.** Replace all of `src/amp.py` with this and save it. The lines marked `# ← TODO n` are the ones above; every other line is the skeleton, unchanged.

```python
"""AMP, automatic mixed precision (lecture 3, part 3): lab 7, TASK 1.

The forward pass runs in a 16-bit format, the weights and the optimiser stay
in float32 ("mixed"); torch.autocast picks which operations are safe in 16
bits ("automatic"). Which 16-bit format depends on the GPU:

* float16 on Volta and Turing (compute capability 7, such as the T4 of Kaggle
  and Colab), whose Tensor Cores know float16 but not bfloat16. Its range is
  small: gradients below about 6e-8 become zero. So the loss is multiplied by
  a large scale before the backward pass, and the gradients divided by it
  again before anything looks at them (a GradScaler, Micikevicius et al. 2018).
* bfloat16 from Ampere on (compute capability 8 and later): it has float32's
  range, so nothing underflows and no scaler is needed. This is what the
  reference did already.
* Nothing on older GPUs (Kaggle's P100), and never on a CPU: full precision.

    python -m src.amp --check      # TASK 1's check: seconds; on a GPU it also trains 30 float16 steps

src/train.py and src/config.py use this file once the README's step 1 is done.
"""
from __future__ import annotations

import sys

import torch


def amp_dtype(dev: torch.device, amp=True):
    """The 16-bit format of mixed precision on `dev`, or None for full precision.

    `amp` is the config's train.amp: true (choose by the GPU), false, or
    "fp16" / "bf16" to force one.
    """
    if not amp or dev.type != "cuda":
        return None
    if amp in ("fp16", "bf16"):
        return torch.float16 if amp == "fp16" else torch.bfloat16
    major, minor = torch.cuda.get_device_capability(dev)       # (7, 5) on a T4, (8, 9) on an RTX 40x0
    if major >= 8:   # ← TODO 1
        return torch.bfloat16   # ← TODO 1
    return torch.float16 if major >= 7 else None   # ← TODO 2


def autocast(dev: torch.device, amp=True):
    """The forward pass in the format amp_dtype chooses; an autocast that does nothing where it chooses None."""
    dtype = amp_dtype(dev, amp)
    return torch.autocast(dev.type, dtype=dtype or torch.float32, enabled=dtype is not None)


def grad_scaler(dev: torch.device, amp=True) -> torch.amp.GradScaler:
    """A GradScaler that is on only where it is needed. A scaler that is off passes everything through."""
    return torch.amp.GradScaler(dev.type, enabled=amp_dtype(dev, amp) == torch.float16)   # ← TODO 3


def backward_and_step(loss: torch.Tensor, model: torch.nn.Module, opt: torch.optim.Optimizer,
                      scaler: torch.amp.GradScaler, clip: float = 1.0) -> None:
    """One update from a loss: the backward pass, the gradient norm clipped at `clip`, the optimiser's step.

    Correct with a scaler that is on (float16) and one that is off (bfloat16,
    float32): an off scaler multiplies by 1 and steps every time.
    """
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()   # ← TODO 4
    scaler.unscale_(opt)   # ← TODO 5
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    scaler.step(opt)   # ← TODO 6
    scaler.update()   # ← TODO 7


# ---------------------------------------------------------------- the check

class _Recorder:
    """A stand-in GradScaler with a fixed scale of 1024 that records what is called, in which order."""

    def __init__(self, model: torch.nn.Module):
        self.calls, self.model, self.norm_at_unscale = [], model, None

    def scale(self, loss):
        self.calls.append("scale")
        return loss * 1024.0

    def unscale_(self, opt):
        self.calls.append("unscale_")
        for p in self.model.parameters():
            p.grad /= 1024.0
        self.norm_at_unscale = float(torch.cat([p.grad.flatten() for p in self.model.parameters()]).norm())

    def step(self, opt):
        self.calls.append("step")
        opt.step()

    def update(self):
        self.calls.append("update")


def check() -> bool:
    ok = True

    def report(passed: bool, what: str) -> None:
        nonlocal ok
        ok &= bool(passed)
        print(("PASS  " if passed else "FAIL  ") + what)

    name = {torch.bfloat16: "bfloat16", torch.float16: "float16", None: "full precision"}
    cuda, cpu = torch.device("cuda"), torch.device("cpu")
    real = torch.cuda.get_device_capability
    try:
        for cap, want in [((9, 0), torch.bfloat16), ((8, 6), torch.bfloat16), ((8, 0), torch.bfloat16),
                          ((7, 5), torch.float16), ((7, 0), torch.float16), ((6, 1), None)]:
            torch.cuda.get_device_capability = lambda d=None, c=cap: c      # a pretend GPU
            got = amp_dtype(cuda, True)
            report(got == want, f"amp_dtype, compute capability {cap[0]}.{cap[1]}: {name.get(got, got)} "
                                f"(expected {name[want]})")
    except Exception as e:                                                  # an unsolved TODO lands here
        report(False, f"amp_dtype: {type(e).__name__}: {e}")
    finally:
        torch.cuda.get_device_capability = real
    report(amp_dtype(cuda, False) is None and amp_dtype(cpu, True) is None,
           "amp_dtype: full precision when train.amp is false, and on a CPU")

    try:
        report(not grad_scaler(cpu, True).is_enabled(), "grad_scaler: off on a CPU")
        if torch.cuda.is_available():
            fp16 = amp_dtype(cuda, True) == torch.float16
            report(grad_scaler(cuda, True).is_enabled() == fp16 and grad_scaler(cuda, "fp16").is_enabled()
                   and not grad_scaler(cuda, "bf16").is_enabled(),
                   "grad_scaler: on for float16 only (this GPU, and forced fp16 / bf16)")
    except Exception as e:
        report(False, f"grad_scaler: {type(e).__name__}: {e}")

    try:
        torch.manual_seed(0)
        model = torch.nn.Linear(4, 1)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        before = [p.detach().clone() for p in model.parameters()]
        x, y = torch.randn(8, 4), torch.full((8, 1), 50.0)          # far off: a gradient norm far above 1
        rec = _Recorder(model)
        backward_and_step(torch.nn.functional.mse_loss(model(x), y), model, opt, rec, clip=1.0)
        report(rec.calls == ["scale", "unscale_", "step", "update"],
               f"backward_and_step calls scale, unscale_, step, update in this order: {rec.calls}")
        moved = float(torch.cat([(p.detach() - b).flatten() for p, b in zip(model.parameters(), before)]).norm())
        report(rec.norm_at_unscale is not None and rec.norm_at_unscale > 10 and abs(moved - 0.1) < 1e-4,
               f"the clipping sees the true gradients: the step is lr x 1 = 0.1 long ({moved:.4g}); "
               "much shorter means it clipped before unscale_")
        off = torch.amp.GradScaler("cpu", enabled=False)
        loss = torch.nn.functional.mse_loss(model(x), y)
        backward_and_step(loss, model, opt, off)
        report(all(p.grad is not None for p in model.parameters()), "backward_and_step with a scaler that is off")
    except Exception as e:
        report(False, f"backward_and_step: {type(e).__name__}: {e}")

    if torch.cuda.is_available() and ok:
        torch.manual_seed(0)
        net = torch.nn.Sequential(torch.nn.Conv2d(1, 8, 3, stride=2), torch.nn.ReLU(),
                                  torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(8, 1)).to(cuda)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
        scaler = grad_scaler(cuda, "fp16")
        x = torch.rand(16, 1, 64, 64, device=cuda)
        y = x.mean((1, 2, 3)).unsqueeze(1) * 3
        losses = []
        for _ in range(30):
            with autocast(cuda, "fp16"):
                out = net(x)
            loss = torch.nn.functional.mse_loss(out.float(), y)
            backward_and_step(loss, net, opt, scaler)
            losses.append(loss.item())
        report(all(map(torch.isfinite, map(torch.tensor, losses))) and losses[-1] < 0.5 * losses[0],
               f"30 float16 steps on this GPU with a real GradScaler: loss {losses[0]:.3f} -> {losses[-1]:.3f}, "
               f"scale {scaler.get_scale():.0f}")
    return ok


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        sys.exit(0 if check() else 1)
    print(__doc__)
```
</details>

## Step 1 (given): `src/train.py` and `src/config.py` use your `src/amp.py`

Do this **after** the check of TASK 1 passes. Four changes; each shows the
lines as lab 6 left them and what they become. Nothing to write yourself.

**1. `src/train.py`, the imports.** The line

```python
from src.config import autocast, device, load_config, seed_everything
```

becomes the two lines

```python
from src.amp import autocast, backward_and_step, grad_scaler
from src.config import device, load_config, seed_everything
```

**2. `src/train.py`, in `main`, the scaler.** After the line that starts with
`sched = torch.optim.lr_scheduler.LambdaLR(`, add

```python
    scaler = grad_scaler(dev, t["amp"])                 # lab 7, TASK 1: src/amp.py
```

**3. `src/train.py`, in the training loop.** The four lines (and the two
comment lines between them)

```python
            opt.zero_grad(set_to_none=True)
            loss.backward()
            # Clipping the gradient norm at 1 stops a single bad batch from
            # making a huge step; in a normal step it does nothing.
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
```

become

```python
            # the backward pass, the gradient norm clipped at 1 and the step; with float16
            # through the GradScaler (lab 7, TASK 1: src/amp.py)
            backward_and_step(loss, model, opt, scaler, clip=1.0)
```

**4. `src/config.py`, `autocast`.** The evaluation uses it too. The function

```python
def autocast(dev: torch.device, enabled: bool = True):
    """bfloat16 on a GPU that has it (Ampere and later); full precision everywhere else."""
    on = enabled and dev.type == "cuda" and torch.cuda.is_bf16_supported()
    return torch.autocast(dev.type, dtype=torch.bfloat16, enabled=on)
```

becomes

```python
def autocast(dev: torch.device, enabled=True):
    """Mixed precision as src/amp.py chooses it (lab 7): bfloat16 from Ampere on, float16 on a T4."""
    from src.amp import autocast as amp_autocast      # here, not at the top: src/amp.py imports nothing of ours
    return amp_autocast(dev, enabled)
```

**Check it:** `python scripts/sanity.py --config configs/resnet18.yaml`
passes as in lab 6 (on a CPU add `--steps 30`). From now on every training
uses your `src/amp.py`; on a T4, `amp: true` in the config now means float16
with the scaler, so lab 6's `amp: false` copy is no longer needed.

**Why the scaler, on your own network** (given, about 10 seconds). Create
`scripts/amp_gradients.py` with the content below and run
`python scripts/amp_gradients.py`. One batch of 16 of your training
photographs goes through ResNet-18 at the first step of fine-tuning, in
float32, and the script keeps the gradients that flow back through every
convolution: in 16 bits, these numbers would have to fit into float16.

<details><summary><code>scripts/amp_gradients.py</code>: click to open, then copy all of it</summary>

```python
"""Why the GradScaler, on your own network (lecture 3, part 3): lab 7, after TASK 1. Given.

    python scripts/amp_gradients.py        # about 10 seconds; the picture: models/amp_gradients.png

One batch of 16 training photographs goes through ResNet-18 at the first step
of fine-tuning, all in float32. The script keeps the gradient that flows back
into every convolution's output: in 16 bits, these numbers would have to fit
into float16, whose smallest number is about 6e-8. It counts how many would
become 0, as they are and multiplied by 65536, the GradScaler's starting scale.
"""
import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import torch  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from src.config import load_config
from src.data import Photos, cache_path, train_table
from src.loss import loss_fn
from src.model import PretrainedCNN

cfg = load_config("configs/resnet18.yaml")
rows = train_table(cfg).sample(16, random_state=0)
photos = Photos([cache_path(cfg, "train", i) for i in rows["image_id"]], rows["usability"], size=512)
x, y = torch.stack([photos[i][0] for i in range(16)]), torch.stack([photos[i][1] for i in range(16)])
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net = PretrainedCNN("resnet18", pretrained=True).to(dev).train()

grads = []
def keep(module, inputs, output):                                 # every 97th value: plenty for a histogram
    output.register_hook(lambda g: grads.append(g.detach().abs().flatten()[::97].float().cpu()))
hooks = [m.register_forward_hook(keep) for m in net.modules() if isinstance(m, torch.nn.Conv2d)]
loss_fn(net(x.to(dev)), y.to(dev)).backward()
for h in hooks:
    h.remove()
g = torch.cat(grads).numpy()
g = g[g > 0]

SMALLEST, SCALE = 2.0 ** -24, 2.0 ** 16                           # float16's smallest number; the GradScaler's start
zero, zero_scaled = (g < SMALLEST / 2).mean(), (g * SCALE < SMALLEST / 2).mean()
print(f"in float16, {zero:.0%} of these gradients would be 0; multiplied by {SCALE:.0f} first, {zero_scaled:.2%}")

fig, ax = plt.subplots(figsize=(7.2, 3.0))
edges = np.arange(-14, 6.01, 0.25)
share = np.full(len(g), 100 / len(g))
ax.hist(np.log10(g), bins=edges, weights=share, color="#2a78d6", alpha=0.85,
        label=f"the gradients: {zero:.0%} would be 0 in float16")
ax.hist(np.log10(g * SCALE), bins=edges, weights=share, color="#eb6834", alpha=0.7,
        label=f"× {SCALE:.0f}, the GradScaler: {zero_scaled:.2%} would be 0")
ax.axvspan(-14, np.log10(SMALLEST), color="#a8a79f", alpha=0.25, lw=0)
ax.axvline(np.log10(SMALLEST), color="#52514e", lw=1)
ax.axvline(np.log10(65504), color="#52514e", lw=1, ls=":")
top = ax.get_ylim()[1]
ax.text(-13.8, top * 0.95, "float16 rounds\nthese to 0", ha="left", va="top", fontsize=9, color="#52514e")
ax.text(np.log10(65504) - 0.2, top * 0.95, "float16's\nlargest", ha="right", va="top", fontsize=9, color="#52514e")
ax.set_xlim(-14, 6)
ax.set_xlabel("log₁₀ |gradient|")
ax.set_ylabel("% of the values")
ax.set_title("Gradients flowing back through ResNet-18, one batch, first step", loc="left", fontweight="bold")
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.22), ncol=2, fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("models/amp_gradients.png", dpi=120)
print("the picture: models/amp_gradients.png")
```
</details>

Open `models/amp_gradients.png`. **Read it this way:** blue are the gradients
as they are; everything in the grey band, below about 6·10⁻⁸, float16 rounds
to 0, and that part of the training signal is lost. Orange are the same
gradients multiplied by 65536, the GradScaler's starting scale: the whole
distribution moves right, into float16's range, and far below its largest
number (the dotted line). `unscale_` divides the scale out again before the
clipping and the step: TODO 5.

## Step 2 (given, if missing): `split_backbone` knows EfficientNet and ConvNeXt

TASK 2 compares three backbones. Lab 6's `split_backbone` in `src/model.py`
cuts ResNets; its extra E3 added two lines for the EfficientNet and ConvNeXt
families. If your `split_backbone` has no line with `"convnext"`, add these
two lines directly before its last line,
`raise ValueError(f"unknown backbone {arch!r}")`:

```python
    if arch.startswith(("efficientnet", "convnext")):     # lab 6, extra E3
        return net.features[:6], net.features[6:], net.classifier[-1].in_features
```

In both families `features` is a list of stages, and the last stride-32
stages are the tail. (With B2's patch they are there already.)

## TASK 2: a better backbone: what it buys, what it costs (lecture 6, parts 3 to 5; lecture 3)

**Lecture 6, part 5:** Kornblith et al. (2019): *better ImageNet models
usually transfer better.* Part 4 gives the architectures to choose from. But
**part 3** warns that multiply-adds are not time: a depthwise convolution does
few of them per number it reads. And **lecture 3** prices the memory: the
layer outputs stored for the backward pass grow with the batch, the pixels and
the bytes per number (2 in 16 bits, 4 in float32). So before you spend four
folds on a backbone, look up what it buys and measure what it costs.

**What you do:** create `scripts/backbones.py` from the skeleton below and
write its five TODO lines in two parts (2a, then 2b); then, in 2c, write the
config of your choice and start its four folds.

| TODO | part | function | which line | what it does |
|---|---|---|---|---|
| 1, 2, 3 | 2a | `backbone_facts` | the three values of the returned dictionary | parameters, GFLOPS, ImageNet accuracy from torchvision's description |
| 4 | 2b | `step_cost` | `x = ...` and `y = ...` | a random batch on the GPU |
| 5 | 2b | `step_cost` | the `...` inside the `for` loop | one training step, as `src/train.py` does it, with your TASK 1 functions |
| 6 | 2c | | `configs/<backbone>_512.yaml` | your choice: a copy of `resnet18.yaml` with two lines changed |

The timing, the memory reading, the tables and the picture are given.

<details><summary><code>scripts/backbones.py</code>, the skeleton: click to open, then copy all of it</summary>

```python
"""What a backbone buys and what it costs (lecture 6, parts 3 to 5; lecture 3): lab 7, TASK 2.

    python scripts/backbones.py --check    # TASK 2's check: seconds (TODO 4, 5 on a GPU only)
    python scripts/backbones.py facts      # TASK 2a: what it buys
    python scripts/backbones.py cost       # TASK 2b: what it buys, costs, and where the memory is (a GPU;
                                           #   about a minute); the picture: models/backbones.png

1. What it buys: parameters, multiply-adds and ImageNet accuracy, from the
   description torchvision keeps with the ImageNet weights (nothing downloaded).
2. What it costs: seconds per training step and peak GPU memory, measured on
   your GPU at 512 px, batch 16, in 16 bits (your src/amp.py) and in float32.
3. Where the memory is: per parameter, the weights, gradients and Adam's two
   moments; per photograph, every layer's output, kept for the backward pass.
   Lecture 3's estimate, batch x values x bytes, next to the measured peak.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import torch
from torchvision import models

from src.amp import autocast, backward_and_step, grad_scaler
from src.loss import loss_fn
from src.model import PretrainedCNN

CANDIDATES = ["resnet18", "efficientnet_b0", "convnext_tiny"]
STEPS_4_FOLDS = 4 * 12 * 86            # four folds of 12 epochs, about 1380 training photographs / batch 16


def backbone_facts(name: str) -> dict:
    """Parameters (millions), GFLOPS for one 224 px image, ImageNet top-1 (%): torchvision's description."""
    w = models.get_model_weights(name).DEFAULT        # the ImageNet weights' description, nothing downloaded
    return {"parameters (M)": ...,                    # TODO 1: w.meta["num_params"], in millions
            "GFLOPS at 224 px": ...,                  # TODO 2: the multiply-adds of one 224 px image
            "ImageNet top-1 (%)": ...}                # TODO 3: the accuracy on ImageNet-1K


def step_cost(name: str, size: int = 512, amp=True, batch: int = 16, steps: int = 10) -> dict:
    """Seconds per training step and peak GPU memory (GB) of one backbone, on random data."""
    dev = torch.device("cuda")
    model = PretrainedCNN(name, pretrained=False).to(dev)       # random weights: the same cost, no download
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = grad_scaler(dev, amp)
    x = ...                                                      # TODO 4: a random batch of grey photographs ...
    y = ...                                                      # TODO 4: ... and of labels, on the GPU
    torch.cuda.reset_peak_memory_stats(dev)
    try:
        for i in range(3 + steps):
            if i == 3:                                           # the first 3 steps warm up, untimed
                torch.cuda.synchronize(dev)                      # wait until the GPU has finished: CUDA is asynchronous
                t0 = time.perf_counter()
            ...                                                  # TODO 5: one training step, as src/train.py does it
        torch.cuda.synchronize(dev)
        return {"s per step": (time.perf_counter() - t0) / steps,
                "peak GB": torch.cuda.max_memory_allocated(dev) / 1e9}
    except torch.OutOfMemoryError:
        return {"s per step": float("nan"), "peak GB": float("inf")}   # does not fit on this GPU
    finally:
        del model, opt
        torch.cuda.empty_cache()


def kept_values(name: str, size: int = 512) -> tuple[int, int]:
    """(values every layer outputs for one photograph, parameters): what training keeps, per photograph and per
    parameter. A forward hook on every layer counts its output."""
    net, total = getattr(models, name)().train(), 0

    def count(module, inputs, output):
        nonlocal total
        total += output[0].numel() if isinstance(output, torch.Tensor) and output.dim() == 4 else 0

    hooks = [m.register_forward_hook(count) for m in net.modules() if not list(m.children())]
    with torch.no_grad():
        net(torch.zeros(1, 3, size, size))
    for h in hooks:
        h.remove()
    return total, sum(p.numel() for p in net.parameters())


def picture(facts: pd.DataFrame, cost: pd.DataFrame | None, memory: pd.DataFrame, path: str) -> None:
    """The three tables as bar panels, one row per backbone."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [(facts, "parameters (M)", None), (facts, "GFLOPS at 224 px", None), (facts, "ImageNet top-1 (%)", None),
              (memory, "layer outputs per photograph (M values)", None)]
    if cost is not None:
        panels += [(cost, "s per step", ("16-bit", "float32")), (cost, "peak GB", ("16-bit", "float32"))]
    rows = (len(panels) + 2) // 3
    fig, grid = plt.subplots(rows, 3, figsize=(11, 2.7 * rows), squeeze=False)
    axes = list(grid.flat)
    for ax in axes[len(panels):]:
        ax.axis("off")
    names = list(facts.index)
    y = range(len(names))[::-1]
    for ax, (table, title, pair) in zip(axes, panels):
        if pair is None:
            values = table[title].astype(float)
            ax.barh(list(y), values, color="#2a78d6", height=0.6)
            for yi, v in zip(y, values):
                ax.text(v, yi, f" {v:.3g}", va="center", fontsize=8.5)
        else:
            for k, (part, colour) in enumerate(zip(pair, ("#2a78d6", "#eb6834"))):
                values = table[f"{title}, {part}"].astype(float).replace(float("inf"), float("nan"))
                yy = [v + 0.2 - 0.4 * k for v in y]
                ax.barh(yy, values, color=colour, height=0.38, label=part)
                for yi, v in zip(yy, values):
                    if v == v:
                        ax.text(v, yi, f" {v:.3g}", va="center", fontsize=8)
            if title == "peak GB":
                ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        ax.set_yticks(list(y), names if axes.index(ax) % 3 == 0 else [""] * len(names))
        ax.set_title(title.replace(" per photograph (M values)", ", M per photo"), loc="left", fontsize=9.5,
                     fontweight="bold")
        ax.margins(x=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    print(f"\nthe picture: {path}")


def check() -> bool:
    ok = True

    def report(passed: bool, what: str) -> None:
        nonlocal ok
        ok &= bool(passed)
        print(("PASS  " if passed else "FAIL  ") + what)

    try:
        f = backbone_facts("resnet18")
        report(abs(f["parameters (M)"] - 11.69) < 0.01, f"TODO 1: ResNet-18 has 11.69 M parameters ({f['parameters (M)']})")
        report(abs(f["GFLOPS at 224 px"] - 1.81) < 0.01, f"TODO 2: ResNet-18, 1.81 GFLOPS ({f['GFLOPS at 224 px']})")
        report(abs(f["ImageNet top-1 (%)"] - 69.76) < 0.01, f"TODO 3: ResNet-18, 69.76 % ({f['ImageNet top-1 (%)']})")
    except Exception as e:                                         # an unsolved TODO lands here
        report(False, f"TODO 1, 2, 3: backbone_facts is not complete ({type(e).__name__}: {e})")
    for name in CANDIDATES[1:]:
        try:
            PretrainedCNN(name, pretrained=False)
            report(True, f"src/model.py knows {name} (README, step 2)")
        except Exception as e:
            report(False, f"src/model.py does not know {name}: README, step 2 ({type(e).__name__}: {e})")
    if torch.cuda.is_available():
        try:
            c = step_cost("resnet18", size=128, batch=4, steps=2)
            # a real step leaves gradients and Adam's two moments: 4 float32 numbers per parameter, 187 MB
            need = 4 * 4 * sum(p.numel() for p in PretrainedCNN("resnet18", pretrained=False).parameters()) / 1e9
            report(c["s per step"] > 0 and c["peak GB"] >= need,
                   f"TODO 4, 5: step_cost trains: peak {c['peak GB']:.3f} GB, at least {need:.3f} GB "
                   "(weights, gradients, Adam's two moments)")
        except Exception as e:
            report(False, f"step_cost: {type(e).__name__}: {e}")
    else:
        print("----  TODO 4, 5: step_cost needs a GPU; on this machine it is not checked (Kaggle: README, Kaggle)")
    return ok


def main() -> None:
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "--check":
        sys.exit(0 if check() else 1)
    if what not in ("facts", "cost"):
        sys.exit("usage: python scripts/backbones.py facts | cost | --check")
    pd.set_option("display.width", 140)
    facts = pd.DataFrame({n: backbone_facts(n) for n in CANDIDATES}).T
    print("1. What it buys (torchvision's description of the ImageNet weights)\n", facts.round(2), "\n")
    if what == "facts":                      # TASK 2a: stop here; stop 1 is about what "cost" measures
        return

    cost = None
    if torch.cuda.is_available():
        rows = {}
        for n in CANDIDATES:
            half, full = step_cost(n, 512, True), step_cost(n, 512, False)
            rows[n] = {"s per step, 16-bit": half["s per step"], "s per step, float32": full["s per step"],
                       "peak GB, 16-bit": half["peak GB"], "peak GB, float32": full["peak GB"],
                       "4 folds, GPU minutes, 16-bit": half["s per step"] * STEPS_4_FOLDS / 60}
        cost = pd.DataFrame(rows).T
        print(f"2. What it costs on {torch.cuda.get_device_name(0)}: 512 px, batch 16\n", cost.round(3), "\n")
    else:
        print("2. What it costs: needs a GPU (here none). Run this script on Kaggle (README, Kaggle).\n")

    memory = {}
    for n in CANDIDATES:
        values, params = kept_values(n)
        memory[n] = {"weights, gradients, Adam (MB)": 16 * params / 1e6,
                     "layer outputs per photograph (M values)": values / 1e6,
                     "lecture 3's estimate, batch 16 (GB)": 16 * values * 2 / 1e9,
                     "measured peak, 16-bit (GB)": float("nan") if cost is None else cost.loc[n, "peak GB, 16-bit"]}
    memory = pd.DataFrame(memory).T
    print("3. Where the memory is: per parameter 4 float32 numbers; per photograph every layer's output, "
          "2 bytes in 16 bits\n", memory.round(2))
    Path("models").mkdir(exist_ok=True)
    picture(facts, cost, memory, "models/backbones.png")


if __name__ == "__main__":
    main()
```
</details>

### 2a: what torchvision says about each candidate (TODO 1 to 3)

`backbone_facts` reads the description torchvision keeps with the ImageNet
weights. Nothing is downloaded. When it is written:

```bash
python scripts/backbones.py --check      # the TODO 1, 2, 3 lines PASS (TODO 4, 5 only after 2b)
python scripts/backbones.py facts
```

You should see ResNet-18 at 11.7 M parameters, 1.8 GFLOPS, 69.8 %;
EfficientNet-B0 at 5.3 M, 0.39 GFLOPS, 77.7 %; ConvNeXt-tiny at 28.6 M,
4.5 GFLOPS, 82.5 %. EfficientNet-B0 has the fewest multiply-adds and still
beats ResNet-18 on ImageNet. Does that make its training step the cheapest?
That is stop 1.

**Hints and the solution of 2a.** Open the solution at **0:28** at the
latest: at 0:30 we stop to talk about the table (stop 1).

<details><summary>Hint for TODO 1 to 3: the metadata</summary>

`w.meta` is a dictionary. Print it once (`print(w.meta)`) and find the three
entries: `num_params` (divide by 10⁶), `_ops` (GFLOPS for one 224 px image),
and `_metrics` → `ImageNet-1K` → `acc@1`.
</details>

<details><summary><b>The solution of TASK 2a</b> (open it at 0:28 at the latest): TODO by TODO</summary>

**TODO 1**, in `backbone_facts`:

```python
return {"parameters (M)": w.meta["num_params"] / 1e6,
```

**TODO 2**, in `backbone_facts`:

```python
"GFLOPS at 224 px": w.meta["_ops"],
```

**TODO 3**, in `backbone_facts`:

```python
"ImageNet top-1 (%)": w.meta["_metrics"]["ImageNet-1K"]["acc@1"]}
```
</details>

### Stop 1 (0:30): a fifth of the multiply-adds

The question is on the slide; hands up. What you need from the lectures:

* *Lecture 3, memory:* training keeps 4 numbers per parameter (weight,
  gradient, Adam's two moments) and every layer's output until the backward
  pass: batch × values per photograph × bytes. The second part is the
  gigabytes.
* *Lecture 6, ResNet's stem:* a 7 × 7 convolution with stride 2, then max
  pooling: a 512 px photograph is 128 × 128 after two layers, with 64
  channels.
* *EfficientNet-B0's blocks:* an inverted bottleneck, as in ConvNeXt (lecture
  6, part 4): a block first widens its channels 6× (16 → 96 at 256 × 256,
  24 → 144 at 128 × 128), then a depthwise convolution.
* *Lecture 2, hardware:* a job is limited by arithmetic (compute-bound) or by
  moving numbers to and from memory (bandwidth-bound). Fewer multiply-adds
  help only in the first case.

### 2b: what one training step costs on your GPU (TODO 4 and 5)

`step_cost` builds a backbone with random weights (the same cost as the
pretrained one, nothing to download), times training steps on a random batch
and reads the GPU's peak memory. The clock and the memory reading are given;
you write the batch and the step. When it is written (a GPU; about a minute;
if a training runs on the same GPU, every time is longer, but the ratios
hold):

```bash
python scripts/backbones.py --check      # every line PASS
python scripts/backbones.py cost
```

It prints three tables and draws them into `models/backbones.png`: what each
backbone buys; what one step costs at 512 px, batch 16, in 16 bits (your
TASK 1) and in float32, and how many GPU minutes four folds take; and where
the memory is: the weights with their gradients and Adam's moments, and the
layer outputs per photograph, with lecture 3's estimate next to your measured
peak. On a laptop GPU (RTX 3500 Ada, where 16 bits means bfloat16) the cost
table looked like this; a T4 is slower, and its float32 column more so:

| | s per step, 16-bit | s per step, float32 | peak GB, 16-bit | peak GB, float32 |
|---|---|---|---|---|
| resnet18 | 0.063 | 0.105 | 1.3 | 2.1 |
| efficientnet_b0 | 0.138 | 0.203 | 3.9 | 7.5 |
| convnext_tiny | 0.210 | 0.674 | 5.7 | 9.6 |

What to read in yours: how much faster ConvNeXt-tiny is in 16 bits than in
float32, and how much less memory it needs: on a T4 that is what TASK 1
bought you. Whether EfficientNet-B0, with a fifth of ResNet-18's multiply-adds,
is faster per step, and which part of the memory grows: the weights or the
layer outputs (stop 1). And for E1: at 768 px every layer output has 2.25
times the pixels, so multiply the peak memory by about 2.25 and compare it
with your GPU's memory (a T4 has 16 GB).

**Hints and the solution of 2b.** Open the solution at **0:36** at the
latest: the measurement takes about a minute, and at 0:38 you read it.

<details><summary>Hint for TODO 4: a random batch</summary>

`x = torch.rand(batch, 1, size, size, device=dev)` and
`y = torch.rand(batch, device=dev)`. The values do not matter for the cost;
the shapes are those of the batches `Photos` gives: one grey channel
(`PretrainedCNN` repeats it to three), one label per photograph.
</details>

<details><summary>Hint for TODO 5: one training step</summary>

Three lines, as in `src/train.py`'s loop, with your two TASK 1 functions:

```python
with autocast(dev, amp):
    out = model(x)
backward_and_step(loss_fn(out, y), model, opt, scaler)
```
</details>

<details><summary>Why the given lines are there: synchronize, warm-up, peak memory</summary>

CUDA is asynchronous: `model(x)` only queues the work on the GPU and returns
at once. `torch.cuda.synchronize(dev)` waits until the GPU has finished, so
the clock measures the GPU's work, not how fast Python queues it. The first 3
steps are not timed: cuDNN picks its algorithms then. `max_memory_allocated`
is the most memory the tensors held at any moment: the end of the forward
pass, when every layer output is stored for the backward one.
</details>

<details><summary><b>The solution of TASK 2b</b> (open it at 0:36 at the latest): TODO by TODO, then the whole file</summary>

**TODO 4**, in `step_cost`:

```python
x = torch.rand(batch, 1, size, size, device=dev)
y = torch.rand(batch, device=dev)
```

**TODO 5**, in `step_cost`:

```python
with autocast(dev, amp):
    out = model(x)
backward_and_step(loss_fn(out, y), model, opt, scaler)
```

**The whole file, solved.** Replace all of `scripts/backbones.py` with this and save it. The lines marked `# ← TODO n` are the ones above; every other line is the skeleton, unchanged.

```python
"""What a backbone buys and what it costs (lecture 6, parts 3 to 5; lecture 3): lab 7, TASK 2.

    python scripts/backbones.py --check    # TASK 2's check: seconds (TODO 4, 5 on a GPU only)
    python scripts/backbones.py facts      # TASK 2a: what it buys
    python scripts/backbones.py cost       # TASK 2b: what it buys, costs, and where the memory is (a GPU;
                                           #   about a minute); the picture: models/backbones.png

1. What it buys: parameters, multiply-adds and ImageNet accuracy, from the
   description torchvision keeps with the ImageNet weights (nothing downloaded).
2. What it costs: seconds per training step and peak GPU memory, measured on
   your GPU at 512 px, batch 16, in 16 bits (your src/amp.py) and in float32.
3. Where the memory is: per parameter, the weights, gradients and Adam's two
   moments; per photograph, every layer's output, kept for the backward pass.
   Lecture 3's estimate, batch x values x bytes, next to the measured peak.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import torch
from torchvision import models

from src.amp import autocast, backward_and_step, grad_scaler
from src.loss import loss_fn
from src.model import PretrainedCNN

CANDIDATES = ["resnet18", "efficientnet_b0", "convnext_tiny"]
STEPS_4_FOLDS = 4 * 12 * 86            # four folds of 12 epochs, about 1380 training photographs / batch 16


def backbone_facts(name: str) -> dict:
    """Parameters (millions), GFLOPS for one 224 px image, ImageNet top-1 (%): torchvision's description."""
    w = models.get_model_weights(name).DEFAULT        # the ImageNet weights' description, nothing downloaded
    return {"parameters (M)": w.meta["num_params"] / 1e6,   # ← TODO 1
            "GFLOPS at 224 px": w.meta["_ops"],   # ← TODO 2
            "ImageNet top-1 (%)": w.meta["_metrics"]["ImageNet-1K"]["acc@1"]}   # ← TODO 3


def step_cost(name: str, size: int = 512, amp=True, batch: int = 16, steps: int = 10) -> dict:
    """Seconds per training step and peak GPU memory (GB) of one backbone, on random data."""
    dev = torch.device("cuda")
    model = PretrainedCNN(name, pretrained=False).to(dev)       # random weights: the same cost, no download
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = grad_scaler(dev, amp)
    x = torch.rand(batch, 1, size, size, device=dev)   # ← TODO 4
    y = torch.rand(batch, device=dev)   # ← TODO 4
    torch.cuda.reset_peak_memory_stats(dev)
    try:
        for i in range(3 + steps):
            if i == 3:                                           # the first 3 steps warm up, untimed
                torch.cuda.synchronize(dev)                      # wait until the GPU has finished: CUDA is asynchronous
                t0 = time.perf_counter()
            with autocast(dev, amp):   # ← TODO 5
                out = model(x)   # ← TODO 5
            backward_and_step(loss_fn(out, y), model, opt, scaler)   # ← TODO 5
        torch.cuda.synchronize(dev)
        return {"s per step": (time.perf_counter() - t0) / steps,
                "peak GB": torch.cuda.max_memory_allocated(dev) / 1e9}
    except torch.OutOfMemoryError:
        return {"s per step": float("nan"), "peak GB": float("inf")}   # does not fit on this GPU
    finally:
        del model, opt
        torch.cuda.empty_cache()


def kept_values(name: str, size: int = 512) -> tuple[int, int]:
    """(values every layer outputs for one photograph, parameters): what training keeps, per photograph and per
    parameter. A forward hook on every layer counts its output."""
    net, total = getattr(models, name)().train(), 0

    def count(module, inputs, output):
        nonlocal total
        total += output[0].numel() if isinstance(output, torch.Tensor) and output.dim() == 4 else 0

    hooks = [m.register_forward_hook(count) for m in net.modules() if not list(m.children())]
    with torch.no_grad():
        net(torch.zeros(1, 3, size, size))
    for h in hooks:
        h.remove()
    return total, sum(p.numel() for p in net.parameters())


def picture(facts: pd.DataFrame, cost: pd.DataFrame | None, memory: pd.DataFrame, path: str) -> None:
    """The three tables as bar panels, one row per backbone."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [(facts, "parameters (M)", None), (facts, "GFLOPS at 224 px", None), (facts, "ImageNet top-1 (%)", None),
              (memory, "layer outputs per photograph (M values)", None)]
    if cost is not None:
        panels += [(cost, "s per step", ("16-bit", "float32")), (cost, "peak GB", ("16-bit", "float32"))]
    rows = (len(panels) + 2) // 3
    fig, grid = plt.subplots(rows, 3, figsize=(11, 2.7 * rows), squeeze=False)
    axes = list(grid.flat)
    for ax in axes[len(panels):]:
        ax.axis("off")
    names = list(facts.index)
    y = range(len(names))[::-1]
    for ax, (table, title, pair) in zip(axes, panels):
        if pair is None:
            values = table[title].astype(float)
            ax.barh(list(y), values, color="#2a78d6", height=0.6)
            for yi, v in zip(y, values):
                ax.text(v, yi, f" {v:.3g}", va="center", fontsize=8.5)
        else:
            for k, (part, colour) in enumerate(zip(pair, ("#2a78d6", "#eb6834"))):
                values = table[f"{title}, {part}"].astype(float).replace(float("inf"), float("nan"))
                yy = [v + 0.2 - 0.4 * k for v in y]
                ax.barh(yy, values, color=colour, height=0.38, label=part)
                for yi, v in zip(yy, values):
                    if v == v:
                        ax.text(v, yi, f" {v:.3g}", va="center", fontsize=8)
            if title == "peak GB":
                ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        ax.set_yticks(list(y), names if axes.index(ax) % 3 == 0 else [""] * len(names))
        ax.set_title(title.replace(" per photograph (M values)", ", M per photo"), loc="left", fontsize=9.5,
                     fontweight="bold")
        ax.margins(x=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    print(f"\nthe picture: {path}")


def check() -> bool:
    ok = True

    def report(passed: bool, what: str) -> None:
        nonlocal ok
        ok &= bool(passed)
        print(("PASS  " if passed else "FAIL  ") + what)

    try:
        f = backbone_facts("resnet18")
        report(abs(f["parameters (M)"] - 11.69) < 0.01, f"TODO 1: ResNet-18 has 11.69 M parameters ({f['parameters (M)']})")
        report(abs(f["GFLOPS at 224 px"] - 1.81) < 0.01, f"TODO 2: ResNet-18, 1.81 GFLOPS ({f['GFLOPS at 224 px']})")
        report(abs(f["ImageNet top-1 (%)"] - 69.76) < 0.01, f"TODO 3: ResNet-18, 69.76 % ({f['ImageNet top-1 (%)']})")
    except Exception as e:                                         # an unsolved TODO lands here
        report(False, f"TODO 1, 2, 3: backbone_facts is not complete ({type(e).__name__}: {e})")
    for name in CANDIDATES[1:]:
        try:
            PretrainedCNN(name, pretrained=False)
            report(True, f"src/model.py knows {name} (README, step 2)")
        except Exception as e:
            report(False, f"src/model.py does not know {name}: README, step 2 ({type(e).__name__}: {e})")
    if torch.cuda.is_available():
        try:
            c = step_cost("resnet18", size=128, batch=4, steps=2)
            # a real step leaves gradients and Adam's two moments: 4 float32 numbers per parameter, 187 MB
            need = 4 * 4 * sum(p.numel() for p in PretrainedCNN("resnet18", pretrained=False).parameters()) / 1e9
            report(c["s per step"] > 0 and c["peak GB"] >= need,
                   f"TODO 4, 5: step_cost trains: peak {c['peak GB']:.3f} GB, at least {need:.3f} GB "
                   "(weights, gradients, Adam's two moments)")
        except Exception as e:
            report(False, f"step_cost: {type(e).__name__}: {e}")
    else:
        print("----  TODO 4, 5: step_cost needs a GPU; on this machine it is not checked (Kaggle: README, Kaggle)")
    return ok


def main() -> None:
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "--check":
        sys.exit(0 if check() else 1)
    if what not in ("facts", "cost"):
        sys.exit("usage: python scripts/backbones.py facts | cost | --check")
    pd.set_option("display.width", 140)
    facts = pd.DataFrame({n: backbone_facts(n) for n in CANDIDATES}).T
    print("1. What it buys (torchvision's description of the ImageNet weights)\n", facts.round(2), "\n")
    if what == "facts":                      # TASK 2a: stop here; stop 1 is about what "cost" measures
        return

    cost = None
    if torch.cuda.is_available():
        rows = {}
        for n in CANDIDATES:
            half, full = step_cost(n, 512, True), step_cost(n, 512, False)
            rows[n] = {"s per step, 16-bit": half["s per step"], "s per step, float32": full["s per step"],
                       "peak GB, 16-bit": half["peak GB"], "peak GB, float32": full["peak GB"],
                       "4 folds, GPU minutes, 16-bit": half["s per step"] * STEPS_4_FOLDS / 60}
        cost = pd.DataFrame(rows).T
        print(f"2. What it costs on {torch.cuda.get_device_name(0)}: 512 px, batch 16\n", cost.round(3), "\n")
    else:
        print("2. What it costs: needs a GPU (here none). Run this script on Kaggle (README, Kaggle).\n")

    memory = {}
    for n in CANDIDATES:
        values, params = kept_values(n)
        memory[n] = {"weights, gradients, Adam (MB)": 16 * params / 1e6,
                     "layer outputs per photograph (M values)": values / 1e6,
                     "lecture 3's estimate, batch 16 (GB)": 16 * values * 2 / 1e9,
                     "measured peak, 16-bit (GB)": float("nan") if cost is None else cost.loc[n, "peak GB, 16-bit"]}
    memory = pd.DataFrame(memory).T
    print("3. Where the memory is: per parameter 4 float32 numbers; per photograph every layer's output, "
          "2 bytes in 16 bits\n", memory.round(2))
    Path("models").mkdir(exist_ok=True)
    picture(facts, cost, memory, "models/backbones.png")


if __name__ == "__main__":
    main()
```
</details>

### 2c: your choice, and its four folds (TODO 6)

By the lecture, choose the candidate with the best ImageNet accuracy that
your table says you can afford: it must fit your GPU's memory in 16 bits, and
its GPU minutes must fit the session. Then write its config: a copy of
`configs/resnet18.yaml` named `configs/<backbone>_512.yaml`, with **two lines
changed**: `name:` under `model:` (the name torchvision uses, as in the
tables) and `lr:` under `train:`, the learning rate lab 6 found for that
family:

| backbone | `name:` | `lr:` |
|---|---|---|
| ResNet-18 | `resnet18` | `3.0e-4` |
| EfficientNet-B0 | `efficientnet_b0` | `1.0e-3` |
| ConvNeXt-tiny | `convnext_tiny` | `3.0e-4` |

Everything else stays: **512 px like the base**, so that the backbone is the
only change and the four folds measure it. Then start the four folds in your
second terminal, with your config's name in place of `convnext_tiny_512`:

```bash
docker compose run --rm dev bash -c 'for k in 0 1 2 3; do \
    python -m src.train --fold $k --config configs/convnext_tiny_512.yaml --out models/convnext_tiny_512; done'
```

The first run downloads the ImageNet weights (110 MB for ConvNeXt-tiny).
Started by 0:45, the four folds are done before TASK 4 on a laptop GPU (about
a quarter of an hour; your cost table's last column is the lower bound of
yours). On Kaggle: [cell 4](#kaggle-two-t4s). Go on with TASK 3.

**Hints and the solution of 2c.** Open the solution at **0:42** at the
latest: the four folds must start by 0:45.

<details><summary>Hint for TODO 6</summary>

Kornblith: the best ImageNet model, ConvNeXt-tiny (82.5 %). Check in your
cost table that it fits your GPU's memory in 16 bits.
</details>

<details><summary><b>The solution of TASK 2c</b> (open it at 0:42 at the latest)</summary>

`configs/convnext_tiny_512.yaml` is `configs/resnet18.yaml` with these two lines changed:

```yaml
model:
  name: convnext_tiny            # ← TODO 6 (resnet18 in the base)
train:
  lr: 3.0e-4                     # ← TODO 6 (the same as ResNet-18's in lab 6)
```

Copy the file, change `name:`, keep the rest. Then the command above.
</details>

### Stop 2 (0:45): does a better ImageNet model help on our pages?

The question is on the slide; hands up. Your running folds answer it in
TASK 4. What you need from the lectures:

* *Lecture 6, transfer:* Kornblith et al. (2019): better ImageNet models
  usually transfer better. Your 2a table: ResNet-18 69.8 %, ConvNeXt-tiny
  82.5 % on ImageNet.
* *Lecture 6, before you freeze a backbone:* ask what it was trained to
  ignore. An ImageNet classifier learns to ignore mild blur; we fine-tune all
  of it (lab 6).
* *Overfitting:* ConvNeXt-tiny has 28.6 M parameters, ResNet-18 11.7 M. A
  fold trains on about 1400 photographs, from pretrained weights, with weight
  decay and augmentation.

## TASK 3: where are the errors? (lecture 5, part 5)

*Plot the residual y − ŷ against the prediction ŷ. A good model leaves nothing
but noise; every visible shape is something the model missed. Separate bands:
a category the model does not know; plot the residuals per category.* And
*the baseline is not optional*: an RMSE means something only next to the
RMSE of predicting the mean.

**What you do:** create `scripts/residuals.py` from the skeleton below and
write its four TODO lines. `load_oof` reads an experiment's four `*_val.csv`;
`by_group` makes one row per group, here the document family: `prose`,
`twocol` (two columns), `table`, `receipt`, `sparse` (a few lines on an almost
empty page). `by_prediction`, `compare`, the pictures and the check are given.

| TODO | function | which line | what it computes |
|---|---|---|---|
| 1 | `load_oof` | `d["residual"] = ...` | label minus prediction, y − ŷ, for every photograph: positive means predicted too low |
| 2 | `by_group`, inside the `for` loop | `"rmse": ...` | the group's RMSE, from its residuals |
| 3 | `by_group`, inside the `for` loop | `"bias": ...` | the group's mean residual |
| 4 | `by_group`, inside the `for` loop | `"baseline": ...` | the RMSE of predicting `mean_label`, the mean label of **all** photographs, for every photograph of the group |

<details><summary><code>scripts/residuals.py</code>, the skeleton: click to open, then copy all of it</summary>

```python
"""Where are the errors? An experiment's out-of-fold residuals, split by group (lecture 5, part 5).

One number hides the pattern. This script splits an experiment's out-of-fold
error by document family and by predicted usability, and puts next to each
group the baseline that is not optional: the RMSE of predicting the mean label
for every photograph.

    python scripts/residuals.py --check                                  # TASK 3's check, toy data, seconds
    python scripts/residuals.py models/resnet18                          # by family and by prediction (TASK 3);
                                                                         #   the picture: models/resnet18/residuals.png
    python scripts/residuals.py models/resnet18 models/convnext_tiny_512 # several: per fold and by family, side by
                                                                         #   side (TASK 4); the picture: models/compare.png
"""
from __future__ import annotations

import argparse
import glob
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

BINS = [0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0]            # predicted usability, for the residual-against-prediction table


def load_oof(folder: str) -> pd.DataFrame:
    """The four `*_val.csv` of an experiment folder, eval_ok rows only, plus a column `residual`."""
    files = sorted(glob.glob(f"{folder}/*_fold[0-9]_*_val.csv"))
    if len(files) != 4:
        raise SystemExit(f"{folder}: {len(files)} fold files, not 4 (is its training finished?)")
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d = d[d["eval_ok"] == 1].reset_index(drop=True)
    d["residual"] = ...                # TODO 1: the residual of every photograph, label minus prediction (lecture 5)
    return d


def by_group(d: pd.DataFrame, column: str) -> pd.DataFrame:
    """One row per value of `column`, then a row "all": photographs, rmse, bias, baseline.

    rmse      the RMSE of the group's predictions
    bias      the mean residual: above 0 the model predicts too low, below 0 too high
    baseline  the RMSE of predicting mean_label, the mean label of all photographs, for each one of the group
    """
    mean_label = d["usability"].mean()
    rows = {}
    for key, g in list(d.groupby(column, observed=True)) + [("all", d)]:
        rows[key] = {"photographs": len(g),
                     "rmse": ...,      # TODO 2: the RMSE of the group, from its residuals
                     "bias": ...,      # TODO 3: the mean residual of the group
                     "baseline": ...}  # TODO 4: the RMSE of predicting mean_label for every photograph of the group
    return pd.DataFrame.from_dict(rows, orient="index").astype({"photographs": int})


def by_prediction(d: pd.DataFrame) -> pd.DataFrame:
    """by_group on the predicted usability, cut into BINS: the residual plot as a table."""
    d = d.assign(predicted=pd.cut(d["pred"], BINS, include_lowest=True).astype(str))
    return by_group(d, "predicted")


def compare(folders: list[str]) -> pd.DataFrame:
    """RMSE by family, one column per experiment, and the baseline."""
    tables = {Path(f).name: by_group(load_oof(f), "family") for f in folders}
    out = pd.DataFrame({name: t["rmse"] for name, t in tables.items()})
    out.insert(0, "photographs", next(iter(tables.values()))["photographs"])
    out["baseline"] = next(iter(tables.values()))["baseline"]
    return out


# ---------------------------------------------------------------- the check

def check() -> bool:
    ok = True

    def report(passed: bool, what: str) -> None:
        nonlocal ok
        ok &= bool(passed)
        print(("PASS  " if passed else "FAIL  ") + what)

    # family a: predicted 0.1 too low everywhere; family b: wrong by 0.2, half up and half down
    y = np.array([0.9, 0.7, 0.5, 0.3, 0.8, 0.6, 0.4, 0.2])
    fam = ["a"] * 4 + ["b"] * 4
    pred = y - np.array([0.1, 0.1, 0.1, 0.1, 0.2, -0.2, 0.2, -0.2])
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for k in range(4):
                rows = pd.DataFrame({"image_id": [f"p{k}a", f"p{k}b", f"p{k}x"],
                                     "usability": [y[k], y[4 + k], 0.0], "eval_ok": [1, 1, 0],
                                     "family": ["a", "b", "a"], "pred": [pred[k], pred[4 + k], 1.0]})
                rows.to_csv(f"{tmp}/toy_fold{k}_seed42_val.csv", index=False)
            d = load_oof(tmp)
            report(len(d) == 8, "load_oof: four folds, eval_ok rows only")
            want = dict(zip([f"p{k}a" for k in range(4)] + [f"p{k}b" for k in range(4)], y - pred))
            got = dict(zip(d["image_id"], d["residual"]))
            report(all(abs(got[i] - want[i]) < 1e-9 for i in want), "residual = label - prediction")
        t = by_group(d, "family")
        report(list(t.index) == ["a", "b", "all"] and list(t["photographs"]) == [4, 4, 8],
               "by_group: a row per family, then all")
        report(np.allclose(t["rmse"].astype(float), [0.1, 0.2, np.sqrt(0.025)]), "rmse per group")
        report(np.allclose(t["bias"].astype(float), [0.1, 0.0, 0.05]),
               "bias: family a is predicted 0.1 too low (+0.1), family b's errors cancel (0)")
        base = [np.sqrt(np.mean((y[:4] - y.mean()) ** 2)), np.sqrt(np.mean((y[4:] - y.mean()) ** 2)), y.std()]
        report(np.allclose(t["baseline"].astype(float), base), "baseline: the mean label of ALL photographs, per group")
    except Exception as e:                                         # an unsolved TODO lands here
        report(False, f"{type(e).__name__}: {e}")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description="Out-of-fold residuals of experiment folders, by group")
    ap.add_argument("folders", nargs="*")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        sys.exit(0 if check() else 1)
    if not a.folders:
        ap.error("give one or more experiment folders, or --check")
    pd.set_option("display.width", 120)
    if len(a.folders) == 1:
        d = load_oof(a.folders[0])
        t = by_group(d, "family")
        print(f"{a.folders[0]}: by family\n{t.round(3)}\n")
        print(f"{a.folders[0]}: by predicted usability\n{by_prediction(d).round(3)}")
        plot_one(d, t, f"{a.folders[0]}/residuals.png")
    else:
        folds = pd.DataFrame({Path(f).name: by_fold(f) for f in a.folders}).T
        print(f"RMSE per fold, and pooled out of fold\n{folds.round(4)}\n")
        family = compare(a.folders)
        print(f"RMSE by family, out of fold\n{family.round(3)}")
        plot_compare(folds, family, "models/compare.png")


# ---------------------------------------------------------------- the pictures (given)

def by_fold(folder: str) -> pd.Series:
    """Each fold's RMSE and the pooled one, from the four *_val.csv (eval_ok rows)."""
    files = sorted(glob.glob(f"{folder}/*_fold[0-9]_*_val.csv"))
    out = {}
    for f in files:
        d = pd.read_csv(f)
        d = d[d["eval_ok"] == 1]
        out[f"fold {f.split('_fold')[1][0]}"] = float(np.sqrt(np.mean((d["usability"] - d["pred"]) ** 2)))
    out["out of fold"] = float(np.sqrt(np.mean(load_oof(folder)["residual"] ** 2)))
    return pd.Series(out)


def plot_one(d: pd.DataFrame, t: pd.DataFrame, path: str) -> None:
    """The residual plot, one panel per family (lecture 5), and the family table as bars."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fams = sorted(d["family"].unique())
    fig, axes = plt.subplots(1, len(fams) + 1, figsize=(3.0 * (len(fams) + 1), 3.2))
    centres = (np.array(BINS[:-1]) + np.array(BINS[1:])) / 2
    for ax, fam in zip(axes, fams):
        g = d[d["family"] == fam]
        ax.scatter(d["pred"], d["residual"], s=3, color="#c3c2b7", linewidths=0)
        ax.scatter(g["pred"], g["residual"], s=5, color="#2a78d6", linewidths=0)
        mean = g.groupby(pd.cut(g["pred"], BINS, include_lowest=True), observed=False)["residual"].mean()
        ax.plot(centres, mean.to_numpy(), color="#104281", lw=2)
        ax.axhline(0, color="#52514e", lw=0.8)
        ax.set_title(f"{fam}: RMSE {t.loc[fam, 'rmse']:.3f}, bias {t.loc[fam, 'bias']:+.3f}", fontsize=8.5)
        ax.set_xlabel("predicted ŷ", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("residual y − ŷ")
    ax = axes[-1]
    rows = [f for f in t.index if f != "all"]
    y = np.arange(len(rows))[::-1]
    ax.barh(y + 0.2, t.loc[rows, "baseline"].astype(float), height=0.38, color="#a8a79f", label="mean predictor")
    ax.barh(y - 0.2, t.loc[rows, "rmse"].astype(float), height=0.38, color="#2a78d6", label="this model")
    ax.set_yticks(y, rows)
    ax.set_title("RMSE by family", fontsize=8.5)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0, -0.12))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    print(f"\nthe picture: {path}")


def plot_compare(folds: pd.DataFrame, family: pd.DataFrame, path: str) -> None:
    """Per fold and by family, one bar per experiment; the mean predictor in grey."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
    runs = list(folds.index)
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.6 + 0.45 * max(len(folds.columns), len(family)) * len(runs)))
    for ax, table, title in ((axes[0], folds.T, "RMSE per fold, and pooled"), (axes[1], family, "RMSE by family")):
        series = ([("mean predictor", "#a8a79f")] if title.endswith("family") else []) + list(zip(runs, colours))
        rows = list(table.index)
        y = np.arange(len(rows))[::-1]
        h = 0.8 / len(series)
        for k, (name, colour) in enumerate(series):
            values = (table["baseline"] if name == "mean predictor" else table[name]).astype(float)
            yy = y + 0.4 - h * (k + 0.5)
            ax.barh(yy, values, height=h * 0.9, color=colour, label=name)
            for yi, v in zip(yy, values):
                ax.text(v, yi, f" {v:.3f}", va="center", fontsize=7.5)
        ax.set_yticks(y, rows)
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
        ax.margins(x=0.15)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    print(f"\nthe picture: {path}")


if __name__ == "__main__":
    main()
```
</details>

**The check**, on made-up predictions with known errors (seconds, a CPU is
enough). Every line must say PASS:

```bash
python scripts/residuals.py --check
```

**Then on the base** (the four `*_val.csv` are enough, a CPU too):

```bash
python scripts/residuals.py models/resnet18
```

It prints two tables, by family and by predicted usability (the residual
plot as a table), and draws `models/resnet18/residuals.png`: one panel per
family, that family's photographs in blue over all the others in grey, the
mean residual per prediction bin as a line, and the family table as bars next
to the mean predictor. **Write down** the worst family of the base, its bias,
and one sentence: why do you think the network gets it wrong? TASK 4 checks it
against your new backbone.

**Hints and the solution of TASK 3.** Open the solution at **0:55** at the
latest: at 1:00 the extras start, and TASK 4 needs this file.

<details><summary>Hint for TODO 1</summary>

`d["usability"] - d["pred"]`: a whole column at once. The label column is
`usability`, the prediction `pred` (what `src/train.py` writes into
`*_val.csv`).
</details>

<details><summary>Hint for TODO 2 and 3</summary>

`np.sqrt(np.mean(g["residual"] ** 2))` and `g["residual"].mean()`. The RMSE
squares the residuals, so errors up and down both count; the bias does not, so
they cancel. A family whose bias is clearly above 0 is predicted too low
systematically; one with bias near 0 errs both ways.
</details>

<details><summary>Hint for TODO 4: which mean?</summary>

The baseline residuals are `g["usability"] - mean_label`, then the same RMSE.
`mean_label` is computed once, over all photographs, at the top of the
function: a model that knows nothing knows no families either. (The group's own
mean would be the baseline of a model that knows the family.)
</details>

<details><summary><b>The solution of TASK 3</b> (open it at 0:55 at the latest): TODO by TODO, then the whole file</summary>

**TODO 1**, in `load_oof`:

```python
d["residual"] = d["usability"] - d["pred"]
```

**TODO 2**, in `by_group`:

```python
"rmse": np.sqrt(np.mean(g["residual"] ** 2)),
```

**TODO 3**, in `by_group`:

```python
"bias": g["residual"].mean(),
```

**TODO 4**, in `by_group`:

```python
"baseline": np.sqrt(np.mean((g["usability"] - mean_label) ** 2))}
```

**The whole file, solved.** Replace all of `scripts/residuals.py` with this and save it. The lines marked `# ← TODO n` are the ones above; every other line is the skeleton, unchanged.

```python
"""Where are the errors? An experiment's out-of-fold residuals, split by group (lecture 5, part 5).

One number hides the pattern. This script splits an experiment's out-of-fold
error by document family and by predicted usability, and puts next to each
group the baseline that is not optional: the RMSE of predicting the mean label
for every photograph.

    python scripts/residuals.py --check                                  # TASK 3's check, toy data, seconds
    python scripts/residuals.py models/resnet18                          # by family and by prediction (TASK 3);
                                                                         #   the picture: models/resnet18/residuals.png
    python scripts/residuals.py models/resnet18 models/convnext_tiny_512 # several: per fold and by family, side by
                                                                         #   side (TASK 4); the picture: models/compare.png
"""
from __future__ import annotations

import argparse
import glob
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

BINS = [0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0]            # predicted usability, for the residual-against-prediction table


def load_oof(folder: str) -> pd.DataFrame:
    """The four `*_val.csv` of an experiment folder, eval_ok rows only, plus a column `residual`."""
    files = sorted(glob.glob(f"{folder}/*_fold[0-9]_*_val.csv"))
    if len(files) != 4:
        raise SystemExit(f"{folder}: {len(files)} fold files, not 4 (is its training finished?)")
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d = d[d["eval_ok"] == 1].reset_index(drop=True)
    d["residual"] = d["usability"] - d["pred"]   # ← TODO 1
    return d


def by_group(d: pd.DataFrame, column: str) -> pd.DataFrame:
    """One row per value of `column`, then a row "all": photographs, rmse, bias, baseline.

    rmse      the RMSE of the group's predictions
    bias      the mean residual: above 0 the model predicts too low, below 0 too high
    baseline  the RMSE of predicting mean_label, the mean label of all photographs, for each one of the group
    """
    mean_label = d["usability"].mean()
    rows = {}
    for key, g in list(d.groupby(column, observed=True)) + [("all", d)]:
        rows[key] = {"photographs": len(g),
                     "rmse": np.sqrt(np.mean(g["residual"] ** 2)),   # ← TODO 2
                     "bias": g["residual"].mean(),   # ← TODO 3
                     "baseline": np.sqrt(np.mean((g["usability"] - mean_label) ** 2))}   # ← TODO 4
    return pd.DataFrame.from_dict(rows, orient="index").astype({"photographs": int})


def by_prediction(d: pd.DataFrame) -> pd.DataFrame:
    """by_group on the predicted usability, cut into BINS: the residual plot as a table."""
    d = d.assign(predicted=pd.cut(d["pred"], BINS, include_lowest=True).astype(str))
    return by_group(d, "predicted")


def compare(folders: list[str]) -> pd.DataFrame:
    """RMSE by family, one column per experiment, and the baseline."""
    tables = {Path(f).name: by_group(load_oof(f), "family") for f in folders}
    out = pd.DataFrame({name: t["rmse"] for name, t in tables.items()})
    out.insert(0, "photographs", next(iter(tables.values()))["photographs"])
    out["baseline"] = next(iter(tables.values()))["baseline"]
    return out


# ---------------------------------------------------------------- the check

def check() -> bool:
    ok = True

    def report(passed: bool, what: str) -> None:
        nonlocal ok
        ok &= bool(passed)
        print(("PASS  " if passed else "FAIL  ") + what)

    # family a: predicted 0.1 too low everywhere; family b: wrong by 0.2, half up and half down
    y = np.array([0.9, 0.7, 0.5, 0.3, 0.8, 0.6, 0.4, 0.2])
    fam = ["a"] * 4 + ["b"] * 4
    pred = y - np.array([0.1, 0.1, 0.1, 0.1, 0.2, -0.2, 0.2, -0.2])
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for k in range(4):
                rows = pd.DataFrame({"image_id": [f"p{k}a", f"p{k}b", f"p{k}x"],
                                     "usability": [y[k], y[4 + k], 0.0], "eval_ok": [1, 1, 0],
                                     "family": ["a", "b", "a"], "pred": [pred[k], pred[4 + k], 1.0]})
                rows.to_csv(f"{tmp}/toy_fold{k}_seed42_val.csv", index=False)
            d = load_oof(tmp)
            report(len(d) == 8, "load_oof: four folds, eval_ok rows only")
            want = dict(zip([f"p{k}a" for k in range(4)] + [f"p{k}b" for k in range(4)], y - pred))
            got = dict(zip(d["image_id"], d["residual"]))
            report(all(abs(got[i] - want[i]) < 1e-9 for i in want), "residual = label - prediction")
        t = by_group(d, "family")
        report(list(t.index) == ["a", "b", "all"] and list(t["photographs"]) == [4, 4, 8],
               "by_group: a row per family, then all")
        report(np.allclose(t["rmse"].astype(float), [0.1, 0.2, np.sqrt(0.025)]), "rmse per group")
        report(np.allclose(t["bias"].astype(float), [0.1, 0.0, 0.05]),
               "bias: family a is predicted 0.1 too low (+0.1), family b's errors cancel (0)")
        base = [np.sqrt(np.mean((y[:4] - y.mean()) ** 2)), np.sqrt(np.mean((y[4:] - y.mean()) ** 2)), y.std()]
        report(np.allclose(t["baseline"].astype(float), base), "baseline: the mean label of ALL photographs, per group")
    except Exception as e:                                         # an unsolved TODO lands here
        report(False, f"{type(e).__name__}: {e}")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description="Out-of-fold residuals of experiment folders, by group")
    ap.add_argument("folders", nargs="*")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        sys.exit(0 if check() else 1)
    if not a.folders:
        ap.error("give one or more experiment folders, or --check")
    pd.set_option("display.width", 120)
    if len(a.folders) == 1:
        d = load_oof(a.folders[0])
        t = by_group(d, "family")
        print(f"{a.folders[0]}: by family\n{t.round(3)}\n")
        print(f"{a.folders[0]}: by predicted usability\n{by_prediction(d).round(3)}")
        plot_one(d, t, f"{a.folders[0]}/residuals.png")
    else:
        folds = pd.DataFrame({Path(f).name: by_fold(f) for f in a.folders}).T
        print(f"RMSE per fold, and pooled out of fold\n{folds.round(4)}\n")
        family = compare(a.folders)
        print(f"RMSE by family, out of fold\n{family.round(3)}")
        plot_compare(folds, family, "models/compare.png")


# ---------------------------------------------------------------- the pictures (given)

def by_fold(folder: str) -> pd.Series:
    """Each fold's RMSE and the pooled one, from the four *_val.csv (eval_ok rows)."""
    files = sorted(glob.glob(f"{folder}/*_fold[0-9]_*_val.csv"))
    out = {}
    for f in files:
        d = pd.read_csv(f)
        d = d[d["eval_ok"] == 1]
        out[f"fold {f.split('_fold')[1][0]}"] = float(np.sqrt(np.mean((d["usability"] - d["pred"]) ** 2)))
    out["out of fold"] = float(np.sqrt(np.mean(load_oof(folder)["residual"] ** 2)))
    return pd.Series(out)


def plot_one(d: pd.DataFrame, t: pd.DataFrame, path: str) -> None:
    """The residual plot, one panel per family (lecture 5), and the family table as bars."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fams = sorted(d["family"].unique())
    fig, axes = plt.subplots(1, len(fams) + 1, figsize=(3.0 * (len(fams) + 1), 3.2))
    centres = (np.array(BINS[:-1]) + np.array(BINS[1:])) / 2
    for ax, fam in zip(axes, fams):
        g = d[d["family"] == fam]
        ax.scatter(d["pred"], d["residual"], s=3, color="#c3c2b7", linewidths=0)
        ax.scatter(g["pred"], g["residual"], s=5, color="#2a78d6", linewidths=0)
        mean = g.groupby(pd.cut(g["pred"], BINS, include_lowest=True), observed=False)["residual"].mean()
        ax.plot(centres, mean.to_numpy(), color="#104281", lw=2)
        ax.axhline(0, color="#52514e", lw=0.8)
        ax.set_title(f"{fam}: RMSE {t.loc[fam, 'rmse']:.3f}, bias {t.loc[fam, 'bias']:+.3f}", fontsize=8.5)
        ax.set_xlabel("predicted ŷ", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("residual y − ŷ")
    ax = axes[-1]
    rows = [f for f in t.index if f != "all"]
    y = np.arange(len(rows))[::-1]
    ax.barh(y + 0.2, t.loc[rows, "baseline"].astype(float), height=0.38, color="#a8a79f", label="mean predictor")
    ax.barh(y - 0.2, t.loc[rows, "rmse"].astype(float), height=0.38, color="#2a78d6", label="this model")
    ax.set_yticks(y, rows)
    ax.set_title("RMSE by family", fontsize=8.5)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0, -0.12))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    print(f"\nthe picture: {path}")


def plot_compare(folds: pd.DataFrame, family: pd.DataFrame, path: str) -> None:
    """Per fold and by family, one bar per experiment; the mean predictor in grey."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
    runs = list(folds.index)
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.6 + 0.45 * max(len(folds.columns), len(family)) * len(runs)))
    for ax, table, title in ((axes[0], folds.T, "RMSE per fold, and pooled"), (axes[1], family, "RMSE by family")):
        series = ([("mean predictor", "#a8a79f")] if title.endswith("family") else []) + list(zip(runs, colours))
        rows = list(table.index)
        y = np.arange(len(rows))[::-1]
        h = 0.8 / len(series)
        for k, (name, colour) in enumerate(series):
            values = (table["baseline"] if name == "mean predictor" else table[name]).astype(float)
            yy = y + 0.4 - h * (k + 0.5)
            ax.barh(yy, values, height=h * 0.9, color=colour, label=name)
            for yi, v in zip(yy, values):
                ax.text(v, yi, f" {v:.3f}", va="center", fontsize=7.5)
        ax.set_yticks(y, rows)
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
        ax.margins(x=0.15)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    print(f"\nthe picture: {path}")


if __name__ == "__main__":
    main()
```
</details>

## ⭐ Extras: while your backbone trains (1:00 to 1:10), or at home

Each extra is one more config and four more folds, queued in your second
terminal after the running ones. Each is a candidate step for your log.
**Write your prediction down before each run.**

**⭐ E1: ConvNeXt-tiny at 768 px.** Text needs pixels: at 512 px a line of body
text on an A4 page is a few pixels high. Lab 6's extra E1 tried 768 px with
ResNet-18; this is the same with the better backbone. Copy
`configs/convnext_tiny_512.yaml` to `configs/convnext_tiny_768.yaml` and set
`image_size: 768`. Your cost table prices it: about 2.25 times the step time
and the memory (in 16 bits a T4's 16 GB holds it, in float32 it would not).
About 75 minutes for four folds on a laptop GPU: start it tonight, or on
Kaggle as a background version.

**⭐ E3: the middle of the table, EfficientNet-B0.** Kornblith's rule predicts
an order: is EfficientNet-B0 (77.7 % on ImageNet) between ResNet-18 and
ConvNeXt-tiny on our pages too? `configs/efficientnet_b0_512.yaml`: a copy of
`resnet18.yaml` with `name: efficientnet_b0` and `lr: 1.0e-3`.

**⭐ E2: is the mirror a claim that holds? (lecture 6, part 7)** Since lab 4,
every training photograph has been mirrored left to right with probability
one half, and shifted by up to 16 pixels. Our label is how well OCR reads the
page, and **OCR cannot read a mirrored page at all**. So is a mirrored
photograph, trained with the original's label, a training example with the
wrong label? It depends on what the network learns. It does not read: at
512 px most words are a few pixels high. What it can see is what damages the
reading: blur, faint toner, stains, folds, a dark exposure, and none of that
changes in a mirror. A transform that does change it breaks the claim: blur,
contrast, JPEG, and a less obvious one, a **rotation**, which moves every pixel
off the grid and averages four old pixels into each new one. E2 measures it.

*E2a, `src/augment.py` (TODO 1 to 3).* Create it from the skeleton below and
write the three lines marked `# TODO`; the shift and the check are given.

| TODO | function | which line | what |
|---|---|---|---|
| 1 | `augment_photo` | `a = ...`, inside `if rotate:` | a random angle, uniform in `[-rotate, rotate]` degrees, from `np.random` (each DataLoader worker seeds it) |
| 2 | `augment_photo` | `x = ...`, the next line | `x` rotated by `a` degrees with PIL: bilinear, the uncovered corners `GREY`, back to a numpy array |
| 3 | `augment_photo` | the condition `if ...:` before `x = x[:, ::-1]` | only if `mirror` is on, and then with probability one half: the switch first, then the one random number |

<details><summary><code>src/augment.py</code>, the skeleton: click to open, then copy all of it</summary>

```python
"""Training-time augmentation: the changes to a photograph that leave its label as it is.

Lecture 6, part 7: every transform makes a claim, "this change does not change
the answer". Our answer is the usability of the page, read off how well OCR
recovers its words. Blur, contrast, toner and stains are what that label
measures, so a transform that changes them makes a training example with the
wrong label. Lab 4 kept two transforms whose claim holds: the left-right mirror
and a shift by whole pixels. Both only move pixels around; neither makes a new
grey level, so neither changes how sharp the page is.

Lab 7 adds two switches: `mirror` turns the mirror off, and `rotate` adds a
small random rotation, which resamples every pixel. `src/data.py`'s `Photos`
calls `augment_photo` for every training photograph.

    python -m src.augment --check      # extra E2's check, on toy pages, seconds, a CPU is enough
"""
from __future__ import annotations

import sys

import numpy as np
from PIL import Image

GREY = 128                             # the letterbox's grey (src/data.py): what uncovered borders show


def augment_photo(x: np.ndarray, max_shift: int = 16, mirror: bool = True, rotate: float = 0.0) -> np.ndarray:
    """A random training view of `x`, a grey uint8 (size, size) photograph; an array of the same shape.

    1. rotate:    by a random angle, uniform in [-rotate, rotate] degrees, bilinear, the corners GREY
    2. mirror:    left to right, with probability 1/2, if the switch is on
    3. max_shift: by up to max_shift px in each direction, the uncovered border GREY

    With rotate=0 and mirror=True this is lab 4's augmentation, random draw for
    random draw, so the training of every earlier config is unchanged.
    """
    size = x.shape[0]
    if rotate:
        a = ...                        # TODO 1: a random angle, uniform in [-rotate, rotate] degrees
        x = ...                        # TODO 2: x rotated by a degrees: bilinear, the corners GREY, back to numpy
    if ...:                            # TODO 3: mirror only if the switch is on, and then with probability 1/2
        x = x[:, ::-1]
    if max_shift:
        s = max_shift
        pad = np.pad(x, s, constant_values=GREY)
        dy, dx = np.random.randint(0, 2 * s + 1, size=2)
        x = pad[dy:dy + size, dx:dx + size]
    return x


# ---------------------------------------------------------------- the check

def toy_page(size: int = 128, seed: int = 0) -> np.ndarray:
    """White paper with black 'words': short horizontal bars, as sharp as a pixel grid allows."""
    rng = np.random.default_rng(seed)
    page = np.full((size, size), 235, np.uint8)
    for row in range(8, size - 8, 10):
        col = int(rng.integers(4, 12))
        while col < size - 12:
            w = int(rng.integers(4, 14))
            page[row:row + 4, col:col + w] = 20
            col += w + int(rng.integers(3, 7))
    return page


def sharpness(x: np.ndarray) -> float:
    """The variance of the Laplacian, a classic measure of focus: blur lowers it."""
    x = x.astype(np.float64)
    lap = x[1:-1, :-2] + x[1:-1, 2:] + x[:-2, 1:-1] + x[2:, 1:-1] - 4 * x[1:-1, 1:-1]
    return float(lap.var())


def check() -> bool:
    page, ok = toy_page(), True

    def report(passed: bool, what: str) -> None:
        nonlocal ok
        ok &= bool(passed)
        print(("PASS  " if passed else "FAIL  ") + what)

    def runs(**kw):
        np.random.seed(0)
        return [np.asarray(augment_photo(page, **kw)) for _ in range(400)]

    try:
        out = runs(max_shift=0, mirror=False)
        report(all(o.shape == page.shape and o.dtype == np.uint8 for o in out), "shape and dtype kept")
        report(all(np.array_equal(o, page) for o in out), "mirror=False, no shift, no rotation: the photograph as it is")

        out = runs(max_shift=0, mirror=True)
        flipped = sum(np.array_equal(o, page[:, ::-1]) for o in out)
        same = sum(np.array_equal(o, page) for o in out)
        report(flipped + same == len(out) and 150 < flipped < 250,
               f"mirror=True: mirrored {flipped} times of {len(out)}, otherwise as it is (want about half)")

        np.random.seed(1)
        got = np.asarray(augment_photo(page, max_shift=0, mirror=False, rotate=3.0))
        np.random.seed(1)
        a = np.random.uniform(-3.0, 3.0)
        want = np.asarray(Image.fromarray(page).rotate(a, resample=Image.BILINEAR, fillcolor=GREY))
        report(got.shape == page.shape and np.array_equal(got, want),
               f"rotate=3: one uniform draw in [-3, 3] ({a:+.2f} degrees here), bilinear, corners grey")

        np.random.seed(0)
        lab4 = [np.asarray(augment_photo(page)) for _ in range(50)]
        np.random.seed(0)
        ref = []
        for _ in range(50):
            x = page[:, ::-1] if np.random.rand() < 0.5 else page
            pad = np.pad(x, 16, constant_values=GREY)
            dy, dx = np.random.randint(0, 33, size=2)
            ref.append(pad[dy:dy + page.shape[0], dx:dx + page.shape[0]])
        report(all(np.array_equal(p, q) for p, q in zip(lab4, ref)),
               "the defaults are lab 4's augmentation, draw for draw (earlier configs train as before)")
    except Exception as e:                                         # an unsolved TODO lands here
        report(False, f"{type(e).__name__}: {e}")
        return False

    # not a test: what each transform does to the sharpness of the toy page
    base = sharpness(page)
    print("\nsharpness of the toy page (variance of the Laplacian), relative to the page as it is:")
    np.random.seed(0)
    print(f"  mirrored            {sharpness(page[:, ::-1]) / base:.3f}")
    for deg in (0.5, 1.0, 3.0):
        r = np.asarray(Image.fromarray(page).rotate(deg, resample=Image.BILINEAR, fillcolor=235))
        print(f"  rotated {deg:3.1f} degrees {sharpness(r[8:-8, 8:-8]) / sharpness(page[8:-8, 8:-8]):.3f}")
    levels = len(np.unique(np.asarray(Image.fromarray(page).rotate(3, resample=Image.BILINEAR, fillcolor=235))))
    print(f"  grey levels: {len(np.unique(page))} on the page, {levels} after a 3 degree rotation")
    return ok


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(0 if check() else 1)
    print(__doc__)
```
</details>

Check it (seconds, a CPU is enough); every line must say PASS, and below the
checks it prints what each transform does to a toy page's sharpness:

```bash
python -m src.augment --check
```

<details><summary>Hint for TODO 1</summary>

`np.random.uniform(-rotate, rotate)`. Not `random` or `torch`: the DataLoader
workers seed numpy (`worker_init` in `src/data.py`).
</details>

<details><summary>Hint for TODO 2</summary>

`Image.fromarray(x).rotate(a, resample=Image.BILINEAR, fillcolor=GREY)` rotates
about the centre and keeps the size; `np.asarray(...)` turns it back.
</details>

<details><summary>Hint for TODO 3: why the order matters</summary>

`mirror and np.random.rand() < 0.5`. With `mirror=True` this draws exactly one
random number per photograph, as lab 4 did, so every earlier config gets the
same mirrors and shifts and its numbers reproduce. With `mirror=False`, `and`
stops before the draw.
</details>

<details><summary><b>The solution of E2a</b> (an extra: open it when you like): TODO by TODO, then the whole file</summary>

**TODO 1**, in `augment_photo`:

```python
a = np.random.uniform(-rotate, rotate)
```

**TODO 2**, in `augment_photo`:

```python
x = np.asarray(Image.fromarray(x).rotate(a, resample=Image.BILINEAR, fillcolor=GREY))
```

**TODO 3**, in `augment_photo`:

```python
if mirror and np.random.rand() < 0.5:
```

**The whole file, solved.** Replace all of `src/augment.py` with this and save it. The lines marked `# ← TODO n` are the ones above; every other line is the skeleton, unchanged.

```python
"""Training-time augmentation: the changes to a photograph that leave its label as it is.

Lecture 6, part 7: every transform makes a claim, "this change does not change
the answer". Our answer is the usability of the page, read off how well OCR
recovers its words. Blur, contrast, toner and stains are what that label
measures, so a transform that changes them makes a training example with the
wrong label. Lab 4 kept two transforms whose claim holds: the left-right mirror
and a shift by whole pixels. Both only move pixels around; neither makes a new
grey level, so neither changes how sharp the page is.

Lab 7 adds two switches: `mirror` turns the mirror off, and `rotate` adds a
small random rotation, which resamples every pixel. `src/data.py`'s `Photos`
calls `augment_photo` for every training photograph.

    python -m src.augment --check      # extra E2's check, on toy pages, seconds, a CPU is enough
"""
from __future__ import annotations

import sys

import numpy as np
from PIL import Image

GREY = 128                             # the letterbox's grey (src/data.py): what uncovered borders show


def augment_photo(x: np.ndarray, max_shift: int = 16, mirror: bool = True, rotate: float = 0.0) -> np.ndarray:
    """A random training view of `x`, a grey uint8 (size, size) photograph; an array of the same shape.

    1. rotate:    by a random angle, uniform in [-rotate, rotate] degrees, bilinear, the corners GREY
    2. mirror:    left to right, with probability 1/2, if the switch is on
    3. max_shift: by up to max_shift px in each direction, the uncovered border GREY

    With rotate=0 and mirror=True this is lab 4's augmentation, random draw for
    random draw, so the training of every earlier config is unchanged.
    """
    size = x.shape[0]
    if rotate:
        a = np.random.uniform(-rotate, rotate)   # ← TODO 1
        x = np.asarray(Image.fromarray(x).rotate(a, resample=Image.BILINEAR, fillcolor=GREY))   # ← TODO 2
    if mirror and np.random.rand() < 0.5:   # ← TODO 3
        x = x[:, ::-1]
    if max_shift:
        s = max_shift
        pad = np.pad(x, s, constant_values=GREY)
        dy, dx = np.random.randint(0, 2 * s + 1, size=2)
        x = pad[dy:dy + size, dx:dx + size]
    return x


# ---------------------------------------------------------------- the check

def toy_page(size: int = 128, seed: int = 0) -> np.ndarray:
    """White paper with black 'words': short horizontal bars, as sharp as a pixel grid allows."""
    rng = np.random.default_rng(seed)
    page = np.full((size, size), 235, np.uint8)
    for row in range(8, size - 8, 10):
        col = int(rng.integers(4, 12))
        while col < size - 12:
            w = int(rng.integers(4, 14))
            page[row:row + 4, col:col + w] = 20
            col += w + int(rng.integers(3, 7))
    return page


def sharpness(x: np.ndarray) -> float:
    """The variance of the Laplacian, a classic measure of focus: blur lowers it."""
    x = x.astype(np.float64)
    lap = x[1:-1, :-2] + x[1:-1, 2:] + x[:-2, 1:-1] + x[2:, 1:-1] - 4 * x[1:-1, 1:-1]
    return float(lap.var())


def check() -> bool:
    page, ok = toy_page(), True

    def report(passed: bool, what: str) -> None:
        nonlocal ok
        ok &= bool(passed)
        print(("PASS  " if passed else "FAIL  ") + what)

    def runs(**kw):
        np.random.seed(0)
        return [np.asarray(augment_photo(page, **kw)) for _ in range(400)]

    try:
        out = runs(max_shift=0, mirror=False)
        report(all(o.shape == page.shape and o.dtype == np.uint8 for o in out), "shape and dtype kept")
        report(all(np.array_equal(o, page) for o in out), "mirror=False, no shift, no rotation: the photograph as it is")

        out = runs(max_shift=0, mirror=True)
        flipped = sum(np.array_equal(o, page[:, ::-1]) for o in out)
        same = sum(np.array_equal(o, page) for o in out)
        report(flipped + same == len(out) and 150 < flipped < 250,
               f"mirror=True: mirrored {flipped} times of {len(out)}, otherwise as it is (want about half)")

        np.random.seed(1)
        got = np.asarray(augment_photo(page, max_shift=0, mirror=False, rotate=3.0))
        np.random.seed(1)
        a = np.random.uniform(-3.0, 3.0)
        want = np.asarray(Image.fromarray(page).rotate(a, resample=Image.BILINEAR, fillcolor=GREY))
        report(got.shape == page.shape and np.array_equal(got, want),
               f"rotate=3: one uniform draw in [-3, 3] ({a:+.2f} degrees here), bilinear, corners grey")

        np.random.seed(0)
        lab4 = [np.asarray(augment_photo(page)) for _ in range(50)]
        np.random.seed(0)
        ref = []
        for _ in range(50):
            x = page[:, ::-1] if np.random.rand() < 0.5 else page
            pad = np.pad(x, 16, constant_values=GREY)
            dy, dx = np.random.randint(0, 33, size=2)
            ref.append(pad[dy:dy + page.shape[0], dx:dx + page.shape[0]])
        report(all(np.array_equal(p, q) for p, q in zip(lab4, ref)),
               "the defaults are lab 4's augmentation, draw for draw (earlier configs train as before)")
    except Exception as e:                                         # an unsolved TODO lands here
        report(False, f"{type(e).__name__}: {e}")
        return False

    # not a test: what each transform does to the sharpness of the toy page
    base = sharpness(page)
    print("\nsharpness of the toy page (variance of the Laplacian), relative to the page as it is:")
    np.random.seed(0)
    print(f"  mirrored            {sharpness(page[:, ::-1]) / base:.3f}")
    for deg in (0.5, 1.0, 3.0):
        r = np.asarray(Image.fromarray(page).rotate(deg, resample=Image.BILINEAR, fillcolor=235))
        print(f"  rotated {deg:3.1f} degrees {sharpness(r[8:-8, 8:-8]) / sharpness(page[8:-8, 8:-8]):.3f}")
    levels = len(np.unique(np.asarray(Image.fromarray(page).rotate(3, resample=Image.BILINEAR, fillcolor=235))))
    print(f"  grey levels: {len(np.unique(page))} on the page, {levels} after a 3 degree rotation")
    return ok


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(0 if check() else 1)
    print(__doc__)
```
</details>

*E2b (given), `src/data.py` and `src/train.py` use it.* After E2a's check
passes, five changes; each shows the lines as they are and what they become.

1. `src/data.py`, the imports: after the line
   `from torch.utils.data import Dataset`, add an empty line and

   ```python
   from src.augment import augment_photo
   ```

2. `src/data.py`, `Photos.__init__`: its second line,
   `max_shift: int = 16):`, becomes

   ```python
                    max_shift: int = 16, mirror: bool = True, rotate: float = 0.0):
   ```

3. `src/data.py`, `Photos.__init__`: after the line
   `self.size, self.augment, self.max_shift = size, augment, max_shift`, add

   ```python
           self.mirror, self.rotate = mirror, rotate
   ```

4. `src/data.py`, `Photos.__getitem__`: the whole block under
   `if self.augment:` (seven lines: the mirror and the shift) becomes one
   line, so that the block reads

   ```python
           if self.augment:
               x = augment_photo(x, self.max_shift, self.mirror, self.rotate)     # lab 7, E2: src/augment.py
   ```

5. `src/train.py`, in `loader`: the line
   `size=d["image_size"], augment=augment, max_shift=t["max_shift"])` becomes
   the two lines

   ```python
                       size=d["image_size"], augment=augment, max_shift=t["max_shift"],
                       mirror=t.get("mirror", True), rotate=t.get("rotate", 0.0))
   ```

Every earlier config trains exactly as before: `mirror` defaults to on,
`rotate` to 0.

*E2c, the run.* `configs/resnet18_nomirror.yaml`: a copy of `resnet18.yaml`
with one line added under `train:`, `mirror: false`. Optionally a second one,
`configs/resnet18_rot3.yaml`, with `mirror: false` and `rotate: 3.0`: the
rotation instead of the mirror. Four folds each, as in 2c. TASK 4's
comparison shows the result when you add its folder.

## TASK 4: compare, submit, choose (lectures 1 and 5)

**When:** your backbone's four folds are complete (on a laptop GPU about 16
minutes after the start; on Kaggle it may finish after the lab: then TASK 4
at home). Until then, the extras.

**1. The comparison** (a CPU is enough; the four `*_val.csv` of each folder):

```bash
python scripts/residuals.py models/resnet18 models/convnext_tiny_512
```

It prints each fold's RMSE and the pooled out-of-fold RMSE, then your TASK 3
table for both experiments side by side, next to the mean predictor, and
draws both into `models/compare.png`. Add an extra's folder to the command
when it is complete. **Read it this way:** on the left, is the new backbone
better on every fold, or only on average? On the right, where did the gap to
the base grow or shrink: the families the base got most wrong, or the others?
Then look at `python scripts/residuals.py models/convnext_tiny_512` and its
residual plot, and check the sentence you wrote in TASK 3.

### Stop 3 (1:12): what did the better backbone fix?

The question is on the slide; hands up. What you need:

* *Lecture 5, residual plots:* one number hides the pattern. Separate bands
  mean a category the model does not know: look at the residuals per
  category.
* *Your TASK 3 table and picture:* per family, the RMSE, the bias (positive:
  predicted too low) and the mean predictor's RMSE. Which families did
  ResNet-18 get most wrong?
* *The question behind it:* is a family's error the network's (a better
  network can learn it) or the label's (no network removes it)?

**2. The submission.** Your best experiment is the folder with the lowest
pooled out-of-fold RMSE in the comparison. Predict the test photographs with
its four fold models (`src.predict` averages them, as in lab 5), check the
file, upload it:

```bash
docker compose run --rm dev bash -c 'python -m src.predict models/convnext_tiny_512/*_fold?_*.pt --out submissions/convnext_tiny_512.csv'
python scripts/check_submission.py submissions/convnext_tiny_512.csv
```

with your best folder's name in place of `convnext_tiny_512`. Upload the file
on the competition page (*Submit Prediction*), the experiment's name and its
out-of-fold RMSE in the description.

**3. The log.** In `EXPERIMENTS.md`, one row per experiment with its four
fold RMSEs and the pooled one, its config and its reason:

* B only: "pretrained ResNet-18, 512 px (lab 6 solution)", on top of the
  reference;
* "ConvNeXt-tiny, 512 px (lecture 6)", on top of ResNet-18 at 512 px, with
  your cost table's numbers as the price;
* mixed precision is no row of its own: the same model, only faster.

A row is a kept step if it lowers the out-of-fold RMSE of the row it builds on.

**4. The final choice.** Before the deadline you select **up to two
submissions** on *My Submissions*; only those count for the private
leaderboard, and the better of the two is your result. The public leaderboard
scores about 30 % of the test pages: every time you picked something because
it scored well there, you used it as a validation set (lecture 1), and its
public number is now optimistic. So: **the first by the out-of-fold RMSE; the
second one that would fail differently** (another network or resolution, not
a near-copy: your TASK 3 table shows which families each one gets wrong);
**never by the public board alone**: within about 0.01 there it is a coin toss
(lab 5).

### Stop 4 (1:22): which two do you select?

The question is on the slide; hands up. What you need:

* *Lecture 1:* a test set you looked at twice is a validation set.
* *Lab 5:* the public board scores a part of the test pages: differences
  within about 0.01 there are a coin toss. Out of fold scores all 1794
  photographs.
* *Kaggle:* you may select two submissions; the better of the two counts on
  the private board.

## Before you leave (1:25)

Commit and push: `src/amp.py`, `src/train.py`, `src/config.py`,
`scripts/backbones.py`, `scripts/residuals.py`, `scripts/amp_gradients.py`,
your configs, `EXPERIMENTS.md`, and the extras' files if you did them.
`models/` and `submissions/` stay out of git, as always.

**Deadline: Friday 11 December 2026, 23:59**, for the Kaggle submissions
(select up to two on *My Submissions*) and for the repository and checkpoints
(`practices/README.md`, sections 5 and 6). A submission made from four fold
models has four checkpoints; your README gives the commands that rebuild it.

## Compute

Measured on a laptop GPU (RTX 3500 Ada, 16 bits = bfloat16), four folds:

| run | laptop GPU |
|---|---|
| the checks; `backbones.py facts`; `residuals.py`; `amp_gradients.py` | seconds (a CPU is enough) |
| `backbones.py cost` | about a minute (a GPU is needed) |
| ResNet-18, 512 px (the base) | about 10 min |
| ConvNeXt-tiny, 512 px (TASK 2c) | about 16 min |
| EfficientNet-B0, 512 px (E3) | under 20 min |
| ConvNeXt-tiny, 768 px (E1) | about 75 min |

On a T4 in float16 (after TASK 1) your cost table's last column is the lower
bound for four folds; the data loading adds to it. If a GPU runs out of
memory: halve `batch_size` and say so in your log.

## Kaggle: two T4s

Use **your lab 6 notebook** (lab 6's README, *Two GPUs for free: Kaggle
notebooks*): the same settings (*GPU T4 x2*, *Internet on*, the secrets) and
cells 1 to 3 unchanged. Before you run it, **push** today's work from your
laptop: TASK 1 and step 1 at least, `scripts/backbones.py` and your config
for TASK 2. Then replace cell 4 with the one below and run cells 1 to 4.

* Cell 4 stops at once if `src/train.py` does not use your `src/amp.py` yet
  (step 1): on the T4, `amp: true` then means float16 with your GradScaler.
  The `sed` line writes a Kaggle copy of each config with 2 data-loading
  workers per run, because two runs share the notebook's few CPU cores.
* It runs TASK 2b's measurement on the T4, then trains the four folds of
  each config in `RUNS`, two at a time, one per GPU, and predicts the test
  photographs with each.
* `RUNS` holds your TASK 2c config. Add `resnet18` in front if your base is
  not trained yet (B3), an extra's config at the end.

```python
%%bash
set -euo pipefail
RUNS="convnext_tiny_512"          # your TASK 2c config; "resnet18 convnext_tiny_512" if the base is missing
[ "$(nvidia-smi -L | wc -l)" -ge 2 ] || { echo "cell 4 needs two GPUs: Accelerator GPU T4 x2"; exit 1; }
grep -q backward_and_step src/train.py || { echo "src/train.py does not use src/amp.py: step 1, push, cell 2"; exit 1; }
python -m src.amp --check
python scripts/backbones.py cost

fold() {   # fold $2 of config $1 on GPU $3, each output line marked
    CUDA_VISIBLE_DEVICES=$3 python -m src.train --fold $2 --config configs/$1_kaggle.yaml \
        --out models/$1 2>&1 | sed -u "s/^/[$1 fold $2] /"
}
pair() {   # two folds of config $1 at the same time, one per GPU; fails if either fails
    fold $1 $2 0 & local a=$!
    fold $1 $3 1 & local b=$!
    local ok=0; wait $a || ok=1; wait $b || ok=1; return $ok
}
mkdir -p /kaggle/working/out
cp models/backbones.png /kaggle/working/out/
for c in $RUNS; do
    sed -e 's/^  num_workers: 4/  num_workers: 2/' configs/$c.yaml > configs/${c}_kaggle.yaml
    pair $c 0 1
    pair $c 2 3
    python scripts/oof.py models/$c
    python -m src.predict models/$c/*_fold?_*.pt --out submissions/$c.csv
    python scripts/check_submission.py submissions/$c.csv
    mkdir -p /kaggle/working/out/$c && cp models/$c/*.csv submissions/$c.csv /kaggle/working/out/$c/
done
```

Run it in the background (*Save Version → Save & Run All*, as in lab 6), so
that you can close the tab. **Afterwards, on your laptop:** download `out/`
from the version's *Output* tab, put each folder's `*_val.csv` files into
`models/<config>/`, and do TASKs 3 and 4 there (a CPU is enough). Upload
`out/<config>/<config>.csv` on the competition page. Mention "Kaggle T4,
float16" in the log row.
