"""Which rate each update uses under the library's loop order, for the
legacy and intended schedules, at the warmup and decay boundaries."""

import importlib.util
import pathlib

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "research" / "cartridges_cas" / "scripts" / "cas_lr_semantics.py"

PEAK, FLOOR, WARMUP, HORIZON, ALPHA = 0.1, 2e-3, 200, 5000, 0.02


def _load():
    spec = importlib.util.spec_from_file_location("cas_lr_semantics", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _linear(peak, step):
    """The library's LinearWithWarmup.get_lr with the paper settings."""
    if step < WARMUP:
        return FLOOR + (peak - FLOOR) * min(step, WARMUP) / WARMUP
    if step >= HORIZON:
        return peak * ALPHA
    return peak - (peak - peak * ALPHA) * (step - WARMUP) / (HORIZON - WARMUP)


def _get_lr():
    """The real library schedule when it is importable, else the copy."""
    try:
        from cartridges.train import LinearWithWarmup
    except Exception:
        return _linear
    sched = LinearWithWarmup.Config(
        warmup_steps=WARMUP, warmup_min_lr=FLOOR, max_steps=HORIZON, alpha_f=ALPHA
    ).instantiate()
    return sched.get_lr


def _run_library_loop(updates, semantics, start=0, state=None):
    """The library's order: Adam built at the peak; step(); then the
    scheduler's rate for the update just taken. A pre-step hook stands in
    for the trainer's optimizer step and records the rate used."""
    S = _load()
    get_lr = _get_lr()
    p = torch.nn.Parameter(torch.zeros(2))
    opt = torch.optim.SGD([p], lr=PEAK)
    if state is not None:
        opt.load_state_dict(state)
    used = {}
    n = [start]

    def hook(o, args, kwargs):
        if semantics == "intended":
            for g in o.param_groups:
                g["lr"] = S.lr_for_update(get_lr, PEAK, n[0], "intended")
        used[n[0]] = o.param_groups[0]["lr"]

    handle = opt.register_step_pre_hook(hook)
    for step in range(start, start + updates):
        p.grad = torch.ones(2)
        opt.step()
        n[0] += 1
        for g in opt.param_groups:
            g["lr"] = get_lr(PEAK, step)
    handle.remove()
    return used, opt.state_dict()


CHECK = (0, 1, 199, 200, 239)


def test_legacy_loop_matches_the_legacy_formula():
    S = _load()
    get_lr = _get_lr()
    used, _ = _run_library_loop(240, "legacy")
    for n in CHECK:
        assert used[n] == pytest.approx(S.lr_for_update(get_lr, PEAK, n, "legacy"))
    # the recorded defect: update 0 at the peak, update 1 at the floor
    assert used[0] == PEAK and used[1] == pytest.approx(FLOOR)
    assert used[200] == pytest.approx(get_lr(PEAK, 199))


def test_intended_loop_uses_each_updates_own_rate():
    get_lr = _get_lr()
    used, _ = _run_library_loop(240, "intended")
    for n in CHECK:
        assert used[n] == pytest.approx(get_lr(PEAK, n))
    assert used[0] == pytest.approx(FLOOR)
    assert used[1] == pytest.approx(FLOOR + (PEAK - FLOOR) / WARMUP)
    assert used[199] < PEAK and used[200] == pytest.approx(PEAK)
    assert used[239] == pytest.approx(get_lr(PEAK, 239)) and used[239] < PEAK


def test_intended_rates_survive_a_resume():
    whole, _ = _run_library_loop(240, "intended")
    first, state = _run_library_loop(120, "intended")
    # a resumed optimizer restores the rate the library last assigned
    second, _ = _run_library_loop(120, "intended", start=120, state=state)
    assert {**first, **second} == pytest.approx(whole)


def test_unknown_semantics_and_flat_schedule():
    S = _load()
    with pytest.raises(ValueError):
        S.lr_for_update(_linear, PEAK, 0, "shifted")
    with pytest.raises(ValueError):
        S.lr_for_update(_linear, PEAK, -1, "intended")
    assert S.lr_for_update(None, PEAK, 7, "intended") == PEAK
    assert S.SEMANTICS == {"legacy": "library-v1", "intended": "intended-v2"}
