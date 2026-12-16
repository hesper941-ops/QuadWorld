"""Independent CPU protocol checks on the frozen train/validation trajectories."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .baseline_cache import read_json, write_json
from .rssm04 import RSSM, Supervision, VARIANTS, objective
from .sequence03b import Sequences


def check(condition, detail):
    if not condition:
        raise AssertionError(detail)


def audit_data(data, targets):
    result = dict(episodes=len(data.ids), anchors=len(data.labels), off_grid_tails=targets.off_grid_tails)
    dense = targets.mask(slice(None))
    check(not (dense[:, 1:] & ~dense[:, :-1]).any(), "Non-prefix state mask")
    result["valid_per_step"] = dense.sum(0).tolist()
    result["valid_labels_missing_state"] = ((data.y >= 0) & ~data.state_mask).sum(0).tolist()
    result["positive_without_state"] = ((data.y == 1) & ~data.state_mask).sum(0).tolist()
    result["anchors_missing_all_states"] = int((~data.state_mask.any(1)).sum())
    reference = Path("stage03b/formal/class_weights.json")
    if data.split == "train":
        np.testing.assert_array_equal(data.counts, read_json(reference)["counts"])
        np.testing.assert_allclose(data.weights(), read_json(reference)["weights"], rtol=1e-6)
    return result


def exercise(cfg, data, targets):
    # Cover known positives without regression targets and censored negatives.
    missing = torch.where((data.y == 1).any(1) & ~data.state_mask.any(1))[0][:8]
    censored = torch.where((data.y == -1).any(1))[0][:8]
    whole = torch.where(data.state_mask.all(1))[0][:8]
    check(min(len(missing), len(censored), len(whole)) == 8, "Missing cases")
    batch = torch.cat((missing, censored, whole))
    x = data.inputs(batch)
    y, truth, valid = targets.get(batch)
    weights = data.weights()
    report = {}
    for variant in VARIANTS:
        torch.manual_seed(2027)
        model = RSSM(cfg, variant).eval()
        commands, posterior, features = [], [], []
        hooks = [
            model.cell.register_forward_pre_hook(lambda m, args: commands.append(args[0][:, -3:].detach())),
            model.posterior.register_forward_hook(lambda m, args, out: posterior.append(out.shape)),
            model.risk.register_forward_pre_hook(lambda m, args: features.append(args[0].detach())),
        ]
        out = model(x)
        for hook in hooks:
            hook.remove()
        check(len(commands) == 75 and len(posterior) == 25, "Transition count")
        torch.testing.assert_close(torch.stack(commands[25:]), x[:, -1, 42:].expand(50, -1, -1))
        check(out.context.shape == (24, 112) and out.states.shape == (24, 3, 30)
              and out.reconstruction.shape == (24, 25, 30) and out.logits.shape == (24, 3), "Shape")
        check(features[0].shape == (24, 202), "Head feature width")
        expected = torch.zeros_like(out.states) if variant == "history_only" else out.states
        torch.testing.assert_close(features[0][:, 112:], expected.flatten(1))
        # Change all later observations, including actions and commands, in the actual data buffer.
        k = int(whole[0])
        end = int(data.ends[k]) + 1
        original = data.x[end:end+50].clone()
        with torch.no_grad():
            reference = model(data.inputs(slice(k, k+1)))
            try:
                data.x[end:end+50] = original.flip(0)
                changed = model(data.inputs(slice(k, k+1)))
                data.x[end:end+50] = float("nan")
                erased = model(data.inputs(slice(k, k+1)))
            finally:
                data.x[end:end+50] = original
            for left, right, blank in zip(reference, changed, erased):
                torch.testing.assert_close(left, right, atol=0, rtol=0)
                torch.testing.assert_close(left, blank, atol=0, rtol=0)
            torch.testing.assert_close(reference.logits[0], out.logits[16], atol=2e-6, rtol=1e-5)
            previous = model(x.flip(0))
            torch.testing.assert_close(out.logits, previous.logits.flip(0))
            ablated = x.clone()
            ablated[:, :, :42] = 0
            check(not torch.equal(out.context, model(ablated).context), "No historical dependence")
            varied = x.clone()
            varied[:, :, -1] += 1
            check(not torch.equal(out.states, model(varied).states), "Command ignored")

        def losses(values, mask):
            return objective(out, x, y, values, mask, weights, cfg, variant)
        normal = losses(truth, valid)
        nan_targets = truth.masked_fill(~valid[..., None], float("nan"))
        parts = losses(nan_targets, valid)
        torch.testing.assert_close(normal, parts, rtol=0, atol=0)
        empty = losses(torch.full_like(truth, float("nan")), torch.zeros_like(valid))
        check(float(empty["forecast"].detach()) == 0, "Empty regression mask")
        check(torch.isfinite(empty["loss"]), "Empty regression loss nonfinite")
        grad_class, grad_pred = torch.autograd.grad(parts["bce"], (out.logits, out.states),
                                                    allow_unused=True, retain_graph=True)
        check((grad_class[y == -1] == 0).all() and (grad_class[(y == 1) & ~valid] != 0).all(),
              "Lost class gradients or unmasked unknown label")
        check((grad_pred is None) == (variant == "history_only"), "Prediction path mismatch")
        if grad_pred is not None:
            check(grad_pred.abs().sum() > 0, "Prediction path blocked")
        grad_reg, = torch.autograd.grad(parts["forecast"], out.states, retain_graph=True)
        check((grad_reg[~valid] == 0).all() and grad_reg[valid].abs().sum() > 0, "State gradients")
        grad, = torch.autograd.grad(parts["loss"], out.states, retain_graph=True)
        expected_grad = torch.zeros_like(grad) if grad_pred is None else grad_pred
        if variant != "no_future_loss":
            expected_grad = expected_grad + cfg["future_weight"] * grad_reg
        torch.testing.assert_close(grad, expected_grad)
        altered = losses(truth + 20, valid)["loss"]
        check(torch.equal(altered, parts["loss"]) == (variant == "no_future_loss"), "Supervision switch")
        model.train()
        sampled = model(x)
        check(not torch.equal(sampled.context, model(x).context), "Sampling inactive")
        train_loss = objective(sampled, x, y, nan_targets, valid, weights, cfg, variant)["loss"]
        train_loss.backward()
        norms = {}
        for name, module in model.named_children():
            norms[name] = float(sum(p.grad.square().sum() for p in module.parameters()).sqrt())
            check(np.isfinite(norms[name]) and norms[name] > 0, "Gradient failure " + name)
        stress = out._replace(logits=torch.where(y == 1, -1000., 1000.))
        check(torch.isfinite(objective(stress, x, y, nan_targets, valid, weights, cfg, variant)["loss"]),
              "Extreme logits")
        report[variant] = dict(steps=len(commands), posterior_calls=len(posterior), future_mutation_max_diff=0,
                               missing_state_positive_gradients=int(((y == 1) & ~valid).sum()),
                               class_to_prediction_norm=float(grad_pred.norm()) if grad_pred is not None else 0,
                               module_gradient_norms=norms, passed=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg = read_json("configs/stage04.json")
    torch.set_num_threads(cfg["threads"])
    report = {}
    for split in ("train", "validation"):
        data = Sequences(cfg, split, torch.device("cpu"))
        targets = Supervision(data)
        report[split] = audit_data(data, targets)
        if split == "train":
            report["checks"] = exercise(cfg, data, targets)
        print(split, report[split], flush=True)
        del targets, data
    report["passed"] = True
    args.out.parent.mkdir(exist_ok=True, parents=True)
    write_json(args.out, report)
    print(json.dumps(report["checks"]))


if __name__ == "__main__":
    main()
