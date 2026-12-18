"""The premeal window × forecaster comparison and the meal association checks."""

import os

import numpy as np

from experiments.meal_data import LONG, SHORT

WIDTHS_AND_RATES = (
    (16, .001), (16, .003), (24, .001), (24, .003), (32, .001), (32, .003),
)
RIDGE_ALPHAS = (.01, .1, 1., 10., 100., 1000.)
EPOCHS = 16
SEED = 20261202


def prepare_arrays(records):
    return (
        np.asarray([x.person for x in records]),
        np.asarray([x.history for x in records], dtype=float).reshape(-1, LONG),
        np.asarray([x.area for x in records], dtype=float),
        np.asarray([x.nutrients for x in records], dtype=float).reshape(-1, 4),
        np.asarray([x.clock_hour for x in records], dtype=float),
        np.asarray([x.partition for x in records]),
    )


def but_test_folds(people):
    """Five balanced participant groups with the study's scalar sort for ties."""
    _, membership, counts = np.unique(people, return_inverse=True, return_counts=True)
    # Numeric quicksort can permute tied counts differently across CPU models.
    order = np.argsort(counts.astype(object), kind="quicksort")[::-1]
    size = np.zeros(5, dtype=int)
    fold = np.empty(len(counts), dtype=int)
    for group in order:
        index = size.argmin()
        fold[group] = index
        size[index] += counts[group]
    return fold[membership]


def folds(people, partitions, dataset):
    if dataset == "hpp":
        split = [
            (np.flatnonzero(partitions == "train"), np.flatnonzero(partitions == "validation"),
             np.flatnonzero(partitions == "test")),
        ]
    else:
        from sklearn.model_selection import GroupShuffleSplit

        split = []
        fold = but_test_folds(people)
        for index in range(5):
            available = np.flatnonzero(fold != index)
            test = np.flatnonzero(fold == index)
            validator = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED + index)
            train, validation = next(validator.split(available, groups=people[available]))
            split.append((available[train], available[validation], test))
    for train, validation, test in split:
        teams = [set(people[part]) for part in (train, validation, test)]
        if any(not group for group in teams) or any(
            teams[a] & teams[b] for a, b in ((0, 1), (0, 2), (1, 2))
        ):
            raise ValueError("Empty or overlapping participant split.")
    return split


def fit_ridge(values, area, train, validation, test):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    scale = StandardScaler().fit(values[train])
    train_x, valid_x, test_x = (scale.transform(values[part]) for part in (train, validation, test))
    candidates = []
    for alpha in RIDGE_ALPHAS:
        model = Ridge(alpha=alpha).fit(train_x, area[train])
        criterion = np.mean((model.predict(valid_x) - area[validation]) ** 2)
        candidates.append((float(criterion), alpha, model))
    best_loss, alpha, best = min(candidates, key=lambda result: (result[0], result[1]))
    return best.predict(test_x), {"alpha": alpha, "validation_mse": best_loss}


def build_tcn(torch, width):
    from torch import nn
    from torch.nn import functional as F

    class Residual(nn.Module):
        def __init__(self, dilation):
            super().__init__()
            self.left_pad = 2 * dilation
            self.conv = nn.Conv1d(width, width, kernel_size=3, dilation=dilation)

        def forward(self, stream):
            return stream + F.gelu(self.conv(F.pad(stream, (self.left_pad, 0))))

    class Forecaster(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Conv1d(1, width, kernel_size=1)
            self.stream = nn.Sequential(*(Residual(dilation) for dilation in (1, 2, 4, 8, 16, 32)))
            self.readout = nn.Sequential(
                nn.LayerNorm(width * 2), nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, 1),
            )

        def forward(self, sequence):
            hidden = self.stream(self.stem(sequence[:, None, :]))
            summary = torch.cat((hidden[:, :, -1], hidden.mean(dim=2)), dim=1)
            return self.readout(summary).squeeze(1)

    return Forecaster()


def fit_tcn(values, area, train, validation, test, device):
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("Requested CUDA device is unavailable.")
    input_mean = values[train].mean()
    input_scale = max(values[train].std(), 1e-6)
    output_mean = area[train].mean()
    output_scale = max(area[train].std(), 1e-6)
    x = torch.as_tensor((values - input_mean) / input_scale, dtype=torch.float32)
    target = torch.as_tensor((area - output_mean) / output_scale, dtype=torch.float32)

    def predict(model, part):
        model.eval()
        with torch.no_grad():
            return np.concatenate([
                model(x[index].to(device)).cpu().numpy()
                for index in np.array_split(part, max(1, (len(part) + 2047) // 2048))
            ]) * output_scale + output_mean

    winners = []
    for width, rate in WIDTHS_AND_RATES:
        torch.manual_seed(SEED)
        generator = torch.Generator().manual_seed(SEED)
        model = build_tcn(torch, width).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.01)
        for _ in range(EPOCHS):
            model.train()
            shuffled = train[torch.randperm(len(train), generator=generator).numpy()]
            for part in np.array_split(shuffled, max(1, (len(shuffled) + 511) // 512)):
                optimizer.zero_grad(set_to_none=True)
                prediction = model(x[part].to(device))
                loss = torch.nn.functional.mse_loss(prediction, target[part].to(device))
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite training loss.")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
        estimated = predict(model, validation)
        criterion = float(np.mean((estimated - area[validation]) ** 2))
        winners.append((criterion, width, rate, model))
    best_loss, width, rate, chosen = min(winners, key=lambda result: result[:3])
    return predict(chosen, test), {"width": width, "learning_rate": rate,
                                   "validation_mse": best_loss}


def forecast(people, histories, area, partitions, dataset, device, draws, reference):
    import torch

    threads = 2 if dataset == "but" else 8
    torch.set_num_threads(min(threads, int(os.getenv("NSLOTS", str(threads)))))
    plan = folds(people, partitions, dataset)
    contrasts = {
        "duration_ridge": {"long_ridge": 1, "short_ridge": -1},
        "duration_tcn": {"long_tcn": 1, "short_tcn": -1},
        "duration_by_method": {"long_tcn": 1, "short_tcn": -1, "long_ridge": -1, "short_ridge": 1},
        "tcn_over_ridge_short": {"short_tcn": 1, "short_ridge": -1},
        "tcn_over_ridge_long": {"long_tcn": 1, "long_ridge": -1},
    }
    scores, validation_settings = {}, {}
    target_scope = np.concatenate([test for _, _, test in plan])
    if len(target_scope) != len(set(target_scope)):
        raise ValueError("Scored events repeat across test folds.")
    for name, width in (("short", SHORT), ("long", LONG)):
        inputs = histories[:, -width:]
        for method, fit in (("ridge", fit_ridge), ("tcn", fit_tcn)):
            estimates = []
            tuning = []
            for train, validation, test in plan:
                if method == "ridge":
                    predictions, settings = fit(inputs, area, train, validation, test)
                else:
                    predictions, settings = fit(inputs, area, train, validation, test, device)
                if not np.isfinite(predictions).all():
                    raise ValueError("Non-finite held-out forecast.")
                estimates.append(predictions)
                tuning.append(settings)
            scores[f"{name}_{method}"] = np.concatenate(estimates)
            validation_settings[f"{name}_{method}"] = tuning
    result = reference.paired_metrics(
        people[target_scope], area[target_scope], scores, draws, contrasts,
    )
    return {
        "test_people": len(np.unique(people[target_scope])),
        "test_events": len(target_scope),
        "split_people": [
            {name: len(np.unique(people[part]))
             for name, part in zip(("train", "validation", "test"), fold)}
            for fold in plan
        ],
        "validation_settings": validation_settings,
        **result,
    }


def summaries(history):
    time = np.arange(history.shape[1], dtype=float)
    time -= time.mean()
    return np.column_stack([
        history[:, -1], history.mean(axis=1), history.std(axis=1),
        history @ time / np.square(time).sum(),
    ])


def design_information(history, nutrients, hour):
    _, carbohydrate, protein, fat = nutrients.T
    clock = hour * (2 * np.pi / 24)
    short = np.column_stack([
        carbohydrate / 10, (4*carbohydrate + 4*protein + 9*fat) / 100, protein / 10,
        np.sin(clock), np.cos(clock), summaries(history[:, -SHORT:]),
    ])
    long = np.column_stack([short, summaries(history[:, :-SHORT])])
    return short, long


def cluster_terms(people, features, target, within):
    groups, membership = np.unique(people, return_inverse=True)
    columns = features.shape[1] if within else features.shape[1] + 1
    gram = np.empty((len(groups), columns, columns))
    cross = np.empty((len(groups), columns))
    order = np.argsort(membership, kind="stable")
    boundaries = np.cumsum(np.bincount(membership))[:-1]
    for index, part in enumerate(np.split(order, boundaries)):
        x, y = features[part], target[part]
        if within:
            x, y = x - x.mean(axis=0), y - y.mean()
            gram[index], cross[index] = x.T @ x / len(part), x.T @ y / len(part)
        else:
            x, y = np.r_[1., x.mean(axis=0)], y.mean()
            gram[index], cross[index] = np.outer(x, x), x * y
    return gram, cross


def coefficient(gram, cross, index):
    square = np.sqrt(np.abs(np.diag(gram)))
    if not (square > 0).all():
        return None
    whitened = gram / np.outer(square, square)
    adjusted = cross / square
    coefficients, _, rank, _ = np.linalg.lstsq(whitened, adjusted, rcond=1e-10)
    return float(coefficients[index] / square[index]) if rank == len(square) else None


def associations(people, histories, area, nutrients, hours, draws, minimum):
    repeated = eligible_associations(people, nutrients)
    selected = np.isin(people, repeated)
    if len(repeated) < minimum:
        return {"status": "insufficient_people_with_repeat_and_nutrient_variation",
                "eligible_people": len(repeated), "events": int(selected.sum())}
    people, area = people[selected], area[selected]
    features = design_information(histories[selected], nutrients[selected], hours[selected])
    output = {}
    statuses = []
    for scope, within in (("within_person", True), ("between_people", False)):
        terms = [cluster_terms(people, info, area, within) for info in features]
        index = 0 if within else 1
        point = [coefficient(a.sum(axis=0), b.sum(axis=0), index) for a, b in terms]
        if any(value is None for value in point):
            statuses.append("singular_association_model")
            output[scope] = {"status": statuses[-1]}
            continue
        rng = np.random.default_rng(SEED)
        samples = []
        for _ in range(draws):
            chosen = rng.integers(len(repeated), size=len(repeated))
            estimates = [coefficient(a[chosen].sum(axis=0), b[chosen].sum(axis=0), index) for a, b in terms]
            if not any(value is None for value in estimates) and np.isfinite(estimates).all():
                samples.append((*estimates, estimates[1] - estimates[0]))
        if len(samples) < .95 * draws:
            statuses.append("insufficient_bootstrap_variation")
            output[scope] = {"status": statuses[-1], "draws": len(samples)}
            continue
        statuses.append("scored")
        bounds = np.quantile(samples, [.005, .995], axis=0).T
        output[scope] = {
            "status": "scored", "valid_draws": len(samples),
            **{label: {"coefficient": effect, "ci99": error.tolist()}
               for label, effect, error in zip(
                   ("short_adjustment", "long_adjustment", "long_minus_short"),
                   (*point, point[1] - point[0]), bounds)},
        }
    return {"status": "scored" if all(result == "scored" for result in statuses) else "partial",
            "eligible_people": len(repeated), "events": int(selected.sum()), "contrasts": output}


def eligible_associations(people, nutrients):
    unique, indices = np.unique(people, return_inverse=True)
    if not len(unique):
        return unique
    order = np.argsort(indices, kind="stable")
    blocks = np.split(order, np.cumsum(np.bincount(indices))[:-1])
    return unique[[len(event) >= 2 and np.ptp(nutrients[event, 1]) > 0 for event in blocks]]
