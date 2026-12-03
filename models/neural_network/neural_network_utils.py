"""Model construction, device preparation, and training shared by neural experiments."""

from pathlib import Path

from models import model_utils


def build_mlp_layers(input_dim, hidden_sizes, activation, output_activation,
                     *, activation_factory=model_utils.get_activation):
    from torch import nn

    layers = []
    previous_size = int(input_dim)
    for size in hidden_sizes:
        layer_size = int(size)
        layers.append(nn.Linear(previous_size, layer_size))
        layers.append(activation_factory(activation))
        previous_size = layer_size
    layers.append(nn.Linear(previous_size, 1))
    output = model_utils.get_output_activation(output_activation)
    if output is not None:
        layers.append(output)
    return nn.Sequential(*layers)


def maybe_move_variant_to_device(name, variant, device, preload_to_gpu):
    result = dict(variant)
    array_keys = ("x_train", "y_train", "x_val", "y_val", "x_test", "y_test")

    if device.type == "cuda" and preload_to_gpu:
        import torch

        try:
            tensors = {
                f"{key}_t": torch.as_tensor(variant[key], dtype=torch.float32, device=device)
                for key in array_keys
            }
            result.update(tensors)
            result["on_device"] = True
            print(f"Preloaded {name} tensors to GPU.", flush=True)
            return result
        except RuntimeError as exc:
            print(f"GPU preload failed for {name}; falling back to CPU tensors. Error: {exc}", flush=True)
            torch.cuda.empty_cache()

    for key in array_keys:
        result[f"{key}_t"] = None
    result["on_device"] = False
    return result


def maybe_preload_variants_to_device(data_variants, device, preload_to_gpu):
    return {
        name: maybe_move_variant_to_device(name, variant, device, preload_to_gpu)
        for name, variant in data_variants.items()
    }


def train_cached_model(
    *,
    x_train,
    y_train,
    x_val,
    y_val,
    x_train_t,
    y_train_t,
    x_val_t,
    y_val_t,
    hidden_layer_sizes,
    activation_name,
    loss_name,
    output_activation_name,
    learning_rate,
    weight_decay,
    max_epochs,
    batch_size,
    eval_batch_size,
    patience,
    device,
    use_amp,
    seed,
    compile_model=False,
    model_factory,
    set_seed,
    make_optimizer,
    pin_best_state_to_cpu,
):
    import copy
    import torch
    set_seed(seed)

    model = model_factory(
        input_dim=int(x_train.shape[1]),
        hidden_sizes=hidden_layer_sizes,
        activation=activation_name,
        output_activation=output_activation_name,
    ).to(device)

    if compile_model and device.type == "cuda" and hasattr(torch, "compile"):
        try:
            model = torch.compile(model)  # type: ignore[assignment]
        except Exception as exc:
            print(f"torch.compile unavailable for this model; continuing without compile. Error: {exc}", flush=True)

    optimizer = make_optimizer(model, learning_rate=learning_rate, weight_decay=weight_decay, device=device)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(use_amp and device.type == "cuda"))
    autocast_enabled = bool(use_amp and device.type == "cuda")

    if x_train_t is None or y_train_t is None:
        x_train_t = torch.as_tensor(x_train, dtype=torch.float32, device=device)
        y_train_t = torch.as_tensor(y_train, dtype=torch.float32, device=device)
    if x_val_t is None or y_val_t is None:
        x_val_t = torch.as_tensor(x_val, dtype=torch.float32, device=device)
        y_val_t = torch.as_tensor(y_val, dtype=torch.float32, device=device)

    n_train = int(x_train_t.shape[0])
    effective_batch_size = min(int(batch_size), n_train)
    use_full_batch = effective_batch_size >= n_train

    best_val_loss = float("inf")
    best_state = None
    best_epoch = -1
    no_improve = 0
    history = []

    for epoch in range(int(max_epochs)):
        model.train()
        train_loss_sum = 0.0
        train_count = 0

        if use_full_batch:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=autocast_enabled):
                preds = model(x_train_t)
                loss = model_utils.compute_loss(loss_name, preds, y_train_t)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss_sum = float(loss.detach().item()) * n_train
            train_count = n_train
        else:
            perm = torch.randperm(n_train, device=device)
            for start in range(0, n_train, effective_batch_size):
                idx = perm[start:start + effective_batch_size]
                xb = x_train_t.index_select(0, idx)
                yb = y_train_t.index_select(0, idx)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", enabled=autocast_enabled):
                    preds = model(xb)
                    loss = model_utils.compute_loss(loss_name, preds, yb)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                batch_n = int(yb.shape[0])
                train_loss_sum += float(loss.detach().item()) * batch_n
                train_count += batch_n

        model.eval()
        with torch.amp.autocast(device_type="cuda", enabled=autocast_enabled):
            val_preds = model_utils._batch_forward_predict(
                model,
                x_val_t,
                batch_size=eval_batch_size,
                autocast_enabled=autocast_enabled,
            )
            val_loss = model_utils.compute_loss(loss_name, val_preds, y_val_t)

        train_epoch_loss = train_loss_sum / max(train_count, 1)
        val_epoch_loss = float(val_loss.detach().item())

        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_epoch_loss,
                "val_loss": val_epoch_loss,
            }
        )

        if val_epoch_loss < best_val_loss - 1e-10:
            best_val_loss = val_epoch_loss
            best_epoch = epoch + 1
            if pin_best_state_to_cpu:
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= int(patience):
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    artifacts = {
        "history": history,
        "best_val_loss": float(best_val_loss),
        "best_epoch": int(best_epoch),
        "epochs_ran": len(history),
    }
    return model, artifacts


def train_loader_model(
    *,
    x_train,
    y_train,
    x_val,
    y_val,
    hidden_layer_sizes,
    activation_name,
    loss_name,
    output_activation_name,
    learning_rate,
    weight_decay,
    max_epochs,
    batch_size,
    patience,
    device,
    use_amp,
    seed,
    model_factory,
    set_seed,
    num_workers,
):
    import copy
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    set_seed(seed)

    model = model_factory(
        input_dim=int(x_train.shape[1]),
        hidden_sizes=hidden_layer_sizes,
        activation=activation_name,
        output_activation=output_activation_name,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(learning_rate),
        weight_decay=float(weight_decay),
    )

    scaler = torch.amp.GradScaler("cuda", enabled=bool(use_amp and device.type == "cuda"))
    autocast_enabled = bool(use_amp and device.type == "cuda")

    train_ds = TensorDataset(
        torch.as_tensor(x_train, dtype=torch.float32),
        torch.as_tensor(y_train, dtype=torch.float32),
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=int(batch_size),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    x_val_t = torch.as_tensor(x_val, dtype=torch.float32, device=device)
    y_val_t = torch.as_tensor(y_val, dtype=torch.float32, device=device)

    best_val_loss = float("inf")
    best_state = None
    best_epoch = -1
    no_improve = 0
    history = []

    for epoch in range(int(max_epochs)):
        model.train()
        train_loss_sum = 0.0
        train_count = 0

        for xb_cpu, yb_cpu in train_loader:
            xb = xb_cpu.to(device, non_blocking=True)
            yb = yb_cpu.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=autocast_enabled):
                preds = model(xb)
                loss = model_utils.compute_loss(loss_name, preds, yb)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            batch_n = int(yb.shape[0])
            train_loss_sum += float(loss.detach().item()) * batch_n
            train_count += batch_n

        model.eval()
        with torch.amp.autocast(device_type="cuda", enabled=autocast_enabled):
            val_preds = model(x_val_t)
            val_loss = model_utils.compute_loss(loss_name, val_preds, y_val_t)

        train_epoch_loss = train_loss_sum / max(train_count, 1)
        val_epoch_loss = float(val_loss.detach().item())

        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_epoch_loss,
                "val_loss": val_epoch_loss,
            }
        )

        if val_epoch_loss < best_val_loss - 1e-10:
            best_val_loss = val_epoch_loss
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= int(patience):
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    artifacts = {
        "history": history,
        "best_val_loss": float(best_val_loss),
        "best_epoch": int(best_epoch),
        "epochs_ran": len(history),
    }
    return model, artifacts


def plot_sklearn_loss_curve(model, title_prefix, output_dir):
    import matplotlib.pyplot as plt
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    estimator = model.regressor_.named_steps["model"]
    loss_curve = getattr(estimator, "loss_curve_", None)
    if not loss_curve:
        return

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(range(1, len(loss_curve) + 1), loss_curve)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Training loss")
    ax.set_title(f"{title_prefix}: loss curve")
    fig.tight_layout()
    fig.savefig(output_dir / f"{title_prefix}_loss_curve.png", dpi=150)
    plt.close(fig)


def plot_training_history(history, output_path, title):
    import matplotlib.pyplot as plt
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history["epoch"], history["train_loss"], label="train_loss")
    ax.plot(history["epoch"], history["es_loss"], label="early_stop_loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Scaled MSE")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

