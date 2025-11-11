# import argparse
# import yaml
import numpy as np
import os
import torch
import time
import math
import json
from pathlib import Path
from ScgVAE.ScgVAE import ScgVAE
from args import arguments

args = arguments()
device = torch.device("cuda:{}".format(args.gpu)) if torch.cuda.is_available() else torch.device("cpu")

import random, numpy as np, torch
def fix_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
fix_seed(args.seed)

class EarlyStopping:
    """
    The monitored metric 'value' is the smaller-the-better (e.g., val_loss).
    Only when value < best - min_delta is it considered an "improvement".
    Here min_delta is set to 1e-4, i.e., improvements are judged at 4 decimal places.
    """
    def __init__(self, patience: int, min_delta: float = 1e-4, eps: float = 1e-12):
        self.patience = patience
        self.min_delta = float(min_delta)
        self.eps = float(eps)      # prevent floating-point boundary errors
        self.best = None
        self.num_bad = 0
        self.should_stop = False

    def step(self, value: float) -> bool:
        # Ignore NaN/Inf
        if value is None or not (value == value) or value == float("inf") or value == float("-inf"):
            self.num_bad += 1
            if self.num_bad >= self.patience:
                self.should_stop = True
            return False

        if self.best is None or (value + self.eps) < (self.best - self.min_delta):
            self.best = float(value)
            self.num_bad = 0
            return True  # improved
        else:
            self.num_bad += 1
            if self.num_bad >= self.patience:
                self.should_stop = True
            return False  # not improved

def build_ckpt_paths(dataset_name: str, horizon: int, root: str = "./checkpoints"):
    Path(root).mkdir(parents=True, exist_ok=True)
    stem = f"{dataset_name}_H{horizon}_best"
    ckpt_path = os.path.join(root, f"{stem}.pt")
    meta_path = os.path.join(root, f"{stem}.json")
    return ckpt_path, meta_path


def maybe_load_existing_best(meta_path: str):
    """
    If metadata for a previously best model (containing best_metric) exists,
    load it to avoid repeated saving. Returns best_metric or None.
    """
    try:
        if os.path.exists(meta_path):
            with open(meta_path, "r") as f:
                meta = json.load(f)
            return float(meta.get("best_metric", None))
    except Exception:
        pass
    return None


def save_best_checkpoint(ckpt_path: str, meta_path: str, *,
                         model, optimizer, scheduler,
                         loss_balancer=None, best_metric: float, extra_args: dict = None):
    state = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "best_metric": best_metric,
        "extra_args": extra_args or {},
    }
    if loss_balancer is not None:
        state["loss_balancer_state_dict"] = loss_balancer.state_dict()

    torch.save(state, ckpt_path)
    with open(meta_path, "w") as f:
        json.dump({"best_metric": best_metric}, f)
    print(f"[checkpoint] saved best to: {ckpt_path}  (best_metric={best_metric:.6f})")


def load_checkpoint(ckpt_path: str, *, model, optimizer=None, scheduler=None,
                    loss_balancer=None, map_location="cpu"):
    state = torch.load(ckpt_path, map_location=map_location)
    model.load_state_dict(state["model_state_dict"])
    if optimizer is not None and state.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(state["optimizer_state_dict"])
    if scheduler is not None and state.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(state["scheduler_state_dict"])
    if loss_balancer is not None and state.get("loss_balancer_state_dict") is not None:
        loss_balancer.load_state_dict(state["loss_balancer_state_dict"])
    return state

class LossBalancer(torch.nn.Module):
    """
    Homoscedastic Uncertainty Weighting (recommended):
      L = (1/(2σ_lane^2)) * L_lane + (1/(2σ_road^2)) * L_road + log σ_lane + log σ_road
    We treat s = log σ as learnable parameters so that training can automatically learn branch weights.
    """
    def __init__(self, init_log_sigma_lane: float = 0.0, init_log_sigma_road: float = 0.0):
        super().__init__()
        self.log_sigma_lane = torch.nn.Parameter(torch.tensor(init_log_sigma_lane))
        self.log_sigma_road = torch.nn.Parameter(torch.tensor(init_log_sigma_road))

    def forward(self, loss_lane: torch.Tensor, loss_road: torch.Tensor) -> torch.Tensor:
        s_l, s_r = self.log_sigma_lane, self.log_sigma_road
        inv_var_lane = torch.exp(-2.0 * s_l)
        inv_var_road = torch.exp(-2.0 * s_r)
        # 0.5 * (L/σ^2) + log σ
        balanced = 0.5 * (inv_var_lane * loss_lane + inv_var_road * loss_road) + (s_l + s_r)
        return balanced

    @torch.no_grad()
    def current_weights_soft(self):
        """
        Visualize the current "soft weights" (for logging only): w ∝ 1/σ^2, then normalized.
        """
        s_l, s_r = float(self.log_sigma_lane), float(self.log_sigma_road)
        wl = math.exp(-2.0 * s_l)
        wr = math.exp(-2.0 * s_r)
        s = wl + wr
        return wl / s, wr / s

def count_parameters(model):
    """Count trainable model parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

class DataLoader (object):
    def __init__(self, xs, ys, batch_size, pad_with_last_sample=True, shuffle=False):
        """

        :param xs:
        :param ys:
        :param batch_size:
        :param pad_with_last_sample: pad with the last sample to make number of samples divisible to batch_size.
        """
        self.batch_size = batch_size
        self.current_ind = 0
        print (len (xs), batch_size)
        if pad_with_last_sample:
            num_padding = (batch_size - (len (xs) % batch_size)) % batch_size
            x_padding = np.repeat (xs[-1:], num_padding, axis=0)
            y_padding = np.repeat (ys[-1:], num_padding, axis=0)
            xs = np.concatenate ([xs, x_padding], axis=0)
            ys = np.concatenate ([ys, y_padding], axis=0)
        self.size = len (xs)
        self.num_batch = int (self.size // self.batch_size)
        if shuffle:
            permutation = np.random.permutation (self.size)
            xs, ys = xs[permutation], ys[permutation]
        self.xs = xs
        self.ys = ys

    def get_iterator(self):
        self.current_ind = 0

        def _wrapper():
            while self.current_ind < self.num_batch:
                start_ind = self.batch_size * self.current_ind
                end_ind = min (self.size, self.batch_size * (self.current_ind + 1))
                x_i = self.xs[start_ind: end_ind, ...]
                y_i = self.ys[start_ind: end_ind, ...]
                yield (x_i, y_i)
                self.current_ind += 1

        return _wrapper ()


class StandardScaler:
    """
    Standard the input
    """

    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return (data * self.std) + self.mean


def load_dataset(dataset_dir, batch_size,horizon):
    data = {}
    for category in ['train', 'val', 'test']:
        cat_data = np.load(os.path.join(dataset_dir, category + '.npz'))
        data['x_' + category] = cat_data['x']
        data['y_' + category] = cat_data['y']
        data['y_' + category] = data['y_' + category][:,0:int(horizon),:,:]

    scaler = StandardScaler(mean=data['x_train'][..., 0].mean(), std=data['x_train'][..., 0].std())
    # Data format
    for category in ['train', 'val', 'test']:
        data['x_' + category][..., 0] = scaler.transform(data['x_' + category][..., 0])
        data['y_' + category][..., 0] = scaler.transform(data['y_' + category][..., 0])
    data['train_loader'] = DataLoader(data['x_train'], data['y_train'], batch_size, shuffle=True)
    data['val_loader'] = DataLoader(data['x_val'], data['y_val'], batch_size, shuffle=False)
    data['test_loader'] = DataLoader(data['x_test'], data['y_test'], batch_size, shuffle=False)
    data['scaler'] = scaler

    return data


def get_x_y(x, y):
    """
    :param x: shape (batch_size, seq_len, num_sensor, input_dim)
    :param y: shape (batch_size, horizon, num_sensor, input_dim)
    :returns x shape (seq_len, batch_size, num_sensor, input_dim)
             y shape (horizon, batch_size, num_sensor, input_dim)
    """
    x = torch.from_numpy (x).float ()
    y = torch.from_numpy (y).float ()
    # print ("X: {}".format (x.size ()))
    # print ("y: {}".format (y.size ()))
    x = x.permute (1, 0, 2, 3)
    y = y.permute (1, 0, 2, 3)
    return x, y


def get_x_y_in_correct_dims(x, y,type):
    """
    :param x: shape (seq_len, batch_size, num_sensor, input_dim)
    :param y: shape (horizon, batch_size, num_sensor, input_dim)
    :return: x: shape (seq_len, batch_size, num_sensor * input_dim)
            y: shape (horizon, batch_size, num_sensor * output_dim)
    """
    if type == 'lane':
        batch_size = x.size (1)
        x = x.view (args.seq_len, args.batch_size, args.lane_num_nodes, args.input_dim)
        y = y[..., :args.output_dim].view (args.horizon, batch_size,
                                           y.size (2), args.output_dim)
    else:
        batch_size = x.size (1)
        x = x.view (args.seq_len, args.batch_size, args.road_num_nodes, args.input_dim)
        y = y[..., :args.output_dim].view (args.horizon, batch_size,
                                           y.size (2), args.output_dim)

    return x, y


def prepare_data(x, y,type):
    x, y = get_x_y (x, y)
    x, y = get_x_y_in_correct_dims (x, y,type)
    return x.to (device), y.to (device)


def compute_loss(y_true, y_predicted, scaler, loss_type: str = "mae", huber_delta: float = 1.0):
    """
    Compute loss for a single branch (lane or road), and de-standardize with its corresponding scaler.
    - y_true, y_predicted: both shaped [B, N, H] (consistent with your current code)
    - scaler: StandardScaler (use standard_scaler_lane for lane; standard_scaler_road for road)
    - loss_type: "mae" | "mse" | "huber" (default "mae"; keep unchanged for now)
    """
    # Inverse normalization back to original units
    y_true = scaler.inverse_transform(y_true)
    y_predicted = scaler.inverse_transform(y_predicted)

    # Optional: more robust Huber (not enabled by default; keep behavior unchanged)
    if loss_type == "mse":
        base = (y_predicted - y_true) ** 2
    elif loss_type == "huber":
        diff = y_predicted - y_true
        absd = diff.abs()
        quad = torch.clamp(absd, max=huber_delta)
        base = 0.5 * quad.pow(2) + huber_delta * (absd - quad)
    else:  # "mae"
        base = (y_predicted - y_true).abs()

    # Original mask logic
    mask = (y_true != 0).float()
    # Avoid division by zero when mask is all zeros
    denom = mask.mean().clamp(min=1e-6)
    mask = mask / denom
    base = base * mask
    base[base != base] = 0  # handle NaN
    return base.mean()


def mask_and_fillna(loss, mask):
    loss = loss * mask
    loss = torch.where (torch.isnan (loss), torch.zeros_like (loss), loss)
    return torch.mean (loss)


def calc_metrics(preds, labels, null_val=0.):
    preds = torch.from_numpy (preds)
    labels = torch.from_numpy (labels)
    if np.isnan (null_val):
        mask = ~torch.isnan (labels)
    else:
        mask = (labels != null_val)
    mask = mask.float ()
    mask /= torch.mean (mask)
    mask = torch.where (torch.isnan (mask), torch.zeros_like (mask), mask)
    mse = (preds - labels) ** 2
    mae = torch.abs (preds - labels)
    mape = mae / labels
    mae, mape, mse = [mask_and_fillna (l, mask) for l in [mae, mape, mse]]

    rmse = torch.sqrt (mse)
    return mae, mape, rmse


def evaluate(model, dataset='val', batches_seen=0):
    """
    Computes mean L1Loss
    :return: mean L1Loss
    """
    with torch.no_grad ():
        model = model.eval ()

        val_iterator = data_lane['{}_loader'.format (dataset)].get_iterator ()
        val_iterator_road = data_road['{}_loader'.format (dataset)].get_iterator ()
        losses = []

        y_truths = []
        y_truths_road = []
        y_preds = []
        y_preds_road = []

        for _, ((x, y), (x_road, y_road)) in enumerate (zip (val_iterator, val_iterator_road)):
            x, y = prepare_data (x, y,'lane')
            x_road, y_road = prepare_data (x_road, y_road,'road') # H,B,N,D
            x = x.unsqueeze (4).permute (1, 0, 3, 2, 4)
            x_road = x_road.unsqueeze (4).permute (1, 0, 3, 2, 4)
            y = y.squeeze (3).permute (1, 2, 0)
            y_road = y_road.squeeze (3).permute (1, 2, 0)
            if args.isNoise:
                x = add_noise(x,args.Noise_ratio)
            if args.isMissing:
                x = set_na_randomly(x,args.Missing_ratio)
            output_road,output = model (x_road,x)
            loss = compute_loss(y, output, standard_scaler_lane)
            losses.append (loss.item ())
            y_truths.append (y.cpu ())
            y_preds.append (output.cpu ())
            y_truths_road.append (y_road.cpu ())
            y_preds_road.append (output_road.cpu ())

        mean_loss = np.mean (losses)
        y_preds = np.concatenate (y_preds, axis=1)
        y_truths = np.concatenate (y_truths, axis=1)  # concatenate on batch dimension
        y_preds_road = np.concatenate (y_preds_road, axis=1)
        y_truths_road = np.concatenate (y_truths_road, axis=1)  # concatenate on batch dimension

        y_truths_scaled = []
        y_preds_scaled = []
        y_truths_scaled_road = []
        y_preds_scaled_road = []

        for t in range (y_preds.shape[0]):
            y_truth = standard_scaler_lane.inverse_transform (y_truths[t])
            y_pred = standard_scaler_lane.inverse_transform (y_preds[t])
            y_truths_scaled.append (y_truth)
            y_preds_scaled.append (y_pred)

        for t in range (y_preds_road.shape[0]):
            y_truth_road = standard_scaler_road.inverse_transform (y_truths_road[t])
            y_pred_road = standard_scaler_road.inverse_transform (y_preds_road[t])
            y_truths_scaled_road.append (y_truth_road)
            y_preds_scaled_road.append (y_pred_road)

        y_preds_scaled = np.array (y_preds_scaled)
        y_truths_scaled = np.array (y_truths_scaled)
        y_preds_scaled_road = np.array (y_preds_scaled_road)
        y_truths_scaled_road = np.array (y_truths_scaled_road)
        mae, mape, rmse = calc_metrics (y_preds_scaled, y_truths_scaled, null_val=0.0)
        mae_road, mape_road, rmse_road = calc_metrics (y_preds_scaled_road, y_truths_scaled_road, null_val=0.0)
        print ('lane  mae:', mae.item (), 'mape:', mape.item (), 'rmse:', rmse.item ())
        print ('road  mae:', mae_road.item (), 'mape:', mape_road.item (), 'rmse:', rmse_road.item ())
        return mean_loss, {'prediction': y_preds_scaled, 'truth': y_truths_scaled}


def set_na_randomly(tensor, k):
    """
    Randomly set elements to NA along the seq_len dimension of a PyTorch tensor.

    :param tensor: Input PyTorch tensor with shape (batch_size, seq_len, input_dim, num_node, out_dim)
    :param k: Ratio that specifies the proportion of elements along seq_len to set to NA
    """
    # Determine how many elements to set to NA for each batch and node dimension
    seq_len = tensor.shape[1]
    num_to_select = int (seq_len * k)

    # Iterate over batch_size, input_dim, num_node, and out_dim dimensions
    for i in range (tensor.shape[0]):  # batch_size dimension
        for j in range (tensor.shape[2]):  # input_dim dimension
            for m in range (tensor.shape[3]):  # num_node dimension
                for n in range (tensor.shape[4]):  # out_dim dimension
                    # Randomly select indices
                    indices = torch.randperm (seq_len)[:num_to_select]
                    # Set to torch.nan
                    tensor[i, indices, j, m, n] = 1
    return tensor


def add_noise(tensor, k, noise_type='uniform', mean=15, std=10, low=-15, high=15):
    """
    Add noise along the seq_len dimension of a PyTorch tensor.

    :param tensor: Input PyTorch tensor with shape (batch_size, seq_len, input_dim, num_node, out_dim)
    :param k: Noise ratio, determining the proportion along seq_len to which noise is added
    :param noise_type: Noise type, supports 'gaussian' and 'uniform'
    :param mean: Mean of Gaussian noise
    :param std: Std of Gaussian noise
    :param low: Min value of uniform noise
    :param high: Max value of uniform noise
    """
    seq_len = tensor.shape[1]
    num_to_select = int (seq_len * k)

    # Create the noise tensor
    if noise_type == 'gaussian':
        noise = torch.randn (tensor.shape) * std + mean
        noise = noise.cuda(args.gpu)
    elif noise_type == 'uniform':
        noise = (high - low) * torch.rand (tensor.shape) + low
        noise = noise.cuda(args.gpu)
    else:
        raise ValueError ("Unsupported noise type. Choose 'gaussian' or 'uniform'.")

    # Randomly select indices to add noise
    for i in range (tensor.shape[0]):  # batch_size
        for j in range (tensor.shape[2]):  # input_dim
            for m in range (tensor.shape[3]):  # num_node
                for n in range (tensor.shape[4]):  # out_dim
                    indices = torch.randperm (seq_len)[:num_to_select].cuda(args.gpu)
                    tensor[i, indices, j, m, n] += noise[i, indices, j, m, n]

    return tensor



if __name__ == '__main__':

    if args.dataset_name == "PEMSF":
        data_lane = load_dataset('./Datasets/PEMS_lane43', args.batch_size, args.horizon)
        data_road = load_dataset('./Datasets/PeMS_Road_43', args.batch_size, args.horizon )
    elif args.dataset_name == "PEMS":
        data_lane = load_dataset('./Datasets/PEMS_lane40', args.batch_size, args.horizon)
        data_road = load_dataset('./Datasets/PeMS_Road_40', args.batch_size, args.horizon )
    else:
        data_lane = load_dataset('./Datasets/Huanan_lane72', args.batch_size, args.horizon)
        data_road = load_dataset ('./Datasets/HuaNan_Road_72', args.batch_size, args.horizon)
    standard_scaler_lane = data_lane['scaler']
    standard_scaler_road = data_road['scaler']

    # model =McgVAE(args.seq_len, args.road_num_nodes, args.lane_num_nodes, args.input_dim, args.output_dim ,args.horizon)
    model = ScgVAE(args.seq_len, args.road_num_nodes, args.lane_num_nodes, args.input_dim, args.output_dim ,args.horizon, args.patch_len)

    model.to (device)
    loss_balancer = LossBalancer().to(device)

    try:
        loss_balancer
    except NameError:
        loss_balancer = None  # If not using learnable weights, keep None

    early_stopper = EarlyStopping(
        patience=getattr(args, "patience", 10),
        min_delta=1e-4  # only improvements >= 1e-4 (4 decimals) count as progress
    )

    ckpt_path, meta_path = build_ckpt_paths(args.dataset_name, args.horizon)
    existing_best = maybe_load_existing_best(meta_path)
    if existing_best is not None:
        early_stopper.best = existing_best
        print(f"[checkpoint] found existing best_metric={existing_best:.6f} at {ckpt_path}")

    if os.path.exists(ckpt_path):
        load_checkpoint(ckpt_path, model=model, optimizer=None, scheduler=None,
                        loss_balancer=loss_balancer, map_location=device)

    """
    Input:
        A tensor of size B, T, C, H, W or T, B, C, H, W
    Output:
        A tuple of two lists of length num_layers (or length 1 if return_all_layers is False).
            0 - layer_output_list is the list of lists of length T of each output
            1 - last_state_list is the list of last states
                    each element of the list is a tuple (h, c) for hidden state and memory
    Example:
        >> x = torch.rand((32, 10, 64, 128, 128))
        >> convlstm = ConvLSTM(64, 16, 3, 1, True, True, False)
        >> _, last_states = convlstm(x)
        >> h = last_states[0][0]  # 0 for layer index, 0 for h index
    """
    optim_params = list(model.parameters()) + (list(loss_balancer.parameters()) if loss_balancer is not None else [])
    optimizer = torch.optim.Adam(optim_params, lr=args.base_lr, eps=args.epsilon)


    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR (optimizer, milestones=args.steps,
                                                         gamma=args.lr_decay_ratio)

    num_batches = data_lane['train_loader'].num_batch
    print ('num params:', count_parameters (model))

    for epoch_num in range (0, args.epochs):

        model = model.train ()

        train_iterator = data_lane['train_loader'].get_iterator ()
        train_iterator_road = data_road['train_loader'].get_iterator ()
        losses = []
        for _, ((x, y),(x_road,y_road)) in enumerate (zip(train_iterator,train_iterator_road)):
            start_time = time.time ()
            optimizer.zero_grad ()
            x, y = prepare_data (x, y,'lane')
            x_road, y_road = prepare_data (x_road, y_road,'road') # H,B,N,D
            x = x.unsqueeze (4).permute (1, 0, 3, 2, 4)
            x_road = x_road.unsqueeze (4).permute (1, 0, 3, 2, 4)
            y = y.squeeze (3).permute (1, 2, 0)
            y_road = y_road.squeeze (3).permute (1, 2, 0)
            if args.isNoise:
                x = add_noise(x,args.Noise_ratio)
            if args.isMissing:
                x = set_na_randomly(x,args.Missing_ratio)
            output_road,output = model (x_road,x)
            loss1 = compute_loss(y, output, standard_scaler_lane)
            loss2 = compute_loss(y_road, output_road, standard_scaler_road)
            loss = loss_balancer(loss1, loss2)
            losses.append (loss.item ())
            loss.backward ()

            # gradient clipping - this does it in place
            torch.nn.utils.clip_grad_norm_ (model.parameters (), args.max_grad_norm)

            optimizer.step ()
        print ("epoch complete")
        lr_scheduler.step ()
        print ("evaluating now!")

        val_loss, _ = evaluate (model, dataset='val')

        improved = early_stopper.step(val_loss)
        if improved:
            # Save only on improvement (avoid redundant saves)
            save_best_checkpoint(
                ckpt_path, meta_path,
                model=model, optimizer=optimizer, scheduler=lr_scheduler,
                loss_balancer=loss_balancer, best_metric=early_stopper.best,
                extra_args={
                    "dataset_name": args.dataset_name,
                    "horizon": args.horizon,
                    "epoch": epoch_num,
                }
            )
        if early_stopper.should_stop:
            print(f"[early stop] triggered at epoch {epoch_num}, best_metric={early_stopper.best:.6f}")
            break

    if os.path.exists(ckpt_path):
        load_checkpoint(ckpt_path, model=model, optimizer=None, scheduler=None,
                        loss_balancer=loss_balancer, map_location=device)
        print(f"[checkpoint] loaded best model from {ckpt_path} for final testing.")
    test_loss, _ = evaluate (model, dataset='val')
