# coding: utf-8
# @email: enoche.chow@gmail.com

r"""
################################
"""

import os
import itertools
# MOD: durable per-run artifacts and collision-free flat filenames.
import re
from pathlib import Path
from logging import FileHandler

import torch
import torch.optim as optim
from torch.nn.utils.clip_grad import clip_grad_norm_

import numpy as np
import matplotlib.pyplot as plt

from time import time
from logging import getLogger

from utils.utils import (
    get_local_time,
    early_stopping,
    dict2str
)
from utils.topk_evaluator import TopKEvaluator
# MOD: shared checkpoint and metadata layout.
from utils.checkpoint_paths import SAVED_DIR, reserve_checkpoint_path, write_metadata


class AbstractTrainer(object):

    r"""
    Trainer Class is used to manage the training and
    evaluation processes of recommender system models.
    """

    def __init__(self, config, model):
        self.config = config
        self.model = model

    def fit(self, train_data):
        raise NotImplementedError(
            "Method [next] should be implemented."
        )

    def evaluate(self, eval_data):
        raise NotImplementedError(
            "Method [next] should be implemented."
        )


class Trainer(AbstractTrainer):

    r"""
    Basic MMRec trainer.
    """

    def __init__(self, config, model, mg=False):

        super(Trainer, self).__init__(
            config,
            model
        )

        self.logger = getLogger()

        self.learner = config["learner"]
        self.learning_rate = config["learning_rate"]
        self.epochs = config["epochs"]

        self.eval_step = min(
            config["eval_step"],
            self.epochs
        )

        self.stopping_step = config["stopping_step"]

        self.clip_grad_norm = config[
            "clip_grad_norm"
        ]

        self.valid_metric = config[
            "valid_metric"
        ].lower()

        self.valid_metric_bigger = config[
            "valid_metric_bigger"
        ]

        self.test_batch_size = config[
            "eval_batch_size"
        ]

        self.device = config["device"]

        self.weight_decay = 0.0

        if config["weight_decay"] is not None:
            wd = config["weight_decay"]

            self.weight_decay = (
                eval(wd)
                if isinstance(wd, str)
                else wd
            )

        self.req_training = config[
            "req_training"
        ]

        self.start_epoch = 0
        self.cur_step = 0

        tmp_dd = {}

        for j, k in list(
            itertools.product(
                config["metrics"],
                config["topk"]
            )
        ):
            tmp_dd[
                f"{j.lower()}@{k}"
            ] = 0.0

        self.best_valid_score = -1
        self.best_valid_result = tmp_dd
        self.best_test_upon_valid = tmp_dd

        self.train_loss_dict = dict()

        self.optimizer = (
            self._build_optimizer()
        )

        lr_scheduler = config[
            "learning_rate_scheduler"
        ]

        fac = (
            lambda epoch:
            lr_scheduler[0]
            ** (
                epoch
                / lr_scheduler[1]
            )
        )

        self.lr_scheduler = (
            optim.lr_scheduler.LambdaLR(
                self.optimizer,
                lr_lambda=fac
            )
        )

        self.eval_type = config["eval_type"]

        self.evaluator = TopKEvaluator(
            config
        )

        self.item_tensor = None
        self.tot_item_num = None

        self.mg = mg
        self.alpha1 = config["alpha1"]
        self.alpha2 = config["alpha2"]
        self.beta = config["beta"]

    # ---------------------------------------------------------
    # MOD:
    # Helpers for checkpoint persistence.
    # ---------------------------------------------------------

    def _config_value(
        self,
        key,
        default=None
    ):
        try:
            return self.config[key]
        except Exception:
            return default

    @staticmethod
    def _clean_checkpoint_value(
        value
    ):
        if isinstance(
            value,
            (list, tuple)
        ):
            if len(value) == 1:
                value = value[0]

        return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value))

    def _get_checkpoint_path(self):
        # MOD: reserve one filename pair for this Trainer instance.
        if hasattr(self, "_checkpoint_path"):
            return self._checkpoint_path

        checkpoint_dir = SAVED_DIR
        configured_dir = Path(self._config_value("checkpoint_dir", "saved"))
        if not configured_dir.is_absolute():
            configured_dir = SAVED_DIR.parent / configured_dir
        if configured_dir.resolve() != SAVED_DIR.resolve():
            raise ValueError("checkpoint_dir must point to src/saved (metadata: src/saved/Json)")

        os.makedirs(
            checkpoint_dir,
            exist_ok=True
        )

        model = self._clean_checkpoint_value(
            self._config_value(
                "model",
                self.model.__class__.__name__
            )
        )

        dataset = self._clean_checkpoint_value(
            self._config_value(
                "dataset",
                "dataset"
            )
        )

        seed = self._clean_checkpoint_value(
            self._config_value(
                "seed",
                "unknown"
            )
        )

        filename_parts = [
            model,
            dataset,
            f"seed-{seed}"
        ]

        hyper_parameters = (
            self._config_value(
                "hyper_parameters",
                []
            )
        )

        if hyper_parameters is None:
            hyper_parameters = []

        for parameter_name in hyper_parameters:

            # MOD:
            # seed is already explicitly included in the checkpoint name.
            if parameter_name == "seed":
                continue

            value = self._config_value(
                parameter_name,
                None
            )

            if value is None:
                continue

            value = (
                self._clean_checkpoint_value(
                    value
                )
            )

            filename_parts.append(
                f"{parameter_name}-{value}"
            )

        filename = (
            "_".join(filename_parts)
            + ".pth"
        )

        self._checkpoint_path = str(reserve_checkpoint_path(checkpoint_dir, filename[:-4]))
        return self._checkpoint_path

    def _save_best_checkpoint(
        self,
        epoch_idx
    ):

        checkpoint_path = (
            self._get_checkpoint_path()
        )

        hyper_parameters = {}

        parameter_names = (
            self._config_value(
                "hyper_parameters",
                []
            )
        )

        if parameter_names is None:
            parameter_names = []

        for parameter_name in parameter_names:

            hyper_parameters[
                parameter_name
            ] = self._config_value(
                parameter_name,
                None
            )

        checkpoint = {
            "model_state_dict":
                self.model.state_dict(),

            "epoch":
                epoch_idx,

            "best_valid_score":
                self.best_valid_score,

            "best_valid_result":
                self.best_valid_result,

            "model":
                self._config_value(
                    "model",
                    self.model.__class__.__name__
                ),

            "dataset":
                self._config_value(
                    "dataset",
                    None
                ),

            "hyper_parameters":
                hyper_parameters
        }

        # MOD: retain full effective configuration, test at best validation,
        # and the exact log reference; atomic replacement only within this run.
        checkpoint["config"] = dict(self.config.final_config_dict)
        checkpoint["best_test_upon_valid"] = self.best_test_upon_valid
        checkpoint["log_path"] = next(
            (h.baseFilename for h in self.logger.handlers if isinstance(h, FileHandler)), None
        )
        torch.save(checkpoint, checkpoint_path + ".tmp")
        os.replace(checkpoint_path + ".tmp", checkpoint_path)
        self._best_saved_epoch = epoch_idx
        write_metadata(checkpoint_path, {
            **{key: value for key, value in checkpoint.items() if key != "model_state_dict"},
            "status": "in_progress", "best_epoch": epoch_idx,
            "final_epoch": None, "elapsed_seconds": None,
            "checkpoint": str(Path(checkpoint_path).resolve()),
        })

        self.logger.info(
            "Best model saved to: "
            f"{checkpoint_path}"
        )

        return checkpoint_path

    # ---------------------------------------------------------
    # MOD:
    # Progress helpers.
    # ---------------------------------------------------------

    @staticmethod
    def _format_duration(seconds):

        seconds = max(
            0,
            int(seconds)
        )

        hours, remainder = divmod(
            seconds,
            3600
        )

        minutes, seconds = divmod(
            remainder,
            60
        )

        return (
            f"{hours:02d}:"
            f"{minutes:02d}:"
            f"{seconds:02d}"
        )

    # ---------------------------------------------------------

    def _build_optimizer(self):

        if self.learner.lower() == "adam":

            optimizer = optim.Adam(
                self.model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay
            )

        elif self.learner.lower() == "sgd":

            optimizer = optim.SGD(
                self.model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay
            )

        elif self.learner.lower() == "adagrad":

            optimizer = optim.Adagrad(
                self.model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay
            )

        elif self.learner.lower() == "rmsprop":

            optimizer = optim.RMSprop(
                self.model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay
            )

        else:

            self.logger.warning(
                "Received unrecognized optimizer, "
                "set default Adam optimizer"
            )

            optimizer = optim.Adam(
                self.model.parameters(),
                lr=self.learning_rate
            )

        return optimizer

    def _train_epoch(
        self,
        train_data,
        epoch_idx,
        loss_func=None
    ):

        if not self.req_training:
            return 0.0, []

        self.model.train()

        loss_func = (
            loss_func
            or self.model.calculate_loss
        )

        total_loss = None
        loss_batches = []

        # MOD:
        # The original MMRec trainer does not expose
        # intra-epoch progress. We emit about 20 updates
        # per epoch (~5% increments).
        try:
            total_batches = len(
                train_data
            )
        except Exception:
            total_batches = None

        epoch_progress_start = time()

        if (
            total_batches is not None
            and total_batches > 0
        ):
            progress_interval = max(
                1,
                total_batches // 20
            )
        else:
            progress_interval = None

        for batch_idx, interaction in enumerate(
            train_data
        ):

            self.optimizer.zero_grad()

            second_inter = (
                interaction.clone()
            )

            losses = loss_func(
                interaction
            )

            if isinstance(
                losses,
                tuple
            ):

                loss = sum(losses)

                loss_tuple = tuple(
                    per_loss.item()
                    for per_loss in losses
                )

                total_loss = (
                    loss_tuple
                    if total_loss is None
                    else tuple(
                        map(
                            sum,
                            zip(
                                total_loss,
                                loss_tuple
                            )
                        )
                    )
                )

            else:

                loss = losses

                total_loss = (
                    losses.item()
                    if total_loss is None
                    else total_loss
                    + losses.item()
                )

            if self._check_nan(
                loss
            ):

                self.logger.info(
                    "Loss is nan at epoch: "
                    f"{epoch_idx}, "
                    "batch index: "
                    f"{batch_idx}. "
                    "Exiting."
                )

                return (
                    loss,
                    torch.tensor(0.0)
                )

            if (
                self.mg
                and batch_idx
                % self.beta
                == 0
            ):

                first_loss = (
                    self.alpha1
                    * loss
                )

                first_loss.backward()

                self.optimizer.step()

                self.optimizer.zero_grad()

                losses = loss_func(
                    second_inter
                )

                if isinstance(
                    losses,
                    tuple
                ):
                    loss = sum(losses)
                else:
                    loss = losses

                if self._check_nan(
                    loss
                ):

                    self.logger.info(
                        "Loss is nan at epoch: "
                        f"{epoch_idx}, "
                        "batch index: "
                        f"{batch_idx}. "
                        "Exiting."
                    )

                    return (
                        loss,
                        torch.tensor(0.0)
                    )

                second_loss = (
                    -1
                    * self.alpha2
                    * loss
                )

                second_loss.backward()

            else:
                loss.backward()

            if self.clip_grad_norm:

                clip_grad_norm_(
                    self.model.parameters(),
                    **self.clip_grad_norm
                )

            self.optimizer.step()

            loss_batches.append(
                loss.detach()
            )

            # ---------------------------------------------
            # MOD:
            # Intra-epoch progress.
            # ---------------------------------------------

            if (
                total_batches is not None
                and total_batches > 0
            ):

                completed_batches = (
                    batch_idx + 1
                )

                should_log = (
                    completed_batches == 1
                    or completed_batches
                    % progress_interval
                    == 0
                    or completed_batches
                    == total_batches
                )

                if should_log:

                    elapsed = (
                        time()
                        - epoch_progress_start
                    )

                    progress = (
                        completed_batches
                        / total_batches
                    )

                    percentage = (
                        progress
                        * 100.0
                    )

                    if progress > 0:

                        estimated_total = (
                            elapsed
                            / progress
                        )

                        eta = max(
                            0,
                            estimated_total
                            - elapsed
                        )

                    else:
                        eta = 0

                    elapsed_text = (
                        self._format_duration(
                            elapsed
                        )
                    )

                    eta_text = (
                        self._format_duration(
                            eta
                        )
                    )

                    self.logger.info(
                        f"epoch {epoch_idx} "
                        "progress "
                        "[batch: "
                        f"{completed_batches}/"
                        f"{total_batches}, "
                        "progress: "
                        f"{percentage:.1f}%, "
                        "elapsed: "
                        f"{elapsed_text}, "
                        "eta: "
                        f"{eta_text}]"
                    )

        return (
            total_loss,
            loss_batches
        )

    def _valid_epoch(
        self,
        valid_data
    ):

        valid_result = self.evaluate(
            valid_data
        )

        valid_score = (
            valid_result[
                self.valid_metric
            ]
            if self.valid_metric
            else valid_result[
                "NDCG@20"
            ]
        )

        return (
            valid_score,
            valid_result
        )

    def _check_nan(
        self,
        loss
    ):

        if torch.isnan(
            loss
        ):
            return True

        return False

    def _generate_train_loss_output(
        self,
        epoch_idx,
        s_time,
        e_time,
        losses
    ):

        train_loss_output = (
            "epoch %d training "
            "[time: %.2fs, "
            % (
                epoch_idx,
                e_time - s_time
            )
        )

        if isinstance(
            losses,
            tuple
        ):

            train_loss_output += (
                ", ".join(
                    "train_loss%d: %.4f"
                    % (
                        idx + 1,
                        loss
                    )
                    for idx, loss
                    in enumerate(
                        losses
                    )
                )
            )

        else:

            train_loss_output += (
                "train loss: %.4f"
                % losses
            )

        return (
            train_loss_output
            + "]"
        )

    def fit(
        self,
        train_data,
        valid_data=None,
        test_data=None,
        saved=False,
        verbose=True
    ):

        # MOD: wall time for this run, including validation/test.
        fit_start_time = time()
        for epoch_idx in range(
            self.start_epoch,
            self.epochs
        ):

            training_start_time = (
                time()
            )

            self.model.pre_epoch_processing()

            train_loss, _ = (
                self._train_epoch(
                    train_data,
                    epoch_idx
                )
            )

            if torch.is_tensor(
                train_loss
            ):
                break

            self.lr_scheduler.step()

            self.train_loss_dict[
                epoch_idx
            ] = (
                sum(train_loss)
                if isinstance(
                    train_loss,
                    tuple
                )
                else train_loss
            )

            training_end_time = (
                time()
            )

            train_loss_output = (
                self._generate_train_loss_output(
                    epoch_idx,
                    training_start_time,
                    training_end_time,
                    train_loss
                )
            )

            post_info = (
                self.model
                .post_epoch_processing()
            )

            if verbose:

                self.logger.info(
                    train_loss_output
                )

                if post_info is not None:
                    self.logger.info(
                        post_info
                    )

            if (
                (epoch_idx + 1)
                % self.eval_step
                == 0
            ):

                valid_start_time = (
                    time()
                )

                (
                    valid_score,
                    valid_result
                ) = self._valid_epoch(
                    valid_data
                )

                (
                    self.best_valid_score,
                    self.cur_step,
                    stop_flag,
                    update_flag
                ) = early_stopping(
                    valid_score,
                    self.best_valid_score,
                    self.cur_step,
                    max_step=(
                        self.stopping_step
                    ),
                    bigger=(
                        self.valid_metric_bigger
                    )
                )

                valid_end_time = (
                    time()
                )

                valid_score_output = (
                    "epoch %d evaluating "
                    "[time: %.2fs, "
                    "valid_score: %f]"
                    % (
                        epoch_idx,
                        valid_end_time
                        - valid_start_time,
                        valid_score
                    )
                )

                valid_result_output = (
                    "valid result: \n"
                    + dict2str(
                        valid_result
                    )
                )

                (
                    _,
                    test_result
                ) = self._valid_epoch(
                    test_data
                )

                if verbose:

                    self.logger.info(
                        valid_score_output
                    )

                    self.logger.info(
                        valid_result_output
                    )

                    self.logger.info(
                        "test result: \n"
                        + dict2str(
                            test_result
                        )
                    )

                if update_flag:

                    update_output = (
                        "██ "
                        + self.config[
                            "model"
                        ]
                        + "--Best validation "
                        "results updated!!!"
                    )

                    if verbose:
                        self.logger.info(
                            update_output
                        )

                    self.best_valid_result = (
                        valid_result
                    )

                    self.best_test_upon_valid = (
                        test_result
                    )

                    # MOD:
                    # Save only the model corresponding
                    # to the best validation result.
                    if saved:
                        self._save_best_checkpoint(
                            epoch_idx
                        )

                if stop_flag:

                    stop_output = (
                        "+++++Finished training, "
                        "best eval result in "
                        "epoch %d"
                        % (
                            epoch_idx
                            - self.cur_step
                            * self.eval_step
                        )
                    )

                    if verbose:
                        self.logger.info(
                            stop_output
                        )

                    break

        # MOD: final epoch is separate from the saved best epoch.
        if saved and hasattr(self, "_checkpoint_path"):
            summary = {
                "status": "failed_nonfinite" if torch.is_tensor(train_loss) else "completed",
                "elapsed_seconds": time() - fit_start_time,
                "final_epoch": epoch_idx,
                "best_epoch": self._best_saved_epoch,
                "best_valid_score": self.best_valid_score,
                "best_valid_result": self.best_valid_result,
                "best_test_upon_valid": self.best_test_upon_valid,
                "checkpoint": str(Path(self._checkpoint_path).resolve()),
                "config": dict(self.config.final_config_dict),
                "log_path": next((h.baseFilename for h in self.logger.handlers
                                  if isinstance(h, FileHandler)), None),
            }
            write_metadata(self._checkpoint_path, summary)

        return (
            self.best_valid_score,
            self.best_valid_result,
            self.best_test_upon_valid
        )

    @torch.no_grad()
    def evaluate(
        self,
        eval_data,
        is_test=False,
        idx=0
    ):

        self.model.eval()

        batch_matrix_list = []

        for (
            batch_idx,
            batched_data
        ) in enumerate(
            eval_data
        ):

            scores = (
                self.model
                .full_sort_predict(
                    batched_data
                )
            )

            masked_items = (
                batched_data[1]
            )

            scores[
                masked_items[0],
                masked_items[1]
            ] = -1e10

            _, topk_index = torch.topk(
                scores,
                max(
                    self.config[
                        "topk"
                    ]
                ),
                dim=-1
            )

            batch_matrix_list.append(
                topk_index
            )

        return (
            self.evaluator.evaluate(
                batch_matrix_list,
                eval_data,
                is_test=is_test,
                idx=idx
            )
        )

    def plot_train_loss(
        self,
        show=True,
        save_path=None
    ):

        epochs = list(
            self.train_loss_dict.keys()
        )

        epochs.sort()

        values = [
            float(
                self.train_loss_dict[
                    epoch
                ]
            )
            for epoch in epochs
        ]

        plt.plot(
            epochs,
            values
        )

        plt.xticks(
            epochs
        )

        plt.xlabel(
            "Epoch"
        )

        plt.ylabel(
            "Loss"
        )

        if show:
            plt.show()

        if save_path:
            plt.savefig(
                save_path
            )
