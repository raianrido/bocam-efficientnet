"""BO-CAM-EfficientNet: PyTorch implementation with a controlled evaluation protocol.

Pipeline for each (fold, seed):
  Stage 1  : train the EfficientNetV2-S baseline (early stopping on VALIDATION).
  Baselines: (optional) retrain comparison models with the SAME splits and preprocessing.
  Stage 2  : for each CAM method: compute CAMs on D_train once -> BO searches α
             (objective = metric on VALIDATION) -> the TEST set is evaluated once, at α*.
  Ablation : fixed α, random search, no fine-tuning, random mask, inverted mask,
             baseline fine-tuned for the same extra number of epochs.
  XAI      : Deletion/Insertion AUC, Average Drop, Increase in Confidence (+ IoU/pointing
             game when lesion masks are available).

Run `python run_experiment.py -h` for all options.
"""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from bayes_opt import BayesianOptimization

from bocam.cam_mask import CAM_METHODS, compute_cams, kept_fraction, make_masks
from bocam.data import ImageTensorDataset, load_images, make_inner_folds, make_splits, scan_dataset
from bocam.metrics import classification_metrics, mcnemar_test, plot_confusion
from bocam.model import ARCHS, build_model
from bocam.profiling import env_info, profile_model
from bocam.train import TrainCfg, extract_features, model_is_finite, predict, train_model, val_score
from bocam.utils import (Logger, Timer, df_save, get_device, load_json, np_save, np_savez, save_json, set_seed,
                         torch_save, try_load)
from bocam.xai_metrics import evaluate_xai

ABLATIONS = ["extra_finetune", "fixed_alpha", "random_search", "no_finetune", "random_mask", "inverted_mask"]
EXTRA_BASELINES = ARCHS + ["densenet201_svm"]


def csv_list(s):
    return [x.strip() for x in s.split(",") if x.strip()] if s else []


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("Data")
    g.add_argument("--data-root", required=True)
    g.add_argument("--classes", type=csv_list, default=None,
                   help="Comma-separated list of class folders (default: all sub-folders)")
    g.add_argument("--group-regex", default=None,
                   help="Regex extracting the ORIGINAL image id from the file name (group 1). Required for pre-augmented datasets!")
    g.add_argument("--img-size", type=int, default=224)
    g.add_argument("--cache-file", default=None, help="Cache of resized images (.pt) for faster reruns")
    g.add_argument("--gt-mask-dir", default=None,
                   help="(Optional) folder of lesion masks, same layout as data-root, .png extension")

    g = p.add_argument_group("Splits")
    g.add_argument("--folds", type=int, default=5, help="K folds; K = 5 gives a 60/20/20 split")
    g.add_argument("--run-folds", type=csv_list, default=None, help="Run only these folds, e.g. '0' or '0,1'")
    g.add_argument("--seeds", type=csv_list, default=["0"])
    g.add_argument("--split-seed", type=int, default=0)
    g.add_argument("--splits-file", default=None, help="Reuse an existing splits.json")

    g = p.add_argument_group("Model and training")
    g.add_argument("--arch", default="efficientnet_v2_s", choices=ARCHS)
    g.add_argument("--head", default="paper", choices=["paper", "simple"])
    g.add_argument("--norm", default="imagenet", choices=["imagenet", "minus1to1"])
    g.add_argument("--no-pretrained", action="store_true")
    g.add_argument("--epochs", type=int, default=100)
    g.add_argument("--lr", type=float, default=1e-4)
    g.add_argument("--batch-size", type=int, default=32)
    g.add_argument("--weight-decay", type=float, default=0.0)
    g.add_argument("--patience", type=int, default=10)
    g.add_argument("--label-smoothing", type=float, default=0.0)
    g.add_argument("--select-metric", default="f1", choices=["f1", "acc"])
    g.add_argument("--augment", action="store_true", help="Online augmentation, on the training set ONLY")
    g.add_argument("--workers", type=int, default=4)
    g.add_argument("--no-amp", action="store_true")
    g.add_argument("--device", default="auto")
    g.add_argument("--deterministic", action="store_true")

    g = p.add_argument_group("Stage 2: CAM + BO")
    g.add_argument("--skip-stage2", action="store_true")
    g.add_argument("--cams", type=csv_list, default=["eigencam", "gradcam", "gradcampp", "eigengradcam", "ablationcam"])
    g.add_argument("--cam-target", default="pred", choices=["pred", "label"])
    g.add_argument("--cam-grid", type=int, default=7, help="Thresholding resolution (7 as in the paper; 0 = per pixel)")
    g.add_argument("--cam-source", default="baseline", choices=["baseline", "oof"],
                   help="oof: CAMs of training images come from a model that did NOT see them (reduces circularity)")
    g.add_argument("--oof-k", type=int, default=5)
    g.add_argument("--cam-batch", type=int, default=32)
    g.add_argument("--ablation-ratio", type=float, default=1.0,
                   help="Fraction of channels ablated by AblationCAM (<1 for speed)")
    g.add_argument("--stage2-init", default="imagenet", choices=["imagenet", "baseline"])
    g.add_argument("--pre-epochs", type=int, default=30, help="Epochs of pre-training on masked images")
    g.add_argument("--ft-epochs", type=int, default=30, help="Epochs of fine-tuning on original images")
    g.add_argument("--ft-lr", type=float, default=1e-4)
    g.add_argument("--init-points", type=int, default=7, help="Random initial BO points")
    g.add_argument("--n-iter", type=int, default=8, help="Guided BO iterations")
    g.add_argument("--alpha-min", type=float, default=0.0)
    g.add_argument("--alpha-max", type=float, default=1.0)
    g.add_argument("--bo-lr", action="store_true", help="2-D BO: α and log10(fine-tune lr) in [-5, -3]")
    g.add_argument("--bo-split", default="val", choices=["val", "test"],
                   help="'test' ONLY to illustrate the bias of the original protocol (test leakage); never for reporting")

    g = p.add_argument_group("Comparisons, ablation, XAI, profiling")
    g.add_argument("--baselines", type=csv_list, default=[], help=f"Choose from {EXTRA_BASELINES}")
    g.add_argument("--ablations", type=csv_list, default=[], help=f"Choose from {ABLATIONS} or 'all'")
    g.add_argument("--ablation-cam", default="eigencam")
    g.add_argument("--fixed-alpha", type=float, default=0.2)
    g.add_argument("--xai", action="store_true")
    g.add_argument("--xai-n", type=int, default=200, help="Number of test images for XAI metrics")
    g.add_argument("--xai-steps", type=int, default=20)
    g.add_argument("--profile", action="store_true", help="Measure parameters/FLOPs/latency/memory")
    g.add_argument("--out", default="runs/exp")
    g.add_argument("--no-resume", action="store_true",
                   help="Ignore saved results and start from scratch (default: resume where the run stopped)")
    a = p.parse_args(argv)
    if a.ablations == ["all"]:
        a.ablations = ABLATIONS
    for c in a.cams:
        if c not in CAM_METHODS:
            p.error(f"Invalid CAM '{c}'; choose from {list(CAM_METHODS)}")
    return a


def load_gt_masks(a, paths, idx):
    from PIL import Image
    root, gdir = Path(a.data_root), Path(a.gt_mask_dir)
    out, keep = [], []
    for k, i in enumerate(idx):
        mp = (gdir / Path(paths[i]).relative_to(root)).with_suffix(".png")
        if mp.exists():
            m = Image.open(mp).convert("L").resize((a.img_size, a.img_size), Image.NEAREST)
            out.append(np.asarray(m) > 0)
            keep.append(k)
    return (np.stack(out), np.asarray(keep)) if out else (None, None)


class Run:
    """One run for a (fold, seed) pair."""

    def __init__(self, a, ctx, fold, seed):
        self.a, self.ctx, self.fold, self.seed = a, ctx, fold, seed
        self.dir = Path(a.out) / f"fold{fold}_seed{seed}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log = ctx["log"]
        self.device = ctx["device"]
        sp = ctx["splits"][fold]
        self.tr, self.va, self.te = (np.asarray(sp[k]) for k in ("train", "val", "test"))
        self.images, self.labels, self.classes = ctx["images"], ctx["labels"], ctx["classes"]
        self.tcfg = TrainCfg(epochs=a.epochs, lr=a.lr, batch_size=a.batch_size, weight_decay=a.weight_decay,
                             patience=a.patience, label_smoothing=a.label_smoothing,
                             select_metric=a.select_metric, workers=a.workers, amp=not a.no_amp)
        self.ds_tr = self.ds(self.tr, augment=a.augment)
        self.ds_va = self.ds(self.va)
        self.ds_te = self.ds(self.te)
        self.resume = not a.no_resume
        self.summary = dict(fold=fold, seed=seed, sizes=dict(train=len(self.tr), val=len(self.va), test=len(self.te)),
                            protocol=dict(bo_split=a.bo_split, cam_source=a.cam_source, cam_grid=a.cam_grid,
                                          stage2_init=a.stage2_init),
                            test={}, stage1={}, stage2={}, ablations={}, xai={}, done=False)
        old = try_load(load_json, self.dir / "summary.json", self.log) if self.resume else None
        if old:
            for k in ("test", "stage1", "stage2", "ablations", "xai", "cam_time_s"):
                if k in old:
                    self.summary[k] = old[k]
            self.summary["done"] = old.get("done", False)
        self.preds = {}

    # ---------- helpers ----------
    def ds(self, idx, masks=None, augment=False):
        return ImageTensorDataset(self.images, self.labels, idx, masks=masks, augment=augment)

    def new_model(self, arch=None, head=None):
        a = self.a
        return build_model(arch or a.arch, len(self.classes), pretrained=not a.no_pretrained,
                           head=head or a.head, norm=a.norm)

    def evaluate(self, model=None, name="", probs=None):
        """Evaluate on TEST. Called exactly once per selected configuration."""
        if probs is None:
            probs, y = predict(model, self.ds_te, self.device, workers=self.a.workers, amp=not self.a.no_amp,
                               log=self.log)
        else:
            y = self.labels[self.te]
        met = classification_metrics(y, probs, self.classes)
        np_savez(self.dir / f"preds_{name}.npz", idx=self.te, y=y, probs=probs)
        save_json(met, self.dir / f"metrics_{name}.json")
        plot_confusion(met["confusion_matrix"], self.classes, self.dir / f"cm_{name}.png", title=name)
        self.summary["test"][name] = {k: met[k] for k in ("accuracy", "f1_macro", "precision_macro", "recall_macro",
                                                          "roc_auc_macro_ovr", "ece", "accuracy_ci95")}
        self.preds[name] = probs.argmax(1)
        self.log(f"[fold{self.fold} seed{self.seed}] TEST {name}: acc={met['accuracy']:.4f} "
                 f"f1={met['f1_macro']:.4f} auc={met['roc_auc_macro_ovr']:.4f}")
        return met

    def save_summary(self):
        save_json(self.summary, self.dir / "summary.json")

    def finished(self, name):
        """If the test result of 'name' exists from a previous run, reload its predictions instead of rerunning."""
        if not self.resume or name not in self.summary["test"]:
            return False
        z = try_load(np.load, self.dir / f"preds_{name}.npz", self.log)
        if z is None or not (self.dir / f"metrics_{name}.json").exists():
            return False
        self.preds[name] = z["probs"].argmax(1)
        self._probs_cache = getattr(self, "_probs_cache", {})
        self._probs_cache[name] = z["probs"]
        self.log(f"[resume] result '{name}' already exists, skipping")
        return True

    # ---------- Stage 1 ----------
    def stage1(self):
        path = self.dir / "baseline.pt"
        m = self.new_model()
        state = try_load(lambda p: torch.load(p, map_location="cpu"), path, self.log) if self.resume else None
        if state is not None:
            m.load_state_dict(state)
            self.log("[resume] loaded existing baseline")
        else:
            info = train_model(m, self.ds_tr, self.ds_va, self.tcfg, self.device, self.log, desc="[baseline]")
            torch_save(m.state_dict(), path)
            self.summary["stage1"] = {k: v for k, v in info.items() if k != "history"}
            df_save(pd.DataFrame(info["history"]), self.dir / "history_baseline.csv")
        self.baseline = m
        self.baseline_state = {k: v.cpu().clone() for k, v in m.state_dict().items()}
        if not self.finished("baseline"):
            self.evaluate(m, "baseline")
        if self.a.profile and not (Path(self.a.out) / "profile.json").exists():
            save_json(profile_model(m, self.device, self.a.img_size), Path(self.a.out) / "profile.json")

    # ---------- Comparison models retrained under the same protocol ----------
    def other_baselines(self):
        from sklearn.svm import SVC
        probs_store = {}
        for arch in self.a.baselines:
            if self.finished(arch):
                probs_store[arch] = self._probs_cache[arch]
                continue
            if arch == "densenet201_svm":
                m = self.new_model("densenet201", head="simple")  # frozen ImageNet feature extractor
                Xtr, ytr = extract_features(m, self.ds(self.tr), self.device, workers=self.a.workers)
                Xva, yva = extract_features(m, self.ds_va, self.device, workers=self.a.workers)
                Xte, _ = extract_features(m, self.ds_te, self.device, workers=self.a.workers)
                best = None
                for C in (0.1, 1, 10, 100):
                    clf = SVC(C=C, kernel="rbf", probability=True, random_state=self.seed).fit(Xtr, ytr)
                    s = (clf.predict(Xva) == yva).mean()
                    if best is None or s > best[0]:
                        best = (s, clf)
                probs = best[1].predict_proba(Xte)
                self.evaluate(probs=probs, name=arch)
            else:
                m = self.new_model(arch)
                info = train_model(m, self.ds_tr, self.ds_va, self.tcfg, self.device, self.log, desc=f"[{arch}]")
                df_save(pd.DataFrame(info["history"]), self.dir / f"history_{arch}.csv")
                probs, _ = predict(m, self.ds_te, self.device, workers=self.a.workers, amp=not self.a.no_amp,
                                   log=self.log)
                self.evaluate(probs=probs, name=arch)
            probs_store[arch] = probs
            self.save_summary()
        if ("efficientnet_b0" in probs_store and "mobilenet_v2" in probs_store
                and not self.finished("ens_efficientnet_b0_mobilenet_v2")):  # similar to Vo et al. 2023
            self.evaluate(probs=(probs_store["efficientnet_b0"] + probs_store["mobilenet_v2"]) / 2,
                          name="ens_efficientnet_b0_mobilenet_v2")

    # ---------- CAM ----------
    def get_cams(self, method):
        a = self.a
        path = self.dir / f"cams_{method}_{a.cam_source}.npy"
        cams = try_load(np.load, path, self.log) if self.resume else None
        if cams is not None:
            return cams
        with Timer() as T:
            if a.cam_source == "baseline":
                cams = compute_cams(self.baseline, self.images, self.tr, method, self.device, a.cam_batch,
                                    a.cam_target, self.labels, ablation_ratio=a.ablation_ratio)
            else:
                cams = np.zeros((len(self.tr), a.img_size, a.img_size), np.float16)
                pos = {int(i): k for k, i in enumerate(self.tr)}
                folds = make_inner_folds(self.tr, self.labels, self.ctx["groups"], a.oof_k, self.seed)
                for j, (fit, hold) in enumerate(folds):
                    mp = self.dir / f"oof_model_{j}.pt"
                    m = self.new_model()
                    st = try_load(lambda p: torch.load(p, map_location="cpu"), mp, self.log) if self.resume else None
                    if st is not None:
                        m.load_state_dict(st)
                    else:
                        train_model(m, self.ds(fit, augment=a.augment), self.ds_va, self.tcfg, self.device,
                                    self.log, desc=f"[oof {j}]")
                        torch_save(m.state_dict(), mp)
                    c = compute_cams(m, self.images, hold, method, self.device, a.cam_batch, a.cam_target,
                                     self.labels, ablation_ratio=a.ablation_ratio)
                    cams[[pos[int(i)] for i in hold]] = c
        self.summary.setdefault("cam_time_s", {})[method] = T.elapsed
        np_save(path, cams)
        self.save_summary()
        return cams

    # ---------- Stage 2: one evaluation of the objective (Algorithm 3, revised) ----------
    def stage2_run(self, cams, alpha, mode="cam", finetune=True, ft_lr=None, tag=""):
        a = self.a
        masks = make_masks(cams, alpha, grid=a.cam_grid, mode=mode, seed=self.seed)
        m = self.new_model()
        if a.stage2_init == "baseline":
            m.load_state_dict(self.baseline_state)
        pre = train_model(m, self.ds(self.tr, masks=masks, augment=a.augment), self.ds_va,
                          replace(self.tcfg, epochs=a.pre_epochs), self.device, self.log, desc=f"[{tag} pre α={alpha:.3f}]")
        ft = None
        if finetune:
            ft = train_model(m, self.ds_tr, self.ds_va, replace(self.tcfg, epochs=a.ft_epochs, lr=ft_lr or a.ft_lr),
                             self.device, self.log, desc=f"[{tag} ft α={alpha:.3f}]")
        h = pd.DataFrame(pre["history"]).assign(phase="masked_pretrain")
        if ft:
            h = pd.concat([h, pd.DataFrame(ft["history"]).assign(phase="finetune")], ignore_index=True)
        h["step"] = np.arange(1, len(h) + 1)
        self._last_hist = h
        sel = self.ds_va if a.bo_split == "val" else self.ds_te
        probs, y = predict(m, sel, self.device, workers=a.workers, amp=not a.no_amp, log=self.log)
        score, acc, f1 = val_score(probs, y, a.select_metric)
        r = dict(alpha=float(alpha), kept_fraction=kept_fraction(masks), score=float(score),
                 sel_acc=float(acc), sel_f1=float(f1), ft_lr=float(ft_lr or a.ft_lr),
                 pre_epochs_run=pre["epochs_run"], pre_time_s=pre["train_time_s"],
                 ft_epochs_run=ft["epochs_run"] if ft else 0, ft_time_s=ft["train_time_s"] if ft else 0.0)
        return m, r

    # ---------- Stage 2: BO (Algorithm 4, revised), resumable after interruption ----------
    def stage2(self):
        a = self.a
        for method in a.cams:
            name = f"bocam_{method}"
            best_path = self.dir / f"best_{method}.pt"
            csv_path = self.dir / f"bo_{method}.csv"
            if method in self.summary["stage2"] and self.finished(name):
                if a.xai and not any(k.endswith(f"__{method}") for k in self.summary["xai"]):
                    m = self.new_model()
                    m.load_state_dict(torch.load(best_path, map_location="cpu"))
                    self.xai(method, {"baseline": self.baseline, name: m})
                    self.save_summary()
                continue
            cams = self.get_cams(method)

            # Load finished BO evaluations (each row of bo_<cam>.csv is one complete training run)
            rows = []
            if self.resume:
                old = try_load(pd.read_csv, csv_path, self.log)
                if old is not None and len(old):
                    rows = old.to_dict("records")
            best_json = self.dir / f"best_{method}.json"
            side = try_load(load_json, best_json, self.log) if self.resume and best_path.exists() else None
            if side is not None and int(side["iter"]) > len(rows):
                rows.append(side)  # evaluation whose model was saved but power was lost before the CSV was written
                df_save(pd.DataFrame(rows), csv_path)
            best = dict(score=-1.0)
            if rows and best_path.exists():
                best = dict(side) if side is not None else dict(max(rows, key=lambda r: r["score"]))
            elif rows:  # log exists but the best-model file is missing -> old points are still used by BO
                self.log(f"[resume] {best_path.name} missing; the best model will be retrained after BO")

            def objective(alpha, log_lr=None, _cams=cams, _method=method, _rows=rows, _best=best, _bp=best_path):
                with Timer() as T:
                    m, r = self.stage2_run(_cams, alpha, ft_lr=10 ** log_lr if log_lr is not None else None,
                                           tag=_method)
                r.update(iter=len(_rows) + 1, eval_time_s=T.elapsed,
                         log_lr=float(log_lr) if log_lr is not None else np.nan)
                if r["score"] > _best["score"]:  # save the model BEFORE logging, so the log never runs ahead of the file
                    torch_save(m.state_dict(), _bp)
                    save_json(r, self.dir / f"best_{_method}.json")
                    df_save(self._last_hist, self.dir / f"history_{_method}.csv")
                    _best.clear()
                    _best.update(r)
                _rows.append(r)
                df_save(pd.DataFrame(_rows), csv_path)
                self.log(f"[BO {_method}] iter {r['iter']}/{a.init_points + a.n_iter}: α={alpha:.4f} "
                         f"{a.bo_split}_score={r['score']:.4f}")
                return r["score"]

            pb = {"alpha": (a.alpha_min, a.alpha_max)}
            if a.bo_lr:
                pb["log_lr"] = (-5.0, -3.0)
            bo = BayesianOptimization(f=objective, pbounds=pb, random_state=self.seed, verbose=0,
                                      allow_duplicate_points=True)
            for r in rows:  # re-register old points so the GP resumes from the right state
                params = {"alpha": float(r["alpha"])}
                if a.bo_lr:
                    lr = r.get("log_lr")
                    params["log_lr"] = float(lr) if lr is not None and not pd.isna(lr) else float(np.log10(r["ft_lr"]))
                bo.register(params=params, target=float(r["score"]))
            n_done = len(rows)
            init_left = max(0, a.init_points - n_done)
            iter_left = max(0, a.n_iter - max(0, n_done - a.init_points))
            if n_done:
                self.log(f"[resume] BO {method}: {n_done} evaluation(s) done, {init_left + iter_left} left")
            if init_left + iter_left > 0:
                bo.maximize(init_points=init_left, n_iter=iter_left)

            if best_path.exists():  # best model from a previous run is corrupted (NaN) -> retrain
                st = try_load(lambda p: torch.load(p, map_location="cpu"), best_path, self.log)
                if st is None or not model_is_finite(st):
                    self.log(f"WARNING: {best_path.name} contains NaN -> retraining at the best α")
                    best_path.unlink(missing_ok=True)
            if not best_path.exists():  # rare case: best-model file lost
                best = dict(max(rows, key=lambda r: r["score"]))
                lr = best["ft_lr"]
                m, _ = self.stage2_run(cams, best["alpha"], ft_lr=lr, tag=f"{method} retrain-best")
                torch_save(m.state_dict(), best_path)
                save_json(best, self.dir / f"best_{method}.json")
            m = self.new_model()
            m.load_state_dict(torch.load(best_path, map_location="cpu"))
            self.evaluate(m, name)
            self.summary["stage2"][method] = dict(
                alpha_star=best["alpha"], ft_lr_star=best["ft_lr"], best_sel_score=best["score"],
                kept_fraction=best["kept_fraction"], n_evals=len(rows),
                bo_total_time_s=float(sum(r["eval_time_s"] for r in rows)),  # summed over resumed sessions
                mcnemar_vs_baseline=mcnemar_test(self.labels[self.te], self.preds[name], self.preds["baseline"]),
            )
            self.save_summary()
            if a.xai:
                self.xai(method, {"baseline": self.baseline, name: m})
            self.save_summary()
            if method != a.ablation_cam:
                del cams

    # ---------- XAI ----------
    def xai(self, method, models):
        a = self.a
        rng = np.random.default_rng(self.seed)
        sub = np.sort(rng.choice(self.te, size=min(a.xai_n, len(self.te)), replace=False))
        gt, keep = (None, None)
        if a.gt_mask_dir:
            gt, keep = load_gt_masks(a, self.ctx["paths"], sub)
        for nm, model in models.items():
            cams = compute_cams(model, self.images, sub, method, self.device, a.cam_batch, "pred",
                                ablation_ratio=a.ablation_ratio)
            res = evaluate_xai(model, self.images, sub, self.labels, cams, self.device, steps=a.xai_steps)
            if gt is not None:
                from bocam.xai_metrics import pointing_and_iou
                h, iou = pointing_and_iou(cams[keep], gt, thr=0.5)
                res.update(pointing_game=float(h.mean()), mean_iou=float(iou.mean()), n_gt=int(len(h)))
            self.summary["xai"][f"{nm}__{method}"] = res
            self.log(f"[XAI {nm} / {method}] {res}")
            self.save_summary()

    # ---------- Ablation ----------
    def ablations(self):
        a = self.a
        if not a.ablations:
            return
        if a.ablation_cam not in self.summary["stage2"]:
            self.log(f"Skipping ablation: Stage 2 has not been run for {a.ablation_cam}")
            return
        cams = self.get_cams(a.ablation_cam)
        s2 = self.summary["stage2"][a.ablation_cam]
        alpha_star, lr_star = s2["alpha_star"], s2["ft_lr_star"]
        ref = f"bocam_{a.ablation_cam}"
        for name in a.ablations:
            if name in self.summary["ablations"] and self.finished(f"abl_{name}"):
                continue
            self.log(f"=== Ablation: {name} ===")
            info = {}
            if name == "extra_finetune":
                m = self.new_model()
                m.load_state_dict(self.baseline_state)
                r = train_model(m, self.ds_tr, self.ds_va, replace(self.tcfg, epochs=a.pre_epochs + a.ft_epochs,
                                                                     lr=a.ft_lr), self.device, self.log, desc="[extra_ft]")
                info = {k: v for k, v in r.items() if k != "history"}
            elif name == "fixed_alpha":
                m, info = self.stage2_run(cams, a.fixed_alpha, tag="fixed")
            elif name == "random_search":
                rng = np.random.default_rng(self.seed)
                best_m, info = None, dict(score=-1)
                for al in rng.uniform(a.alpha_min, a.alpha_max, a.init_points + a.n_iter):
                    mm, r = self.stage2_run(cams, al, tag="rs")
                    if r["score"] > info["score"]:
                        best_m, info = mm, r
                m = best_m
            elif name == "no_finetune":
                m, info = self.stage2_run(cams, alpha_star, finetune=False, tag="noft")
            elif name == "random_mask":
                m, info = self.stage2_run(cams, alpha_star, mode="random", ft_lr=lr_star, tag="rmask")
            elif name == "inverted_mask":
                m, info = self.stage2_run(cams, alpha_star, mode="inverted", ft_lr=lr_star, tag="inv")
            else:
                raise ValueError(name)
            nm = f"abl_{name}"
            self.evaluate(m, nm)
            info["mcnemar_vs_bocam"] = mcnemar_test(self.labels[self.te], self.preds[nm], self.preds[ref])
            self.summary["ablations"][name] = info
            self.save_summary()

    def run(self):
        need = {"baseline", *self.a.baselines}
        if not self.a.skip_stage2:
            need |= {f"bocam_{c}" for c in self.a.cams} | {f"abl_{x}" for x in self.a.ablations}
        if self.resume and self.summary.get("done") and need <= set(self.summary["test"]):
            self.log(f"[resume] fold {self.fold} seed {self.seed} already finished, skipping")
            return
        set_seed(self.seed, self.a.deterministic)
        self.log(f"===== fold {self.fold} seed {self.seed} | train/val/test = "
                 f"{len(self.tr)}/{len(self.va)}/{len(self.te)} =====")
        if self.a.bo_split == "test":
            self.log("WARNING: --bo-split test reproduces the original protocol with TEST LEAKAGE. Do not use for reporting.")
        self.stage1()
        self.other_baselines()
        self.save_summary()
        if not self.a.skip_stage2:
            self.stage2()
            self.ablations()
        self.summary["done"] = True
        self.save_summary()


def main(argv=None):
    a = parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = Logger(out / "log.txt")
    device = get_device(a.device)
    save_json(vars(a), out / "args.json")
    save_json(env_info(), out / "env.json")
    log(f"Device: {device}")

    paths, labels, groups, classes = scan_dataset(a.data_root, a.classes, a.group_regex)
    n_groups = len(set(groups))
    log(f"{len(paths)} images, {len(classes)} classes, {n_groups} original-image groups "
        f"(on average {len(paths) / n_groups:.2f} images per group)")
    for i, c in enumerate(classes):
        log(f"  {i}: {c} = {(labels == i).sum()} images")
    if n_groups == len(paths) and a.group_regex is None:
        log("NOTE: no --group-regex -> every image is its own group. If the data contain augmented copies of the same "
            "original image, the test set will leak!")

    if a.splits_file and Path(a.splits_file).exists():
        sp = load_json(a.splits_file)
        if sp["paths"] != paths:
            raise RuntimeError("splits-file does not match the current list of images")
        splits = sp["splits"]
    else:
        splits = make_splits(labels, groups, a.folds, a.split_seed)
    save_json(dict(classes=classes, paths=paths, labels=labels, groups=groups.tolist(), splits=splits),
              out / "splits.json")

    images = load_images(paths, a.img_size, workers=max(a.workers, 1), cache_file=a.cache_file)
    ctx = dict(log=log, device=device, splits=splits, images=images, labels=labels, groups=groups,
               classes=classes, paths=paths)
    folds = [int(f) for f in a.run_folds] if a.run_folds else list(range(len(splits)))
    for f in folds:
        for s in a.seeds:
            Run(a, ctx, f, int(s)).run()
    log("Done. Aggregate the results with: python aggregate.py --runs", a.out)


if __name__ == "__main__":
    main()
