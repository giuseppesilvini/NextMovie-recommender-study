# coding: utf-8

# MOD
# Utilities for loading checkpoints and extracting item embeddings
# from MMRec recommender models.

import os
import sys

from pathlib import Path

import numpy as np
import torch

# Shared layout also resolves the explicitly migrated historical log paths.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from utils.checkpoint_paths import read_metadata, resolve_checkpoint_path


def resolve_project_path(path):
    """Relocate only the known server root, preserving the full relative path."""
    path = Path(path)
    previous = os.environ.get("MMREC_ORIGINAL_ROOT")
    if not previous:
        return path
    historical_root = Path(previous)
    project_root = Path(__file__).resolve().parents[3]
    if path.is_relative_to(historical_root):
        return project_root / path.relative_to(historical_root)
    return path

# ============================================================
# CHECKPOINT LOADING
# ============================================================

def load_checkpoint(
    checkpoint_path
):

    # INPUT:
    #   checkpoint_path
    #       Percorso del file .pth.
    #
    # OUTPUT:
    #   checkpoint
    #       Dizionario Python salvato dal trainer MMRec.

    checkpoint_path = resolve_checkpoint_path(resolve_project_path(checkpoint_path))


    if not checkpoint_path.exists():

        raise FileNotFoundError(
            f"Checkpoint non trovato: "
            f"{checkpoint_path}"
        )


    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )
    # Historical .pth files lack configuration/test fields. Use verified JSON
    # only for absent keys; the serialized checkpoint remains authoritative.
    metadata = read_metadata(checkpoint_path)
    for key in ("config", "best_test_upon_valid", "log_path"):
        if key not in checkpoint and metadata.get(key) is not None:
            checkpoint[key] = metadata[key]
    return checkpoint


# ============================================================
# CONFIG VALUE NORMALIZATION
# ============================================================

def extract_scalar(
    value,
    default
):

    # INPUT:
    #   value
    #       Valore scalare oppure lista/tupla.
    #
    #   default
    #       Valore usato se value è None o vuoto.
    #
    # OUTPUT:
    #   Valore scalare.

    if value is None:

        return default


    if isinstance(
        value,
        (list, tuple)
    ):

        if len(value) == 0:

            return default


        return value[0]


    return value


# ============================================================
# BPR EMBEDDINGS
# ============================================================

def extract_bpr_item_embeddings(
    checkpoint_path
):

    # INPUT:
    #   checkpoint_path
    #       Percorso del checkpoint BPR.
    #
    # OUTPUT:
    #   Tensor float su CPU:
    #
    #       [numero_item, dimensione_embedding]

    checkpoint = load_checkpoint(
        checkpoint_path
    )


    state_dict = checkpoint[
        "model_state_dict"
    ]


    embedding_key = (
        "item_embedding.weight"
    )


    if embedding_key not in state_dict:

        raise KeyError(
            f"Chiave '{embedding_key}' "
            "non trovata nel checkpoint BPR."
        )


    return (
        state_dict[
            embedding_key
        ]
        .detach()
        .cpu()
        .float()
    )


# ============================================================
# LIGHTGCN EMBEDDINGS
# ============================================================

def extract_lightgcn_item_embeddings(
    checkpoint_path,
    dataset_name,
    src_dir,
    reconstruction_batch_size=16384
):

    # INPUT:
    #   checkpoint_path
    #       Percorso checkpoint LightGCN.
    #
    #   dataset_name
    #       Nome dataset MMRec.
    #
    #   src_dir
    #       Cartella originale 5_mmrec/src.
    #
    #   reconstruction_batch_size
    #       Batch size utilizzato per costruire il
    #       TrainDataLoader necessario alla ricostruzione
    #       tecnica del modello/grafo.
    #
    #       NON viene eseguito training.
    #
    # OUTPUT:
    #   Tensor float su CPU:
    #
    #       [numero_item, dimensione_embedding]
    #
    # NOTA:
    #   Restituiamo gli embedding FINALI dopo forward().
    #
    #   Non utilizziamo direttamente:
    #
    #       embedding_dict.item_emb
    #
    #   perché quelli sono soltanto gli ego/base embedding.

    checkpoint = load_checkpoint(
        checkpoint_path
    )


    hyper_parameters = checkpoint.get(
        "hyper_parameters",
        {}
    )


    # Questi invece sono parametri realmente legati
    # all'architettura/training del modello e quindi
    # vengono recuperati dal checkpoint.

    n_layers = extract_scalar(
        hyper_parameters.get(
            "n_layers"
        ),
        3
    )


    reg_weight = extract_scalar(
        hyper_parameters.get(
            "reg_weight"
        ),
        0.01
    )


    src_dir = Path(
        src_dir
    ).resolve()


    if not src_dir.exists():

        raise FileNotFoundError(
            f"Cartella MMRec src non trovata: "
            f"{src_dir}"
        )


    # Rendiamo importabili i moduli originali MMRec.
    if str(src_dir) not in sys.path:

        sys.path.insert(
            0,
            str(src_dir)
        )


    from utils.configurator import Config
    from utils.dataset import RecDataset
    from utils.dataloader import TrainDataLoader
    from utils.utils import get_model


    print(
        "Ricostruzione LightGCN"
    )


    print(
        f"  dataset:    "
        f"{dataset_name}"
    )


    print(
        f"  n_layers:   "
        f"{n_layers}"
    )


    print(
        f"  reg_weight: "
        f"{reg_weight}"
    )


    print(
        "  reconstruction batch size:",
        reconstruction_batch_size
    )


    print(
        "  device:     CPU"
    )


    original_cwd = (
        Path.cwd()
    )


    try:

        # MMRec usa diversi percorsi relativi
        # alla cartella src.
        os.chdir(
            src_dir
        )


        config_dict = {

            "use_gpu":
                False,

            "gpu_id":
                0,

            "n_layers":
                int(
                    n_layers
                ),

            "reg_weight":
                float(
                    reg_weight
                ),

            "train_batch_size":
                int(
                    reconstruction_batch_size
                )
        }


        config = Config(
            model="LightGCN",
            dataset=dataset_name,
            config_dict=config_dict
        )


        dataset = RecDataset(
            config
        )


        (
            train_dataset,
            valid_dataset,
            test_dataset
        ) = dataset.split()


        # ====================================================
        # FIX MMREC
        # ====================================================
        #
        # quick_start crea normalmente inter_num
        # come side effect della stampa del dataset.
        #
        # Nel notebook non passiamo da quick_start,
        # quindi lo impostiamo esplicitamente.

        train_dataset.inter_num = len(
            train_dataset
        )


        valid_dataset.inter_num = len(
            valid_dataset
        )


        test_dataset.inter_num = len(
            test_dataset
        )


        print(
            "  train interactions:",
            train_dataset.inter_num
        )


        print(
            "  users:",
            train_dataset.user_num
        )


        print(
            "  items:",
            train_dataset.item_num
        )


        # ====================================================
        # TRAIN DATALOADER
        # ====================================================
        #
        # Non viene utilizzato per allenare nuovamente
        # LightGCN.
        #
        # Serve per permettere al modello di ricostruire
        # la struttura user-item del training set.

        train_data = TrainDataLoader(
            config,
            train_dataset,
            batch_size=config[
                "train_batch_size"
            ],
            shuffle=False
        )


        # ====================================================
        # MODEL RECONSTRUCTION
        # ====================================================

        model = get_model(
            "LightGCN"
        )(
            config,
            train_data
        )


        # Carichiamo i pesi appresi durante il training.
        model.load_state_dict(
            checkpoint[
                "model_state_dict"
            ]
        )


        model.eval()


        # ====================================================
        # FINAL EMBEDDINGS
        # ====================================================

        with torch.no_grad():

            (
                _,
                item_embeddings
            ) = model.forward()


        return (
            item_embeddings
            .detach()
            .cpu()
            .float()
        )


    finally:

        os.chdir(
            original_cwd
        )


# ============================================================
# GENERIC MODEL DISPATCHER
# ============================================================

def extract_multimodal_item_embeddings(checkpoint_path, dataset_name, src_dir,
                                      reconstruction_batch_size=16384):
    """Reconstruct the representation used for scoring, within each model's space."""
    checkpoint = load_checkpoint(checkpoint_path)
    model_name = checkpoint.get("model")
    if model_name not in {"VBPR", "MMGCF"}:
        raise ValueError(f"Unsupported multimodal checkpoint: {model_name}")
    if checkpoint.get("dataset") != dataset_name:
        raise ValueError("Checkpoint/dataset mismatch")
    if "config" not in checkpoint:
        raise ValueError("Multimodal reconstruction requires saved effective configuration")
    src_dir = Path(src_dir).resolve()
    sys.path.insert(0, str(src_dir))
    from utils.configurator import Config
    from utils.dataset import RecDataset
    from utils.dataloader import TrainDataLoader
    from utils.utils import get_model

    original_cwd = Path.cwd()
    try:
        os.chdir(src_dir)
        effective = dict(checkpoint["config"])

        # Adatta i percorsi storici alla copia locale del progetto.
        for key, value in list(effective.items()):
            if isinstance(value, str):
                relocated = resolve_project_path(value)
                if relocated != Path(value):
                    # MMRec concatenates data_path + dataset; preserve its separator.
                    effective[key] = str(relocated) + ("/" if value.endswith("/") else "")

        effective.update(
            use_gpu=False,
            gpu_id=0,
            train_batch_size=reconstruction_batch_size,
        )
        config = Config(model_name, dataset_name, effective)

        # Verifica gli stessi hash sui file della copia locale.
        import hashlib

        for filename, expected in effective.get("input_sha256", {}).items():
            input_path = resolve_project_path(filename)

            digest = hashlib.sha256()
            with input_path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)

            if digest.hexdigest() != expected:
                raise ValueError(
                    f"Training input changed: {input_path} "
                    f"(expected {expected}, got {digest.hexdigest()})"
                )
        dataset = RecDataset(config)
        train, _, _ = dataset.split()
        train.inter_num = len(train)
        train_data = TrainDataLoader(config, train, batch_size=reconstruction_batch_size, shuffle=False)
        model = get_model(model_name)(config, train_data)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.eval()
        with torch.no_grad():
            # MMGCF evaluation uses the complete normalized graph, without edge dropout.
            _, items = model.forward(model.norm_adj) if model_name == "MMGCF" else model.forward()
        if not torch.isfinite(items).all():
            raise ValueError("Non-finite item representations")
        return items.detach().cpu().float()
    finally:
        os.chdir(original_cwd)


def extract_item_embeddings(
    model_type,
    checkpoint_path,
    dataset_name,
    src_dir,
    reconstruction_batch_size=16384
):

    # INPUT:
    #   model_type
    #       Tipo di modello.
    #
    #   checkpoint_path
    #       Percorso checkpoint.
    #
    #   dataset_name
    #       Nome dataset MMRec.
    #
    #   src_dir
    #       Cartella MMRec src/.
    #
    #   reconstruction_batch_size
    #       Parametro tecnico eventualmente utilizzato
    #       da modelli che devono ricostruire strutture
    #       aggiuntive.
    #
    # OUTPUT:
    #   Tensor:
    #
    #       [numero_item, embedding_size]

    normalized_model_type = (
        model_type
        .strip()
        .lower()
    )

    if normalized_model_type in {"vbpr", "mmgcf"}:
        checkpoint = load_checkpoint(checkpoint_path)
        if checkpoint.get("model", "").lower() != normalized_model_type:
            raise ValueError("Requested model differs from checkpoint model")
        return extract_multimodal_item_embeddings(
            checkpoint_path, dataset_name, src_dir, reconstruction_batch_size
        )


    if normalized_model_type == "bpr":

        return (
            extract_bpr_item_embeddings(
                checkpoint_path
            )
        )


    if normalized_model_type == "lightgcn":

        return (
            extract_lightgcn_item_embeddings(

                checkpoint_path=(
                    checkpoint_path
                ),

                dataset_name=(
                    dataset_name
                ),

                src_dir=(
                    src_dir
                ),

                reconstruction_batch_size=(
                    reconstruction_batch_size
                )
            )
        )


    raise ValueError(
        f"Modello non supportato: "
        f"{model_type}"
    )


# ============================================================
# LOAD MULTIPLE MODELS
# ============================================================

def load_model_embeddings(
    model_configs,
    dataset_name,
    src_dir,
    default_reconstruction_batch_size=16384
):

    # INPUT:
    #   model_configs
    #
    #       {
    #           "Nome modello": {
    #               "model_type": "...",
    #               "checkpoint": Path(...),
    #               # Direct content features instead: "feature_file": Path(...).
    #
    #               opzionalmente:
    #
    #               "reconstruction_batch_size": ...
    #           }
    #       }
    #
    #   dataset_name
    #       Dataset MMRec.
    #
    #   src_dir
    #       Cartella MMRec src/.
    #
    #   default_reconstruction_batch_size
    #       Valore di fallback.
    #
    #       Viene usato soltanto se il singolo modello
    #       non specifica:
    #
    #           reconstruction_batch_size
    #
    # OUTPUT:
    #   model_embeddings
    #
    #       {
    #           "BPR": Tensor,
    #           "LightGCN": Tensor,
    #           ...
    #       }

    model_embeddings = {}


    for model_name, model_config in (
        model_configs.items()
    ):

        print()


        print(
            "=" * 60
        )


        print(
            f"Caricamento modello: "
            f"{model_name}"
        )


        print(
            "=" * 60
        )


        # Ogni modello può specificare il proprio
        # reconstruction batch size.
        #
        # Se non lo fa utilizziamo il default generale.

        reconstruction_batch_size = (
            model_config.get(
                "reconstruction_batch_size",
                default_reconstruction_batch_size
            )
        )


        # MOD: direct content features need neither checkpoint nor training JSON.
        if "feature_file" in model_config:
            embeddings = torch.from_numpy(
                np.load(resolve_project_path(model_config["feature_file"]), allow_pickle=False)
            ).float()
        else:
            embeddings = extract_item_embeddings(

                model_type=(
                    model_config[
                        "model_type"
                    ]
                ),

                checkpoint_path=(
                    model_config[
                        "checkpoint"
                    ]
                ),

                dataset_name=(
                    dataset_name
                ),

                src_dir=(
                    src_dir
                ),

                reconstruction_batch_size=(
                    reconstruction_batch_size
                )
            )

        if embeddings.ndim != 2 or not bool(torch.isfinite(embeddings).all()):
            raise ValueError(f"{model_name}: matrice embedding non valida o non finita.")


        model_embeddings[
            model_name
        ] = embeddings


        print(
            f"{model_name}: "
            f"{tuple(embeddings.shape)}"
        )


    return model_embeddings


def prepare_webapp_artifacts():
    """Export and verify the notebook's six item spaces without training."""
    import ast
    import hashlib
    import io
    import json
    import subprocess

    import pandas as pd
    from pandas.testing import assert_frame_equal
    from analysis_tools.comparison import (
        find_similar_items, find_similar_items_from_centroid,
    )

    root = Path(__file__).resolve().parents[3]
    mmrec = root / "5_mmrec"
    src = mmrec / "src"
    notebook = mmrec / "analysis/item_embedding_comparison.ipynb"
    output_dir = mmrec / "data/webapp"
    dataset = "m3l-10m"
    mapping_path = root / "3_process_dataset/ml10m/id_mmrec_to_grouplens.tsv"
    movies_path = root / "3_process_dataset/ml10m/movies.dat"
    interaction_path = mmrec / "data" / dataset / f"{dataset}.inter"

    # Read only the configuration assignments, never the notebook's UI or analysis cells.
    notebook_data = json.loads(notebook.read_text(encoding="utf-8"))
    allowed = {"TOP_K", "DEFAULT_RECONSTRUCTION_BATCH_SIZE", "SAVED_DIR",
               "JSON_DIR", "FEATURES_DIR", "MODEL_CONFIGS"}
    assignments = []
    for cell in notebook_data["cells"]:
        if cell.get("cell_type") != "code":
            continue
        tree = ast.parse("".join(cell["source"]))
        for node in tree.body:
            if (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id in allowed):
                assignments.append(node)
    namespace = {"Path": Path, "SRC_DIR": src, "MMREC_DIR": mmrec, "DATASET": dataset}
    exec(compile(ast.fix_missing_locations(ast.Module(body=assignments, type_ignores=[])),
                 str(notebook), "exec"), namespace)
    configs = namespace["MODEL_CONFIGS"]
    expected_names = {"BPR", "LightGCN", "VBPR", "MMGCF", "MPNet", "CLIP-Image"}
    if set(configs) != expected_names:
        raise ValueError("Le rappresentazioni del notebook non coincidono con le sei previste.")

    mapping = pd.read_csv(mapping_path, sep="\t")
    movies = pd.read_csv(movies_path, sep="::", engine="python",
                         names=["oldID", "title", "genres"], encoding="utf-8")
    catalog = (mapping.merge(movies, on="oldID", how="left", validate="one_to_one")
               .sort_values("newID").reset_index(drop=True))
    catalog = catalog[["newID", "oldID", "title", "genres"]]
    if (len(catalog) != 9031 or not catalog["newID"].equals(pd.Series(range(9031), name="newID"))
            or not catalog["oldID"].is_unique or catalog.isna().any().any()):
        raise ValueError("Catalogo incompleto o mapping newID/oldID non valido.")

    def sha256(path):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def relative(path):
        return Path(path).resolve().relative_to(root).as_posix()

    sources = [mapping_path, movies_path, interaction_path, notebook, Path(__file__),
               mmrec / "analysis/analysis_tools/comparison.py",
               src / "configs/overall.yaml", src / "configs/dataset/m3l-10m.yaml"]
    representations = {}
    parameter_names = ("seed", "embedding_size", "feat_embed_dim", "n_layers",
                       "n_ui_layers", "reg_weight", "fusion_mode", "weighting",
                       "dropout", "train_batch_size", "vision_feature_file", "text_feature_file")
    for name, config in configs.items():
        source = Path(config.get("checkpoint", config.get("feature_file")))
        sources.append(source)
        parameters = {k: v for k, v in config.items()
                      if k not in {"checkpoint", "feature_file"}}
        if "checkpoint" in config:
            metadata_path = src / "saved/Json" / (source.stem + ".json")
            if metadata_path.exists():
                sources.append(metadata_path)
            metadata = read_metadata(source)
            parameters.update({k: metadata.get("config", {})[k] for k in parameter_names
                               if k in metadata.get("config", {})})
            model_yaml = src / "configs/model" / f"{config['model_type']}.yaml"
            sources.append(model_yaml)
        representations[name] = {"file": f"{name.lower()}.npy",
                                 "source": relative(source), "parameters": parameters}

    source_hashes = {relative(path): sha256(path) for path in sources}
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    changes = subprocess.check_output(["git", "status", "--porcelain=v1", "--untracked-files=all"],
                                      cwd=root, text=True).splitlines()
    embeddings = load_model_embeddings(configs, dataset, src,
                                       namespace["DEFAULT_RECONSTRUCTION_BATCH_SIZE"])
    payloads = {}
    for name, tensor in embeddings.items():
        if tensor.device.type != "cpu" or tensor.ndim != 2 or tensor.shape[0] != len(catalog):
            raise ValueError(f"{name}: matrice non allineata o non su CPU.")
        array = tensor.detach().numpy()
        if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
            raise ValueError(f"{name}: valori non numerici o non finiti.")
        buffer = io.BytesIO()
        np.save(buffer, array, allow_pickle=False)
        data = buffer.getvalue()
        filename = representations[name]["file"]
        payloads[filename] = data
        representations[name].update(shape=list(array.shape), dtype=str(array.dtype),
                                     sha256=hashlib.sha256(data).hexdigest())

    catalog_bytes = catalog.to_csv(sep="\t", index=False, lineterminator="\n").encode("utf-8")
    payloads["catalog.tsv"] = catalog_bytes
    manifest = {"dataset": dataset, "row_convention": "row index equals newID",
                "catalog": {"file": "catalog.tsv", "rows": len(catalog),
                            "sha256": hashlib.sha256(catalog_bytes).hexdigest()},
                "representations": representations, "source_sha256": source_hashes,
                "code_version": {"git_commit": git_commit, "dirty": bool(changes),
                                 "status_porcelain": changes}}
    payloads["manifest.json"] = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")

    # Check the complete destination before writing: never replace different files.
    existing = set(p.name for p in output_dir.iterdir()) if output_dir.exists() else set()
    if existing and (existing != set(payloads) or any(
            not (output_dir / name).is_file() or sha256(output_dir / name) != hashlib.sha256(data).hexdigest()
            for name, data in payloads.items())):
        raise FileExistsError(f"Artefatti esistenti incompleti o differenti: {output_dir}")
    if not existing:
        output_dir.mkdir(parents=True, exist_ok=True)
        for name, data in payloads.items():
            with (output_dir / name).open("xb") as stream:
                stream.write(data)

    saved_manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    saved_catalog = pd.read_csv(output_dir / "catalog.tsv", sep="\t")
    assert_frame_equal(catalog, saved_catalog)
    if sha256(output_dir / "catalog.tsv") != saved_manifest["catalog"]["sha256"]:
        raise ValueError("Hash catalogo non valido.")
    query_ids = [1, 260, 608, 2571, 4993]
    top_k = namespace["TOP_K"]
    query_title = catalog.loc[catalog["oldID"] == query_ids[0], "title"].iloc[0]
    for name, original in embeddings.items():
        entry = saved_manifest["representations"][name]
        path = output_dir / entry["file"]
        if sha256(path) != entry["sha256"]:
            raise ValueError(f"{name}: hash non valido.")
        array = np.load(path, allow_pickle=False)
        if (list(array.shape) != entry["shape"] or str(array.dtype) != entry["dtype"]
                or not np.isfinite(array).all() or not np.array_equal(original.numpy(), array)):
            raise ValueError(f"{name}: matrice esportata diversa dall'originale.")
        restored = torch.from_numpy(array)
        assert_frame_equal(find_similar_items(query_title, original, catalog, top_k),
                           find_similar_items(query_title, restored, saved_catalog, top_k))
        assert_frame_equal(find_similar_items_from_centroid(query_ids, original, catalog, top_k),
                           find_similar_items_from_centroid(query_ids, restored, saved_catalog, top_k))
        print(f"{name}: matrice, hash e Top-{top_k} singolo/centroide verificati")
    for name, expected_hash in saved_manifest["source_sha256"].items():
        if sha256(root / name) != expected_hash:
            raise ValueError(f"Sorgente cambiata durante l'esportazione: {name}")
    print(f"Catalogo: {len(saved_catalog)} film; artefatti: {output_dir}")
    return output_dir
