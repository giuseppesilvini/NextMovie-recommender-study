# coding: utf-8

# MOD
# Generic utilities for item-embedding comparison between
# recommender-system models.

from itertools import combinations

import pandas as pd
import torch
import torch.nn.functional as F


def find_movie(title, metadata):
    # INPUT:
    #   title -> titolo del film da cercare.
    #   metadata -> DataFrame con newID, oldID, title, genres.
    #
    # OUTPUT:
    #   pandas.Series -> riga del film trovato.
    #   None -> se non esiste una corrispondenza esatta.

    exact_matches = metadata[
        metadata["title"].str.lower() == title.lower()
    ]

    if len(exact_matches) == 1:
        return exact_matches.iloc[0]

    if len(exact_matches) > 1:
        print(f"Trovate più corrispondenze esatte per '{title}':")
        print(exact_matches[["newID", "oldID", "title", "genres"]])
        return None

    partial_matches = metadata[
        metadata["title"]
        .str.lower()
        .str.contains(title.lower(), regex=False)
    ]

    if len(partial_matches) == 0:
        print(f"Nessun film trovato per '{title}'.")
        return None

    print(f"Nessuna corrispondenza esatta per '{title}'.")
    print("Possibili corrispondenze:")
    print(
        partial_matches[
            ["newID", "oldID", "title", "genres"]
        ].head(20)
    )
    return None


def select_query_movies(old_ids, metadata):
    # INPUT:
    #   old_ids -> lista di ID originali MovieLens.
    #   metadata -> DataFrame con newID, oldID, title, genres.
    #
    # OUTPUT:
    #   query_movies -> DataFrame dei film richiesti.
    #   query_titles -> lista dei relativi titoli.

    old_ids = list(old_ids)

    query_movies = metadata[
        metadata["oldID"].isin(old_ids)
    ].copy()

    found_ids = set(query_movies["oldID"].tolist())
    missing_ids = [x for x in old_ids if x not in found_ids]

    if missing_ids:
        raise ValueError(
            f"I seguenti oldID non sono presenti nei metadata: {missing_ids}"
        )

    order_map = {
        old_id: position
        for position, old_id in enumerate(old_ids)
    }

    query_movies["query_order"] = query_movies["oldID"].map(order_map)

    query_movies = (
        query_movies
        .sort_values("query_order")
        .drop(columns="query_order")
        .reset_index(drop=True)
    )

    return query_movies, query_movies["title"].tolist()


def find_similar_items(query_title, item_embeddings, metadata, top_k=10):
    # INPUT:
    #   query_title -> titolo del film query.
    #   item_embeddings -> Tensor [numero_item, embedding_size].
    #   metadata -> DataFrame newID -> oldID -> title -> genres.
    #   top_k -> numero di vicini da restituire.
    #
    # OUTPUT:
    #   DataFrame con rank, ID, titolo, generi e cosine similarity.

    movie = find_movie(query_title, metadata)

    if movie is None:
        return None

    query_id = int(movie["newID"])

    if query_id >= item_embeddings.shape[0]:
        raise IndexError(
            f"newID {query_id} fuori dalla matrice embedding "
            f"con {item_embeddings.shape[0]} righe."
        )

    normalized = F.normalize(
        item_embeddings.float(),
        p=2,
        dim=1
    )

    query_embedding = normalized[query_id]
    similarities = normalized @ query_embedding
    similarities = similarities.clone()
    similarities[query_id] = -float("inf")

    top_values, top_indices = torch.topk(
        similarities,
        k=top_k
    )

    top_ids = top_indices.detach().cpu().tolist()

    results = (
        metadata
        .set_index("newID")
        .loc[top_ids]
        .reset_index()
    )

    results.insert(
        0,
        "rank",
        range(1, top_k + 1)
    )

    results["cosine_similarity"] = (
        top_values.detach().cpu().numpy()
    )

    return results[
        [
            "rank",
            "newID",
            "oldID",
            "title",
            "genres",
            "cosine_similarity"
        ]
    ]


def compare_models_for_movie(
    query_title,
    model_embeddings,
    metadata,
    top_k=10
):
    # INPUT:
    #   query_title -> film utilizzato come query.
    #   model_embeddings -> {"NomeModello": Tensor, ...}.
    #   metadata -> DataFrame dei metadata.
    #   top_k -> numero di vicini per modello.
    #
    # OUTPUT:
    #   dict con:
    #       summary -> informazioni sintetiche.
    #       comparison -> classifiche affiancate.
    #       rankings -> Top-K completa per ogni modello.
    #       common_ids -> item presenti nelle Top-K di tutti i modelli.

    if not model_embeddings:
        raise ValueError("model_embeddings è vuoto.")

    rankings = {}

    for model_name, embeddings in model_embeddings.items():
        results = find_similar_items(
            query_title=query_title,
            item_embeddings=embeddings,
            metadata=metadata,
            top_k=top_k
        )

        if results is None:
            raise ValueError(
                f"Impossibile calcolare la Top-{top_k} "
                f"di {model_name} per '{query_title}'."
            )

        rankings[model_name] = results

    ranking_id_sets = [
        set(results["newID"].tolist())
        for results in rankings.values()
    ]

    common_ids = set.intersection(*ranking_id_sets)
    overlap_count = len(common_ids)
    overlap_percentage = overlap_count / top_k * 100

    comparison_data = {
        "Rank": range(1, top_k + 1)
    }

    for model_name, results in rankings.items():
        comparison_data[f"{model_name} title"] = results["title"].values
        comparison_data[f"{model_name} cosine"] = (
            results["cosine_similarity"].values
        )

    comparison = pd.DataFrame(comparison_data)

    summary = {
        "Query": query_title,
        "Common items": overlap_count,
        "Top-K": top_k,
        "Overlap %": overlap_percentage
    }

    for model_name, results in rankings.items():
        summary[f"{model_name} Top-1"] = results.iloc[0]["title"]

    return {
        "summary": summary,
        "comparison": comparison,
        "rankings": rankings,
        "common_ids": common_ids
    }


def compare_models_for_movies(
    query_titles,
    model_embeddings,
    metadata,
    top_k=10
):
    # INPUT:
    #   query_titles -> lista dei film query.
    #   model_embeddings -> nome_modello -> Tensor.
    #   metadata -> DataFrame dei metadata.
    #   top_k -> numero di vicini per film/modello.
    #
    # OUTPUT:
    #   comparison_results -> titolo -> risultato dettagliato.
    #   comparison_summary -> DataFrame riassuntivo.

    comparison_results = {}
    summary_rows = []

    for query_title in query_titles:
        result = compare_models_for_movie(
            query_title=query_title,
            model_embeddings=model_embeddings,
            metadata=metadata,
            top_k=top_k
        )
        comparison_results[query_title] = result
        summary_rows.append(result["summary"])

    return (
        comparison_results,
        pd.DataFrame(summary_rows)
    )


def calculate_overlap_statistics(comparison_summary):
    # INPUT:
    #   comparison_summary -> DataFrame con colonna "Overlap %".
    #
    # OUTPUT:
    #   dict con mean_overlap, min_overlap, max_overlap.

    overlap_values = comparison_summary["Overlap %"]

    return {
        "mean_overlap": overlap_values.mean(),
        "min_overlap": overlap_values.min(),
        "max_overlap": overlap_values.max()
    }


def common_items_with_ranks(result):
    # INPUT:
    #   result -> output di compare_models_for_movie().
    #
    # OUTPUT:
    #   DataFrame con gli item comuni a tutti i modelli e,
    #   per ogni modello, rank e cosine similarity.

    rankings = result["rankings"]
    common_ids = result["common_ids"]

    if not rankings:
        return pd.DataFrame()

    first_model_name = next(iter(rankings))
    first_ranking = rankings[first_model_name]

    common = (
        first_ranking[
            first_ranking["newID"].isin(common_ids)
        ][["newID", "title", "genres"]]
        .copy()
    )

    for model_name, ranking in rankings.items():
        model_columns = (
            ranking[
                ["newID", "rank", "cosine_similarity"]
            ]
            .rename(
                columns={
                    "rank": f"{model_name} rank",
                    "cosine_similarity": f"{model_name} cosine"
                }
            )
        )

        common = common.merge(
            model_columns,
            on="newID",
            how="inner"
        )

    return (
        common
        .sort_values(f"{first_model_name} rank")
        .reset_index(drop=True)
    )


# MOD: independent centroid query using the existing item metadata.
def find_similar_items_from_centroid(old_ids, item_embeddings, metadata, top_k=10):
    """Rank items around the uniform mean of the selected unit vectors."""
    # dict.fromkeys removes duplicates while preserving selection order.
    unique_ids = list(dict.fromkeys(old_ids))
    if not unique_ids:
        raise ValueError("Seleziona almeno un film per costruire il centroide.")
    selected, _ = select_query_movies(unique_ids, metadata)
    selected_ids = selected["newID"].astype(int).tolist()
    if not 1 <= top_k <= item_embeddings.shape[0] - len(selected_ids):
        raise ValueError("TOP_K deve essere positivo e non superare i film non selezionati.")

    normalized = F.normalize(item_embeddings.float(), p=2, dim=1)
    centroid = normalized[selected_ids].mean(dim=0)
    norm = torch.linalg.vector_norm(centroid)
    if not bool(torch.isfinite(centroid).all()) or not bool(norm > 1e-12):
        raise ValueError("Centroide nullo o non finito: modifica la selezione dei film.")
    centroid = F.normalize(centroid, p=2, dim=0)
    similarities = normalized @ centroid
    similarities[selected_ids] = -float("inf")
    top_values, top_indices = torch.topk(similarities, k=top_k)
    results = metadata.set_index("newID").loc[
        top_indices.detach().cpu().tolist()
    ].reset_index()
    results.insert(0, "rank", range(1, top_k + 1))
    results["cosine_similarity"] = top_values.detach().cpu().numpy()
    return results[["rank", "newID", "oldID", "title", "genres", "cosine_similarity"]]


# MOD: agreement of item IDs, within the same Top-K size.
def pairwise_overlap(rankings):
    """Return overlap counts and percentages for each pair of rankings."""
    rows = []
    for first, second in combinations(rankings, 2):
        first_ids = set(rankings[first]["newID"])
        second_ids = set(rankings[second]["newID"])
        common_count = len(first_ids & second_ids)
        top_k = len(rankings[first])
        rows.append({
            "Rappresentazione 1": first,
            "Rappresentazione 2": second,
            "Item comuni": common_count,
            "Overlap %": common_count / top_k * 100,
        })
    return pd.DataFrame(rows)
