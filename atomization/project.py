"""Project atoms from later papers onto a frozen atom vocabulary.

The frozen vocabulary is a `reassign-noise` output built from papers up to the
cutoff year. Each later atom goes to its nearest frozen centroid if the cosine
similarity reaches the lowest similarity accepted during noise reassignment;
otherwise it stays noise (-1). Centroids use only the original cluster members,
so later atoms never move a centroid or create a new atom.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from atomization.reassign_noise import cosine_similarity_matrix
from atomization.stages.cluster_atoms import EMBEDDING_MODEL, embed_atoms, paper_years


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clusters', type=Path, required=True, help='Frozen reassign-noise output')
    p.add_argument('--embeddings', type=Path, required=True, help='Embeddings saved with the frozen clustering')
    p.add_argument('--units', type=Path, default=Path('papers/clusters_80.json'), help='Clustering file listing every atom')
    p.add_argument('--db', type=Path, default=Path('data/llm-papers.db'))
    p.add_argument('--max-venue-year', type=int, default=2024, help='Last year of the frozen vocabulary')
    p.add_argument('--threshold', type=float, help='Override the recorded similarity threshold')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()

    frozen = json.loads(args.clusters.read_text())
    earlier = frozen['atom_assignments']
    embeddings = np.load(args.embeddings)
    if len(embeddings) != len(earlier):
        raise ValueError('Embeddings must correspond to the frozen atom assignments')
    threshold = args.threshold
    if threshold is None:
        threshold = frozen['summary']['noise_reassignment']['min_similarity']

    years = paper_years(args.db)
    units = json.loads(args.units.read_text())['atom_assignments']
    if any(years.get(u['paper_id']) is None for u in units):
        raise ValueError('Every paper needs a venue year in the database')
    later = [dict(text=u['text'], paper_id=u['paper_id'], venue_year=years[u['paper_id']])
             for u in units if years[u['paper_id']] > args.max_venue_year]
    if len(units) - len(later) != len(earlier):
        raise ValueError('The frozen vocabulary does not cover exactly the atoms up to the cutoff')

    base = np.array([a['base_cluster'] for a in earlier])
    cluster_ids = np.array(sorted(set(base) - {-1}))
    centroids = np.stack([embeddings[base == c].mean(axis=0) for c in cluster_ids])
    similarity = cosine_similarity_matrix(embed_atoms(later), centroids)
    nearest = similarity.argmax(axis=1)
    best = similarity[np.arange(len(later)), nearest]
    for atom, cluster, score in zip(later, cluster_ids[nearest], best):
        atom.update(cluster=int(cluster) if score >= threshold else -1, base_cluster=-1,
                    similarity=float(score))

    projection = dict(max_venue_year=args.max_venue_year, embedding_model=EMBEDDING_MODEL,
                      rule='nearest original-member centroid, cosine', threshold=float(threshold),
                      later_atoms=len(later), mapped_fraction=float(np.mean(best >= threshold)))
    frozen['summary']['projection'] = projection
    frozen['atom_assignments'] = earlier + later
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(frozen, indent=2))
    print(f"Mapped {projection['mapped_fraction']:.1%} of {len(later):,} later atoms "
          f"at threshold {threshold:.4f}; saved {args.output}")


if __name__ == '__main__':
    main()
