import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from src.data import generate_synthetic_fixture
from src.splits import make_splits
from src.retrieval import compute_metrics, rank_gallery, cosine_similarity_matrix


def test_generate_fixture_and_splits(tmp_path):
    out = tmp_path / "fix"
    records = generate_synthetic_fixture(out, num_objects=6, views_per_object=6, image_size=64, seed=1)
    assert len(records) == 36
    assert (out / "manifest.csv").exists()
    # masks exist
    assert list(out.glob("obj_000/*_mask.png"))

    splits = make_splits(records, dev_object_ratio=0.33, gallery_views_per_object=2,
                         query_views_per_object=2, min_view_gap_degrees=20, seed=1)
    test_g = [r for r in splits if r.split_group == "test" and r.role == "gallery"]
    test_q = [r for r in splits if r.split_group == "test" and r.role == "query"]
    assert len(test_g) > 0
    assert len(test_q) > 0
    # object-disjoint
    dev_objs = set(r.object_id for r in splits if r.split_group == "dev")
    test_objs = set(r.object_id for r in splits if r.split_group == "test")
    assert dev_objs.isdisjoint(test_objs)
    # no frame used as both gallery and query
    for obj in test_objs:
        g_frames = set(r.frame_id for r in splits if r.object_id == obj and r.role == "gallery")
        q_frames = set(r.frame_id for r in splits if r.object_id == obj and r.role == "query")
        assert g_frames.isdisjoint(q_frames)


def test_metrics():
    # 2 queries, 3 gallery entries
    class R:
        def __init__(self, object_id):
            self.object_id = object_id
            self.view_angle = 0.0
    queries = [R("a"), R("b")]
    gallery_ids = ["b", "a", "c"]
    sims = np.array([[0.1, 0.9, 0.2],  # query a -> ranks a first
                     [0.8, 0.1, 0.2]]) # query b -> ranks b first
    ranks = rank_gallery(sims)
    m = compute_metrics(queries, gallery_ids, ranks, ks=(1, 5))
    assert m["Recall@1"] == 1.0
    assert m["mAP"] == 1.0
