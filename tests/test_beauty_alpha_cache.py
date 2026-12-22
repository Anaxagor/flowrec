import json

import numpy as np
import pytest
import torch

from scripts.beauty_conditional.alpha_cache import ALPHAS, AlphaCache, catalog_batch


def test_catalog_normalizers_include_all_catalog_items_and_use_raw_novelty():
    logits = torch.tensor([[0., 1., -30., 2.], [3., -2., 0., -1.]])
    novelty = np.array([1e-6, .25, 1., .5], dtype=np.float32)
    base, log_z = catalog_batch(logits, novelty)
    expected = torch.sigmoid(logits).clamp_min(1e-6).numpy()
    np.testing.assert_array_equal(base, expected)
    for k, alpha in enumerate((0, 1, 2, 4, 8)):
        masses = expected * novelty.astype(np.float64) ** alpha
        np.testing.assert_allclose(np.exp(log_z[:, k]), masses.sum(axis=1), rtol=2e-14)


def test_lookup_uses_example_index_and_one_based_items_with_per_row_alpha(tmp_path):
    novelty = np.array([.1, 1, .6], dtype='f4')
    base, z = catalog_batch(torch.tensor([[0., 1., 2.], [2., 1., 0.]]), novelty)
    for name, array in [('novelty', novelty), ('base_reward', base), ('log_z', z)]:
        np.save(tmp_path / (name + '.npy'), array)
    (tmp_path / 'manifest.json').write_text(json.dumps(dict(alphas=ALPHAS, input_manifest_sha256='abc', base_family='sasrec',
        train_examples=2, catalog_items=3)))
    cache = AlphaCache(tmp_path, input_manifest_sha256='abc')
    rows = torch.tensor([1, 0, 0])
    ids = torch.tensor([[2, 1], [1, 2], [3, 1]])
    a = torch.tensor([4., 1., 0.])
    log_r, log_z = cache.lookup(rows, ids, a)
    torch.testing.assert_close(log_z, torch.tensor(z[[1, 0, 0], [3, 1, 0]]))
    expected = torch.from_numpy(base)[rows[:, None], ids - 1].double().log()
    expected += a[:, None] * torch.from_numpy(novelty)[ids - 1].double().log()
    torch.testing.assert_close(log_r, expected)

    for args, message in [(dict(base_family="other"), "base family"), (dict(input_manifest_sha256="changed"), "input manifest")]:
        with pytest.raises(ValueError, match=message):
            AlphaCache(tmp_path, **args)
    with pytest.raises(ValueError, match="outside cached grid"):
        cache.lookup(rows, ids, 3)
    with pytest.raises(ValueError, match="out of bounds"):
        cache.lookup(rows, ids * 0, 0)
