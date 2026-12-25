import unittest

from scripts.beauty_conditional.pareto_report import add_coverage, plot_points

BUNDLE = "bundle"
TEST = "test"


class TestReport(unittest.TestCase):
    def test_selected_points_separate_beams_and_require_matching_checkpoint(self):
        cfg = dict(input_manifest=BUNDLE, fixed_omega=0, accuracy_floor=.95, beam_width=10,
                   num_return_sequences=10, test_beam_width=20, test_num_return_sequences=20)
        val = dict(split='validation', omega=None, users=22363, beam_normalization='eligible_children',
                   history_policy='exclude_observed_history', input_manifest_sha256=BUNDLE, checkpoint='ok',
                   num_beams=10, num_return_sequences=10, ndcg=.04, novelty=.5)
        result = dict(best=dict(epoch=2,validation=val))
        row = dict(split='test', seed=42, test_sha256=TEST, input_manifest_sha256=BUNDLE, method='tb',
                   fixed_omega=0, config_sha256='cfg', checkpoint_sha256='ok', best_epoch=2,
                   exclude_seen_items=True, beam_normalization='eligible_children', num_beams=20,
                   num_return_sequences=20, ndcg10=.03, novelty10=.4, coverage10=.6)
        args = (cfg,'cfg','fixed_0/seed-42/F1_tb','fixed_0',42,'tb',result)
        tests = {(args[2], None): row}
        a,b = plot_points(*args,tests,BUNDLE,TEST)
        self.assertNotIn('coverage', a)
        self.assertEqual((a['w'],b['w'],b['coverage'],a['ndcg'],b['ndcg']),(0,0,.6,.04,.03))
        for key,bad in [('checkpoint_sha256','bad'),('num_beams',10),('beam_normalization','legacy')]:
            with self.assertRaises(ValueError):
                plot_points(*args,{(args[2],None):dict(row, **{key:bad})},BUNDLE,TEST)
        val['beam_normalization']='legacy'
        with self.assertRaises(ValueError):
            plot_points(*args,{},BUNDLE,TEST)

    def test_validation_coverage_checks_replay_before_mutating(self):
        cell = "output_concat/seed-42/F1_db"
        source = dict(run=cell, beam=10, split="validation", checkpoint="weights", config="cfg",
                      users=22363, catalog=12101, eligible_children=True, exclude_seen=True, epoch=9, bundle=BUNDLE)
        val = dict(split="validation", arm="output_concat", w=0., epoch=9, ndcg=.04, novelty=.34)
        rows = [val, dict(val, split="test", coverage=.8),dict(val,w=1.)]
        pt = dict(omega=0., distinct=4043, ndcg=.04, novelty=.34)
        args = ("cfg",cell,"weights",BUNDLE)
        for bad in [dict(pt,omega=.5),dict(pt,omega=1,distinct=12102),dict(pt,omega=1,ndcg=.09)]:
            with self.assertRaises(ValueError):
                add_coverage(rows,dict(source=source,points=[pt,bad]),*args)
            self.assertNotIn("coverage",val)
        points = [pt,dict(pt,omega=1.,distinct=2000)]
        with self.assertRaises(ValueError):
            add_coverage(rows,dict(source=dict(source,beam=20),points=points),*args)
        add_coverage(rows,dict(source=source,points=points),*args)
        self.assertEqual([r["coverage"] for r in rows],[4043/12101,.8,2000/12101])
        fixed = dict(val,arm="fixed_0.25",w=.25)
        add_coverage([fixed],dict(source=source,points=[dict(pt,omega=None)]),*args)
        self.assertEqual(fixed["coverage"],4043/12101)


def test_fixed_report_without_checkpoint_files(tmp_path):
    import json
    from scripts.beauty_conditional.pareto_report import digest, render

    inputs = tmp_path / "inputs/beauty"
    inputs.mkdir(parents=True)
    (inputs / "manifest.json").write_text("{}")
    (inputs / "test.parquet").touch()
    bundle = digest(inputs / "manifest.json")
    group = tmp_path / "db/fixed_0"
    cell = group / "seed-42/F1_db"
    cell.mkdir(parents=True)
    cfg = dict(input_manifest=bundle, fixed_omega=0, accuracy_floor=.95, beam_width=10,
               num_return_sequences=10, test_beam_width=20, test_num_return_sequences=20,
               dataset="beauty", backbone="tiger", cells=[["F1", "db"]], loss="db",
               sampler="sasrec_curriculum", tau=8, normalization="eligible_children",
               exclude_history=True, generation_exclude_seen_items=True,
               architecture=dict(fixed_omega=0), seeds=[42, 43, 44])
    (group / "config.json").write_text(json.dumps(cfg))
    val = dict(split="validation", omega=None, users=22363, beam_normalization="eligible_children",
               history_policy="exclude_observed_history", input_manifest_sha256=bundle, checkpoint="ok",
               num_beams=10, num_return_sequences=10, ndcg=.04, novelty=.5)
    meta = dict(seed=42, reward="F1", method="db", config=digest(group / "config.json"))
    result = dict(meta=meta, best=dict(epoch=2, validation=val))
    (cell / "result.json").write_text(json.dumps(result))
    page = tmp_path / "report.html"
    render(tmp_path, tmp_path, page)
    html = page.read_text()
    assert '"arm": "fixed_0"' in html and '"ndcg": 0.04' in html
    assert "/*DATA*/" not in html and "<script src" not in html
