from universal_llamacpp.assets import _model_candidates, _mmproj_candidates

def test_candidate_filters(tmp_path):
    (tmp_path / 'model.gguf').write_text('x')
    (tmp_path / 'mmproj-model.gguf').write_text('x')
    assert len(_model_candidates([tmp_path], '*.gguf')) == 1
    assert len(_mmproj_candidates([tmp_path], '*.gguf')) == 1
