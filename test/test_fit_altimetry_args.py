"""
fit_altimetry.parse_inputs: options that take None (fit_altimetry.none_or)
"""
import importlib
import pytest

fa = importlib.import_module('altimetryFit.fit_altimetry')


def test_none_or():
    conv = fa.none_or(float)
    assert conv('None') is None
    assert conv('none') is None
    assert conv('0.125') == 0.125
    assert conv.__name__ == 'float'
    with pytest.raises(ValueError):
        conv('foo')


def _parse(tmp_path, extra):
    gi = tmp_path / 'GI.json'
    gi.write_text('{}')
    # --max_mem=0: otherwise parse_inputs caps the address space of this
    # (pytest) process at 15 GB for the rest of the suite
    argv = ['--xy0', '0', '0', '-W', '40000', '--time_span', '2019,2021',
            '--reference_epoch', '0', '--base_directory', str(tmp_path),
            '--prelim', '--GeoIndex_source_file', str(gi), '--max_mem=0']
    return fa.parse_inputs(argv + extra)


def test_none_undoes_args_file(tmp_path):
    args_file = tmp_path / 'args.txt'
    args_file.write_text('--DEM_dt_min=0.125\n--bias_nsigma_edit=12\n')
    args = _parse(tmp_path, [])
    assert args.DEM_dt_min is None
    assert args.bias_nsigma_edit == 6
    args = _parse(tmp_path, ['@' + str(args_file)])
    assert args.DEM_dt_min == 0.125
    assert args.bias_nsigma_edit == 12
    args = _parse(tmp_path, ['@' + str(args_file), '--DEM_dt_min=None',
                             '--bias_nsigma_edit=None'])
    assert args.DEM_dt_min is None
    assert args.bias_nsigma_edit is None
    with pytest.raises(SystemExit):
        _parse(tmp_path, ['--bias_nsigma_edit=foo'])
