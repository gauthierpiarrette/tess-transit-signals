"""Verify archived extraction hashes, scientific consistency and reproduction."""
import argparse
import hashlib
import json
import math
from pathlib import Path

BASE=Path(__file__).resolve().parent

def equal(expected,actual,path='root'):
    if isinstance(expected,dict):
        assert expected.keys()==actual.keys(),path
        for key in expected: equal(expected[key],actual[key],path+'.'+key)
    elif isinstance(expected,list):
        assert len(expected)==len(actual),path
        for i,(a,b) in enumerate(zip(expected,actual)): equal(a,b,path+f'[{i}]')
    elif isinstance(expected,(int,float)) and not isinstance(expected,bool):
        assert math.isclose(expected,actual,rel_tol=1e-8,abs_tol=1e-6),path
    else: assert expected==actual,path

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--reproduced',type=Path); args=ap.parse_args()
    manifest=json.loads((BASE/'manifest.json').read_text())
    for product in manifest['products']:
        for name,sha in [('extracted_file','extracted_sha256'),('ffi_index_file','ffi_index_sha256')]:
            assert hashlib.sha256((BASE/product[name]).read_bytes()).hexdigest()==product[sha]
    result=json.loads((BASE/'reference/analysis.json').read_text())
    original=json.loads((BASE/'original/new_sectors_check.json').read_text())
    for kind in ('old','new'):
        actual=result['combined'][kind]['original']
        expected=original[kind]
        assert actual['n']==expected['n_transits']
        assert math.isclose(actual['depth_ppm'],expected['depth_ppm'],abs_tol=1e-6)
        assert math.isclose(actual['error_ppm'],expected['formal_err_ppm'],abs_tol=1e-6)
    for key,value in result['published_odd_even_reproduced'].items():
        assert math.isclose(value,original['reproduction']['now'][key],abs_tol=1e-6)
    assert [r['epoch'] for r in result['new_events'] if r['used']]==[91,93,95]
    assert len(result['controls'])==110
    assert result['control_summary']['original']['depth_exceedances']==0
    if args.reproduced:
        equal(result,json.loads((args.reproduced/'analysis.json').read_text()))
    print('PASS: 14 input hashes; original event/depth/error and odd-even reproduction; coverage; controls'+('; full numerical reproduction' if args.reproduced else ''))

if __name__=='__main__': main()
