"""Sparse blocks with odd metadata lengths must not misalign FP16 transfers."""
from pathlib import Path
import contextlib,io,json,sys,tempfile,unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'compiler'),str(ROOT)]
import emit_interp
import sparse

class SparseAlignmentTest(unittest.TestCase):
    def test_odd_metadata_then_vector(self):
        s=emit_interp.Store(alignment=2)
        self.assertEqual(s.get('metadata',5),0)
        self.assertEqual(s.get('vector',65),6)
        self.assertEqual(s.get('partial',65),72)
        self.assertEqual(s.get('vector',65),6)
        old=emit_interp.Store()
        self.assertEqual(old.get('metadata',5),0)
        self.assertEqual(old.get('vector',65),5)

    def test_generated_sparse_inputs_and_references(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            dirs={d:Path(tmp)/d for d in ('f16','f32')}
            A=sparse.sparse_matrix(32,'elem:0.05',seed=0)
            for dtype,d in dirs.items():
                err=sparse.build_spmv(2,2,A,8,'chain','wse3-hw',str(d),fmt='coo',dtype=dtype)
                self.assertLess(err,1e-4)
            load=lambda d,n:json.loads((dirs[d]/n).read_text())
            maps={d:load(d,'store_map.json') for d in dirs}
            inputs={d:load(d,'initial_store.json') for d in dirs}
            padded=False
            for pe,blocks in maps['f16'].items():
                for name,(off,size) in blocks.items():
                    self.assertEqual(off%2,0)
                    old,n=maps['f32'][pe][name];self.assertEqual(size,n)
                    self.assertEqual(inputs['f16'][pe][off:off+size],inputs['f32'][pe][old:old+n])
                    padded |= off != old
            self.assertTrue(padded,'fixture must exercise odd-sized metadata')
            for n in ('routes.json','queues.json'):
                self.assertEqual(load('f16',n),load('f32',n))
            for pe,blocks in load('f16','expected_store.json').items():
                for name,(_,values) in blocks.items():
                    self.assertEqual(values,load('f32','expected_store.json')[pe][name][1])

if __name__=='__main__':unittest.main()
