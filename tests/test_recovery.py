"""CPU-only authority, durability and corruption tests."""
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from vllm_ascend_hotreload.api.journal import Journal
from vllm_ascend_hotreload.api.protocol import Admission, Receipt, Rollback
from vllm_ascend_hotreload.api.release import Source, atomic, artifact_path, publish


class Restart(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.file=self.root/"audit.db"
        self.policy={"model":"Qwen3-8B","tp":1}
        self.old="0"*32
        self.new="1"*32
        self.state=dict(active_limit=3)
        self.d=Admission(model=self.policy["model"],site="scheduler.admission",
                         active_limit=3,instance=self.old,request_id="a",expected_epoch=0)

    def open(self,instance=None):
        j=Journal(self.file,self.policy,instance or self.old)
        self.addCleanup(j.db.close)
        return j

    def receipt(self,d,code="COMMITTED"):
        return Receipt(request_id=d.request_id,instance=d.instance,code=code,site=self.d.site,
                       epoch=d.expected_epoch+int(code=="COMMITTED"),elapsed_ms=1.)

    def commit(self,j):
        j.begin(self.d)
        j.finish(self.d,self.receipt(self.d),self.state)

    def test_recover_pending(self):
        j=self.open()
        self.commit(j)
        j.begin(self.d.model_copy(update={"request_id":"b","expected_epoch":1}))
        j.db.close()
        j=self.open(self.new)
        self.assertEqual((j.active,j.epoch,j.expected),([self.d],1,self.state))
        j.recovered()
        self.assertEqual(j.interrupted,1)
        self.assertEqual(json.loads(j.get("b",self.old)[1])["code"],"INTERRUPTED")
        self.assertIsNone(j.get("a"))
        d=Rollback(instance=self.new,model=self.d.model,expected_epoch=1,request_id="u",target_request_id="a")
        j.begin(d)
        j.finish(d,self.receipt(d),dict(active_limit=8))
        j.db.close()
        third=self.open("2"*32)
        self.assertEqual((third.active,third.epoch),([],2))

    def test_partial_commit(self):
        j=self.open()
        j.begin(self.d)
        j.db.execute("""CREATE TRIGGER disk BEFORE INSERT ON checkpoint
            BEGIN SELECT RAISE(ABORT,'test write failed'); END""")
        with self.assertRaises(sqlite3.IntegrityError):
            j.finish(self.d,self.receipt(self.d),self.state)
        self.assertIsNone(j.get("a")[1])
        j.db.close()
        k=self.open(self.new)
        self.assertEqual(k.epoch,0)
        k.recovered()
        self.assertEqual(k.interrupted,1)

    def test_rejected(self):
        j=self.open()
        j.begin(self.d)
        j.finish(self.d,self.receipt(self.d,"REJECTED"),{})
        j.db.close()
        self.assertEqual(self.open(self.new).active,[])

    def test_profile(self):
        j=self.open()
        self.commit(j)
        j.db.close()
        self.policy["tp"]=2
        with self.assertRaises(RuntimeError):self.open(self.new)

    def test_corrupt_head(self):
        j=self.open()
        self.commit(j)
        with j.db:j.db.execute("UPDATE checkpoint SET digest='bad'")
        with self.assertRaises(RuntimeError):self.open(self.new)

    def test_deleted_commit(self):
        j=self.open()
        self.commit(j)
        with j.db:j.db.execute("DELETE FROM events")
        with self.assertRaises(RuntimeError):self.open(self.new)

    def test_changed_command(self):
        j=self.open()
        self.commit(j)
        with j.db:j.db.execute("UPDATE events SET payload='{}'")
        with self.assertRaises(RuntimeError):self.open(self.new)

    def test_missing_checkpoint(self):
        j=self.open()
        self.commit(j)
        with j.db:j.db.execute("DELETE FROM checkpoint")
        with self.assertRaises(RuntimeError):self.open(self.new)

    def test_approval(self):
        signer=Ed25519PrivateKey.generate()
        source=Source(self.root,signer.public_key().public_bytes_raw())
        files=[("runner.sample",Path(__file__).resolve().parents[1]/"candidates"/"sampler.py")]
        publish(self.root,1,1,files,signer)
        old=source.read()
        publish(self.root,2,1,files,signer)
        new=source.read()
        j=self.open()
        j.accept_release(old)
        j.accept_release(new)
        j.db.close()
        j=self.open(self.new)
        j.accept_release(new)
        with self.assertRaises(ValueError):j.accept_release(None)
        with self.assertRaises(ValueError):j.accept_release(old)
        publish(self.root,2,1,[],signer)
        with self.assertRaises(ValueError):j.accept_release(source.read())
        publish(self.root,3,1,files,Ed25519PrivateKey.generate())
        with self.assertRaises(InvalidSignature):source.read()
        site,key=publish(self.root,3,1,files,signer)[0]
        atomic(artifact_path(self.root,site,key),b"pass\n")
        with self.assertRaises(ValueError):source.read()


if __name__=="__main__":unittest.main()
