import tempfile,unittest,os
from pathlib import Path
from fastapi.testclient import TestClient
from vllm_ascend_hotreload.api.api_router import create_app
from vllm_ascend_hotreload.api.server import private_root

class Protocol(unittest.TestCase):
    def test_http(self):
        admin="a"*40
        user="b"*40
        with self.assertRaises(ValueError):create_app(None,user,user)
        with TestClient(create_app(None,admin,user)) as c:
            url="/v1/rsi/apply"
            h={"Authorization":"Bearer "+admin,"Content-Type":"application/json"}
            self.assertEqual(c.get("/v1/rsi/sites",headers=h).status_code,200)
            self.assertEqual(c.get("/v1/rsi/sites",headers={"Authorization":"Bearer "+user}).status_code,401)
            self.assertEqual(c.post(url,content=b"{}",headers={"Authorization":"Bearer "+admin}).status_code,415)
            for data,code in [(b'{"x":1,"x":2}',400),(b'xx',400),(b' '*16385,413),(b'{}',422)]:
                self.assertEqual(c.post(url,content=data,headers=h).status_code,code)
            self.assertEqual(c.post(url,content=b"{}",headers=list(h.items())+[("Authorization","Bearer "+admin)]).status_code,401)
    @unittest.skipUnless(os.name == "posix", "Unix socket directory permissions")
    def test_permissions(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            private_root(p)
            f=p/"admin.key"
            f.touch()
            f.chmod(0o644)
            with self.assertRaises(PermissionError):private_root(p)
            f.chmod(0o600)
            private_root(p)
            p.chmod(0o755)
            with self.assertRaises(PermissionError):private_root(p)

if __name__=="__main__":unittest.main()
