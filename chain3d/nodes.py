"""ComfyUI nodes for a single isolated GPU session."""
import json, os, socket, subprocess, uuid
from pathlib import Path

class Session:
    def __init__(self):
        self.sock, child = socket.socketpair()
        self.sock.settimeout(750)
        with child:
            self.process = subprocess.Popen(
                [os.environ["CHAIN_PYTHON"], "/opt/chain/engine.py", str(child.fileno())],
                pass_fds=(child.fileno(),), cwd="/opt")
        self.stream = self.sock.makefile("rwb")
        self.token = uuid.uuid4().hex

    def call(self, name):
        self.stream.write((name + "\n").encode())
        self.stream.flush()
        data = self.stream.readline()
        if not data:
            raise RuntimeError(f"{name} worker exited, inspect GPU logs")
        result = json.loads(data)
        if not result.get("ok"):
            raise RuntimeError(result["error"])
        return result

_session = None

class Shape:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"image":("STRING", {"default":"reference.png"})}}
    RETURN_TYPES = ("VEC_SHAPE",)
    CATEGORY = "Chain3D"
    FUNCTION = "execute"
    def execute(self, image):
        global _session
        if _session is None or _session.process.poll() is not None:
            _session = Session()
        session = _session
        session.token = image
        session.stream.write((image+"\n").encode())
        result = session.call("vecshape")
        return {"ui":{"text":[json.dumps(result)]}, "result":(session,)}

class Direct(Shape):
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"shape":("VEC_SHAPE",)}}
    RETURN_TYPES = ("DIRECT11_MESH",)
    def execute(self, shape):
        result = shape.call("direct11")
        return {"ui":{"text":[json.dumps(result)]}, "result":(shape,)}

class Texture(Shape):
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"mesh":("DIRECT11_MESH",)}}
    RETURN_TYPES = ("STRING",)
    def execute(self, mesh):
        result = mesh.call("supra")
        return {"ui":{"text":[json.dumps(result)]}, "result":("result.glb",)}

class Inspect(Shape):
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"artifact":("*",)}}
    RETURN_TYPES = ()
    OUTPUT_NODE = True
    def execute(self, artifact):
        name = artifact if isinstance(artifact,str) else artifact.token
        return {"ui":{"text":[name]}, "result":()}

NODE_CLASS_MAPPINGS = {"CaruVecShape":Shape,"CaruDirect11":Direct,
                       "CaruSupraTex":Texture,"CaruInspect3D":Inspect}
