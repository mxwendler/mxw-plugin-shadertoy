"""
MXWendler media plugin: render a Shadertoy shader as generative media.

Address a clip's media as any of:
    shadertoy://https://www.shadertoy.com/view/Ms2SD1
    shadertoy://Ms2SD1

The plugin fetches the shader source from shadertoy.com (background thread),
wraps the Image pass in a GLSL 3.30 harness that provides the Shadertoy
uniforms (iResolution, iTime, iMouse, ...), and renders it DIRECTLY into the
media's stream texture via the onRenderFrameGL hook - no readback, no upload
(same pattern as plugin_opengl_cube_direct, see there for the GL rules).

Fetching, two attempts:
  1. the official API  https://www.shadertoy.com/api/v1/shaders/<id>?key=...
     when a key is available (env SHADERTOY_API_KEY, or a one-line api_key.txt
     next to this file). Only reaches shaders published as "public+api".
  2. the website's own endpoint (POST /shadertoy with a Referer header).
     Reaches every "public" shader, no key needed - but it is an internal
     endpoint and shadertoy.com sits behind Cloudflare, which challenges
     non-browser clients on some networks. Treat it as best-effort; the
     API + key path is the reliable one.

The fetched source is cached in the project file through onSave()/onLoad():
a saved show replays offline, without shadertoy.com. Use the "Reload" button
in the clip panel to re-fetch.

Sketch limitations (single-pass subset of Shadertoy):
  - Image pass (+ Common) only: no Buffer A-D, no Cubemap/Sound passes
  - no channel inputs: iChannel0..3 are bound to 1x1 black dummies, so
    shaders that merely sample a channel still compile and run (dark)
  - no keyboard / webcam / audio inputs
  - GLSL: Shadertoy is WebGL2 (GLSL ES 3.00), we compile as 3.30 core; the
    overwhelming majority of shaders compiles unchanged, failures show up in
    the clip panel status line

Install once with:
    pip install moderngl numpy
"""

import os
import re
import json
import time
import datetime
import threading
import urllib.parse
import urllib.request

import moderngl

import mxw_imgui  # host UI: draw controls in the clip panel (onRenderPanel)


# ----------------------------------------------------------------------------------
# shadertoy fetching (no GL, safe on a background thread)

def _shader_id_from_uri(uri):
    # accept "shadertoy://<full view url>" as well as "shadertoy://<bare id>"
    s = str(uri or "")
    if "://" in s:
        s = s.split("://", 1)[1]          # strip our scheme, keeps an inner http(s)://
    m = re.search(r"shadertoy\.com/view/([A-Za-z0-9]+)", s)
    if m:
        return m.group(1)
    s = s.strip().strip("/")
    if re.fullmatch(r"[A-Za-z0-9]{4,12}", s):
        return s
    return None


def _api_key():
    key = os.environ.get("SHADERTOY_API_KEY", "").strip()
    if key:
        return key
    try:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "api_key.txt")
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    except Exception:
        return ""


def _fetch_shader(shader_id):
    # returns the shader dict {"info": {...}, "renderpass": [...]}; raises on failure
    errors = []

    # 1. official api (needs a key, shader must be published "public+api")
    key = _api_key()
    if key:
        try:
            url = ("https://www.shadertoy.com/api/v1/shaders/"
                   + urllib.parse.quote(shader_id) + "?key=" + urllib.parse.quote(key))
            with urllib.request.urlopen(url, timeout=15) as r:
                data = json.loads(r.read().decode("utf-8"))
            if isinstance(data, dict) and "Shader" in data:
                return data["Shader"]
            errors.append("api: " + str(data.get("Error", "unknown error")))
        except Exception as e:
            errors.append("api: " + str(e))

    # 2. website endpoint (any "public" shader, no key; internal -> best effort)
    try:
        payload = urllib.parse.urlencode(
            {"s": json.dumps({"shaders": [shader_id]}), "nt": 1, "nl": 1, "np": 1}
        ).encode("ascii")
        req = urllib.request.Request(
            "https://www.shadertoy.com/shadertoy",
            data=payload,
            headers={
                "Referer": "https://www.shadertoy.com/view/" + shader_id,
                "User-Agent": "Mozilla/5.0 (MXWendler shadertoy media plugin)",
                "Content-Type": "application/x-www-form-urlencoded",
            })
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read().decode("utf-8"))
        if isinstance(data, list) and data:
            return data[0]
        errors.append("site: shader not found (private or unlisted?)")
    except Exception as e:
        errors.append("site: " + str(e))

    raise RuntimeError("; ".join(errors) or "fetch failed")


def _extract_passes(shader):
    # -> (name, author, common_code, image_code, notes[]) ; raises when unusable
    info = shader.get("info", {}) or {}
    name = info.get("name") or "?"
    author = info.get("username") or "?"

    common, image, notes = "", None, []
    for rp in shader.get("renderpass", []) or []:
        rp_type = (rp.get("type") or "").lower()
        if rp_type == "common":
            common = rp.get("code", "")
        elif rp_type == "image":
            image = rp.get("code", "")
            if rp.get("inputs"):
                notes.append("channel inputs ignored (bound black)")
        else:
            notes.append("pass '%s' ignored" % rp_type)
    if not image:
        raise RuntimeError("shader has no image pass")
    return name, author, common, image, notes


# ----------------------------------------------------------------------------------
# GL harness

VERTEX_SHADER = """
#version 330
// fullscreen triangle from gl_VertexID, no vertex buffer needed
void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""

FRAG_HEADER = """#version 330
uniform vec3  iResolution;
uniform float iTime;
uniform float iTimeDelta;
uniform float iFrameRate;
uniform int   iFrame;
uniform vec4  iMouse;
uniform vec4  iDate;
uniform float iSampleRate;
uniform float iChannelTime[4];
uniform vec3  iChannelResolution[4];
uniform sampler2D iChannel0;
uniform sampler2D iChannel1;
uniform sampler2D iChannel2;
uniform sampler2D iChannel3;
out vec4 mxw_frag_color;
#line 1
"""

FRAG_FOOTER = """
void main() {
    // no y-flip: shadertoy's fragCoord origin is bottom-left, and plugin
    // media textures are standard GL bottom-up as well (the host expects
    // bottom-up content, see plugin_web_media's flipud for the same reason)
    vec4 mxw_color = vec4(0.0);
    mainImage(mxw_color, gl_FragCoord.xy);
    mxw_frag_color = vec4(mxw_color.rgb, 1.0);
}
"""


def _set_uniform(prog, name, value):
    # unused uniforms are optimized away by the GLSL compiler - ignore those
    try:
        prog[name].value = value
    except Exception:
        pass


# ----------------------------------------------------------------------------------
class shadertoy_instance:
    def __init__(self):
        self.width = 1280
        self.height = 720
        self.fps = 60.0

        # what the user typed / what is loaded (uri_text drives the panel field)
        self.uri_text = ""
        self.name = ""
        self.author = ""
        self.common_code = ""
        self.image_code = ""

        # fetch worker -> render thread handshake. 'pending' carries freshly
        # fetched (common, image) source; compiled on the render thread, where
        # the GL context is current. status/error are shown in the clip panel.
        self.lock = threading.Lock()
        self.pending = None
        self.status = ""

        # iTime is integrated (dt * media_speed) so the clip playback speed
        # scales and reverses the shader time; media_speed set via onSetSpeed()
        self.shader_time = 0.0
        self.last_time = time.monotonic()
        self.media_speed = 1.0
        self.frame_index = 0
        self.mouse = (0.5, 0.5)  # normalized panel sliders -> iMouse

        # GL objects, built lazily on the render thread
        self.ctx = None
        self.prog = None
        self.vao = None
        self.fbo = None
        self.fbo_key = None      # (texture, w, h) the current fbo was built for
        self.dummy_channels = None


storage = {}


def _start_fetch(inst, uri_or_id):
    shader_id = _shader_id_from_uri(uri_or_id)
    if not shader_id:
        with inst.lock:
            inst.status = "not a shadertoy url / id: " + str(uri_or_id)
        return
    with inst.lock:
        inst.status = "fetching " + shader_id + " .."

    def worker():
        try:
            shader = _fetch_shader(shader_id)
            name, author, common, image, notes = _extract_passes(shader)
            with inst.lock:
                inst.name, inst.author = name, author
                inst.pending = (common, image)
                inst.status = "'%s' by %s" % (name, author)
                if notes:
                    inst.status += " (" + ", ".join(notes) + ")"
        except Exception as e:
            with inst.lock:
                inst.status = "fetch failed: " + str(e)

    threading.Thread(target=worker, daemon=True).start()


def _compile_pending(inst):
    # swap in freshly arrived shader source; on error keep the previous program
    # running and report in the panel. must run with MXW's GL context current.
    with inst.lock:
        pending = inst.pending
        inst.pending = None
    if pending is None:
        return
    common, image = pending
    src = FRAG_HEADER + common + "\n" + image + FRAG_FOOTER
    try:
        prog = inst.ctx.program(vertex_shader=VERTEX_SHADER, fragment_shader=src)
        vao = inst.ctx.vertex_array(prog, [])
        if inst.prog is not None:
            inst.prog.release()
        inst.prog, inst.vao = prog, vao
        inst.common_code, inst.image_code = common, image
        inst.shader_time = 0.0
        inst.frame_index = 0
    except Exception as e:
        with inst.lock:
            inst.status = "GLSL compile failed: " + str(e)


# ----------------------------------------------------------------------------------
def onOpen(uri):
    # no GL here: defer to the first onRenderFrameGL, where MXWendler guarantees
    # its own GL context is current. the fetch runs on a background thread, so
    # opening never blocks on the network.
    inst = shadertoy_instance()
    storage[media_id] = inst
    inst.uri_text = str(uri)
    _start_fetch(inst, uri)

    # width, height, length(frames), fps, has_alpha
    return (inst.width, inst.height, 1, inst.fps, True)


def onRenderFrameGL(frame, texture, width, height):
    inst = storage.get(media_id)
    if inst is None:
        return False

    if inst.ctx is None:
        # attach to MXWendler's context (never a standalone one) and create the
        # 1x1 black dummies served as iChannel0..3
        inst.ctx = moderngl.create_context()
        inst.dummy_channels = [
            inst.ctx.texture((1, 1), 4, b"\x00\x00\x00\xff") for _ in range(4)]

    inst.width, inst.height = int(width), int(height)
    _compile_pending(inst)

    # (re)wrap the host's stream texture whenever handle or size changed. only
    # OUR fbo is released - the external texture belongs to MXWendler.
    if inst.fbo_key != (int(texture), inst.width, inst.height):
        if inst.fbo is not None:
            inst.fbo.release()
        color = inst.ctx.external_texture(int(texture), (inst.width, inst.height), 4, 0, "f1")
        inst.fbo = inst.ctx.framebuffer(color_attachments=[color])
        inst.fbo_key = (int(texture), inst.width, inst.height)

    inst.fbo.use()
    if inst.prog is None:
        # nothing fetched/compiled yet: hold black, the frame is still ours
        inst.ctx.clear(0.0, 0.0, 0.0, 1.0)
        return True

    # integrate shader time scaled by clip playback speed: 0 freezes, negative
    # runs the shader backwards. clamp dt so a paused/blocked host cannot jump.
    now = time.monotonic()
    dt = min(now - inst.last_time, 0.1)
    inst.last_time = now
    inst.shader_time += dt * inst.media_speed
    inst.frame_index += 1

    d = datetime.datetime.now()
    _set_uniform(inst.prog, "iResolution", (float(inst.width), float(inst.height), 1.0))
    _set_uniform(inst.prog, "iTime", inst.shader_time)
    _set_uniform(inst.prog, "iTimeDelta", dt * inst.media_speed)
    _set_uniform(inst.prog, "iFrameRate", inst.fps)
    _set_uniform(inst.prog, "iFrame", inst.frame_index)
    _set_uniform(inst.prog, "iMouse",
                 (inst.mouse[0] * inst.width, inst.mouse[1] * inst.height, 0.0, 0.0))
    _set_uniform(inst.prog, "iDate",
                 (float(d.year), float(d.month - 1), float(d.day),
                  d.hour * 3600.0 + d.minute * 60.0 + d.second))
    _set_uniform(inst.prog, "iSampleRate", 44100.0)
    _set_uniform(inst.prog, "iChannelResolution", [(1.0, 1.0, 1.0)] * 4)
    _set_uniform(inst.prog, "iChannelTime", [0.0] * 4)
    for i, tex in enumerate(inst.dummy_channels):
        tex.use(location=i)
        _set_uniform(inst.prog, "iChannel%d" % i, i)

    inst.vao.render(moderngl.TRIANGLES, vertices=3)

    # the host snapshots and restores all GL state around this call
    return True


def onRenderPanel():
    # clip panel controls. the host sets the module global 'media_id' before the
    # call; mxw is mid-frame with an active imgui context here.
    inst = storage.get(media_id)
    if inst is None:
        return
    mxw_imgui.set_next_item_width(300)
    changed, value = mxw_imgui.input_text("Shadertoy URL / id", inst.uri_text, 512)
    if changed:
        inst.uri_text = value
    mxw_imgui.same_line()
    if mxw_imgui.button("Reload"):
        _start_fetch(inst, inst.uri_text)

    with inst.lock:
        status = inst.status
    if status:
        mxw_imgui.text_wrapped(status)

    # iMouse without a mouse: two sliders (0..1 of the surface)
    mxw_imgui.set_next_item_width(300)
    changed_x, mx = mxw_imgui.slider_float("Mouse X", inst.mouse[0], 0.0, 1.0)
    mxw_imgui.set_next_item_width(300)
    changed_y, my = mxw_imgui.slider_float("Mouse Y", inst.mouse[1], 0.0, 1.0)
    if changed_x or changed_y:
        inst.mouse = (mx, my)

    if mxw_imgui.button("Restart Time"):
        inst.shader_time = 0.0
        inst.frame_index = 0


def onSpeedRange():
    # clip playback speed scales iTime: 0 freezes the shader, negative reverses
    return (-10.0, 10.0)


def onSetSpeed(speed):
    inst = storage.get(media_id)
    if inst is None:
        return
    inst.media_speed = float(speed)


def onSizeChange(w, h):
    # the host recreates the stream texture; the next onRenderFrameGL sees a new
    # (texture, w, h) key and rewraps the fbo. just record the size.
    inst = storage.get(media_id)
    if inst is None:
        return
    inst.width, inst.height = int(w), int(h)


def onDisplayName():
    inst = storage.get(media_id)
    if inst is None or not inst.name:
        return None
    return "shadertoy: '%s' by %s" % (inst.name, inst.author)


def onSave():
    # cache the fetched source in the project file: a saved show replays offline
    inst = storage.get(media_id)
    if inst is None or not inst.image_code:
        return None
    try:
        return json.dumps({
            "uri": inst.uri_text, "name": inst.name, "author": inst.author,
            "common": inst.common_code, "image": inst.image_code})
    except Exception:
        return None


def onLoad(state):
    # called once after onOpen() on project load. seed the cached source as
    # pending immediately, so the shader runs without network; the fetch started
    # by onOpen() re-compiles the same (or a freshly edited) source when it lands.
    inst = storage.get(media_id)
    if inst is None or not state:
        return
    try:
        d = json.loads(state)
        if d.get("image"):
            with inst.lock:
                inst.uri_text = d.get("uri", inst.uri_text)
                inst.name = d.get("name", "")
                inst.author = d.get("author", "")
                inst.pending = (d.get("common", ""), d["image"])
                if not inst.status:
                    inst.status = "restored from project cache"
    except Exception:
        pass


def onClose():
    inst = storage.pop(media_id, None)
    if inst is None:
        return
    # release only OUR wrappers; the external stream texture and the context
    # belong to MXWendler
    inst.fbo = None
    inst.vao = None
    inst.prog = None
    inst.dummy_channels = None
    inst.ctx = None
