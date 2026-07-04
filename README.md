# plugin_shadertoy

MXWendler media plugin (sketch): renders a Shadertoy shader as generative
media, directly into the media stream texture (`onRenderFrameGL`, no
readback).

## Use

Create a clip with media address:

    shadertoy://https://www.shadertoy.com/view/Ms2SD1
    shadertoy://Ms2SD1

or use the plugin's *Create* button and paste another URL into the clip
panel field, then *Reload*.

## How it works

1. The shader id is parsed from the URL / payload.
2. The source is fetched on a background thread:
   official API when a key is present (`SHADERTOY_API_KEY` env var or
   `api_key.txt` next to this file, reaches "public+api" shaders), otherwise
   the website's internal endpoint (reaches all "public" shaders, no key -
   but Cloudflare challenges non-browser clients on some networks, so the
   API + key path is the reliable one; keys are free at
   https://www.shadertoy.com/myapps).
3. Common + Image pass are wrapped in a GLSL 3.30 harness providing the
   Shadertoy uniforms; compiled lazily on the render thread.
4. The fetched source is cached in the project file (`onSave`/`onLoad`):
   saved shows replay **offline**.

Clip playback speed scales `iTime` (0 freezes, negative reverses). The clip
panel provides Mouse X/Y sliders (`iMouse`), a status line with fetch- and
GLSL-compile errors, and a time restart.

## Limitations (single-pass subset)

- Image pass (+ Common) only - no Buffer A-D, cubemap or sound passes
- no channel inputs: `iChannel0..3` are 1x1 black dummies
- no keyboard / webcam / audio
- GLSL ES 3.00 (WebGL2) source is compiled as GLSL 3.30 core; nearly all
  shaders compile unchanged, failures appear in the clip panel

## Install

    pip install moderngl numpy

Respect the license of each Shadertoy shader (default is CC BY-NC-SA 3.0).
