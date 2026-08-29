#!/usr/bin/env python
"""Headless capture of the Cesium scene, on the 4090.

MEASURED, not assumed:
    SwiftShader (CPU)              8127 ms/frame
    ANGLE gl -> AMD iGPU            101 ms/frame
    ANGLE gl -> RTX 4090             68 ms/frame     <- 120x faster than CPU

Chromium will NOT find the NVIDIA card on its own in a headless session: it
resolves EGL through glvnd and lands on SwiftShader. The three env vars below
are what point it at the 4090, and without them a capture that should take
fourteen seconds takes twenty-seven minutes.
"""
import os, sys, time
GPU_ENV = {"__NV_PRIME_RENDER_OFFLOAD": "1",
           "__GLX_VENDOR_LIBRARY_NAME": "nvidia",
           "__EGL_VENDOR_LIBRARY_FILENAMES": "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"}
GPU_ARGS = ['--use-gl=angle', '--use-angle=gl', '--enable-gpu', '--ignore-gpu-blocklist',
            '--disable-dev-shm-usage']

def main(url, out, n=480, w=1920, h=1080, settle_ms=25):
    os.environ.update(GPU_ENV)
    os.makedirs(out, exist_ok=True)
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(args=GPU_ARGS)
        pg = b.new_page(viewport={"width": w, "height": h})
        pg.goto(url, wait_until="load", timeout=180000)
        pg.wait_for_timeout(10000)
        r = pg.evaluate("""(()=>{const c=document.querySelector('canvas');
            const gl=c.getContext('webgl2')||c.getContext('webgl'); if(!gl) return '?';
            const d=gl.getExtension('WEBGL_debug_renderer_info');
            return d?gl.getParameter(d.UNMASKED_RENDERER_WEBGL):gl.getParameter(gl.RENDERER);})()""")
        print("renderer:", r, flush=True)
        if "SwiftShader" in r:                       # fail loudly rather than crawl
            raise SystemExit("refusing to capture on SwiftShader: the GPU env vars did not take")
        t0 = time.time()
        for i in range(n):
            pg.evaluate(f"window.setT({i/(n-1)})")
            pg.wait_for_timeout(settle_ms)
            pg.screenshot(path=f"{out}/f_{i:04d}.png")
            if i % 80 == 0:
                print(f"  {i}/{n}  {(time.time()-t0)/max(i,1)*1000:.0f} ms/frame", flush=True)
        print(f"DONE {n} frames in {time.time()-t0:.0f}s", flush=True)
        b.close()

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv)>1 else "http://127.0.0.1:8231/world.html",
         sys.argv[2] if len(sys.argv)>2 else "/tmp/cesium_frames",
         int(sys.argv[3]) if len(sys.argv)>3 else 480)
